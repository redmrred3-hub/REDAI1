"""Lazy, memory-aware, staged GPU model lifecycle manager."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from core.exceptions import GPUConstraintError, ModelLoadError

log = logging.getLogger("red_ai.model_manager")


@dataclass
class ManagedModel:
    name: str
    stage: str
    loader: Callable[[], Any]
    unloader: Optional[Callable[[Any], None]] = None
    min_vram_gb: float = 0.0
    instance: Any = None
    loaded_at: Optional[str] = None
    load_seconds: Optional[float] = None
    load_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_loaded(self) -> bool:
        return self.instance is not None


class ModelManager:
    """Coordinates lazy loading and staged unloading so T4 VRAM is never oversubscribed."""

    def __init__(
        self,
        hardware_monitor: Any,
        staged_execution: bool = True,
        clear_cache_between_stages: bool = True,
        keep_warm: bool = False,
        keep_warm_reserve_gb: float = 0.5,
    ):
        self.hardware = hardware_monitor
        self.staged_execution = staged_execution
        self.clear_cache_between_stages = clear_cache_between_stages
        # When True, a staged swap keeps other loaded models resident if the
        # GPU has enough free VRAM for the incoming model plus a safety reserve.
        # This avoids reloading multi-gigabyte pipelines between repeated runs.
        self.keep_warm = bool(keep_warm)
        self.keep_warm_reserve_gb = max(0.0, float(keep_warm_reserve_gb))
        self._registry: Dict[str, ManagedModel] = {}
        self._lock = threading.RLock()
        # Separate execution lock serializes model swaps/inference while allowing
        # status and telemetry snapshots to read registry state during inference.
        self._execution_lock = threading.RLock()

    def register(
        self,
        name: str,
        stage: str,
        loader: Callable[[], Any],
        unloader: Optional[Callable[[Any], None]] = None,
        min_vram_gb: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            existing = self._registry.get(name)
            if existing and existing.is_loaded:
                return
            self._registry[name] = ManagedModel(
                name=name,
                stage=stage,
                loader=loader,
                unloader=unloader,
                min_vram_gb=min_vram_gb,
                metadata=metadata or {},
            )

    def _others_fit_alongside(self, entry: ManagedModel) -> bool:
        """True when free VRAM covers the incoming model plus a reserve while others stay loaded."""
        if not self.keep_warm:
            return False
        try:
            gpu = self.hardware.gpu_status()
        except Exception:
            return False
        if not gpu.get("cuda_available"):
            return False
        try:
            free_gb = float(gpu.get("free_vram_gb", 0.0))
        except (TypeError, ValueError):
            return False
        required_gb = float(entry.min_vram_gb or 0.0) + self.keep_warm_reserve_gb
        return free_gb >= required_gb

    def acquire(self, name: str, require_cuda: bool = True) -> Any:
        with self._execution_lock, self._lock:
            if name not in self._registry:
                raise ModelLoadError(f"Model '{name}' is not registered.", code="MODEL_NOT_REGISTERED")
            entry = self._registry[name]
            if entry.is_loaded:
                return entry.instance

            # Unload other GPU models only when VRAM needs them gone; with
            # keep_warm on, a model that still fits stays resident.
            if self.staged_execution:
                if self._others_fit_alongside(entry):
                    warm = [n for n, m in self._registry.items() if n != name and m.is_loaded]
                    if warm:
                        log.info(
                            "Keeping warm model(s) %s loaded while loading '%s' (free VRAM covers %.2f GB).",
                            ", ".join(sorted(warm)), name, entry.min_vram_gb,
                        )
                else:
                    for other_name, other in list(self._registry.items()):
                        if other_name != name and other.is_loaded:
                            log.info("Staged GPU swap: unloading '%s' before loading '%s'", other_name, name)
                            self.unload(other_name)

            if require_cuda:
                gpu = self.hardware.gpu_status()
                if not gpu.get("cuda_available"):
                    raise GPUConstraintError(
                        f"CUDA GPU is required to load '{name}', but CUDA is unavailable.",
                        code="CUDA_UNAVAILABLE",
                        recoverable=False,
                    )
                free_gb = float(gpu.get("free_vram_gb", 0.0))
                if entry.min_vram_gb > 0 and free_gb < entry.min_vram_gb:
                    self.clear_cuda_cache()
                    free_gb = float(self.hardware.gpu_status().get("free_vram_gb", 0.0))
                    if free_gb < entry.min_vram_gb:
                        raise GPUConstraintError(
                            f"Insufficient GPU memory for '{name}': {free_gb:.2f} GB free, "
                            f"at least {entry.min_vram_gb:.2f} GB required.",
                            code="INSUFFICIENT_VRAM",
                            recoverable=True,
                            details={"free_vram_gb": free_gb, "required_vram_gb": entry.min_vram_gb},
                        )

            load_started = time.perf_counter()
            try:
                instance = entry.loader()
            except GPUConstraintError:
                raise
            except Exception as exc:
                entry.instance = None
                raise ModelLoadError(
                    f"Failed loading model '{name}': {type(exc).__name__}: {exc}",
                    code="MODEL_LOAD_FAILED",
                    recoverable=True,
                ) from exc

            entry.instance = instance
            entry.loaded_at = datetime.now(timezone.utc).isoformat()
            entry.load_seconds = round(time.perf_counter() - load_started, 3)
            entry.load_count += 1
            log.info("Loaded model '%s' in %.2fs (load #%d).", name, entry.load_seconds, entry.load_count)
            return instance

    @contextmanager
    def exclusive(self):
        """Serialize an unmanaged GPU stage against all registered model lifecycles."""
        with self._execution_lock:
            yield

    @contextmanager
    def lease(self, name: str, require_cuda: bool = True):
        """Hold the lifecycle lock while a caller actively uses a shared model.

        This prevents another stage from unloading or replacing the model while
        an inference request is still using it.
        """
        with self._execution_lock:
            with self._lock:
                instance = self.acquire(name, require_cuda=require_cuda)
            yield instance

    def unload(self, name: str) -> bool:
        with self._execution_lock, self._lock:
            entry = self._registry.get(name)
            if not entry or not entry.is_loaded:
                return False
            instance = entry.instance
            entry.instance = None
            entry.loaded_at = None
            try:
                if entry.unloader:
                    entry.unloader(instance)
                elif hasattr(instance, "to"):
                    try:
                        instance.to("cpu")
                    except Exception:
                        pass
            finally:
                del instance
                if self.clear_cache_between_stages:
                    self.clear_cuda_cache()
            return True

    def unload_all(self) -> int:
        count = 0
        with self._execution_lock, self._lock:
            for name in list(self._registry.keys()):
                if self.unload(name):
                    count += 1
        return count

    @staticmethod
    def clear_cuda_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                if hasattr(torch.cuda, "reset_peak_memory_stats"):
                    torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def status(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                name: {
                    "stage": entry.stage,
                    "loaded": entry.is_loaded,
                    "loaded_at": entry.loaded_at,
                    "load_seconds": entry.load_seconds,
                    "load_count": entry.load_count,
                    "min_vram_gb": entry.min_vram_gb,
                    "metadata": entry.metadata,
                }
                for name, entry in self._registry.items()
            }
