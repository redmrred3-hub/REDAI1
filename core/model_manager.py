"""Lazy, memory-aware, staged GPU model lifecycle manager."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import logging
import threading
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
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_loaded(self) -> bool:
        return self.instance is not None


class ModelManager:
    """Coordinates lazy loading and staged unloading so T4 VRAM is never oversubscribed."""

    def __init__(self, hardware_monitor: Any, staged_execution: bool = True, clear_cache_between_stages: bool = True):
        self.hardware = hardware_monitor
        self.staged_execution = staged_execution
        self.clear_cache_between_stages = clear_cache_between_stages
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

    def acquire(self, name: str, require_cuda: bool = True) -> Any:
        with self._execution_lock, self._lock:
            if name not in self._registry:
                raise ModelLoadError(f"Model '{name}' is not registered.", code="MODEL_NOT_REGISTERED")
            entry = self._registry[name]
            if entry.is_loaded:
                return entry.instance

            # Unload other GPU models before loading a heavy stage on limited VRAM
            if self.staged_execution:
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
                    "min_vram_gb": entry.min_vram_gb,
                    "metadata": entry.metadata,
                }
                for name, entry in self._registry.items()
            }
