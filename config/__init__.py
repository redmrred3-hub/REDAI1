"""Configuration management for RED AI CORE."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "default_config.yaml"


def detect_environment() -> str:
    """Detect whether RED AI is running in Kaggle or a local workstation."""
    env_override = os.environ.get("RED_AI_ENV", "").strip().lower()
    if env_override in {"kaggle", "local"}:
        return env_override
    if Path("/kaggle/input").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    return "local"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class ConfigManager:
    """Loads, resolves, validates, and persists RED AI configuration."""

    def __init__(self, config_path: Optional[Path | str] = None, overrides: Optional[Dict[str, Any]] = None):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self._raw = self._load_yaml(self.config_path)
        self.environment = self._resolve_environment()

        # Load persisted Studio/user choices on restart when using the canonical
        # default config. Explicit config files remain isolated and predictable.
        if config_path is None:
            raw_paths = self._raw.get("paths", {})
            workspace = self._resolve_workspace(raw_paths)
            storage_override = os.environ.get("RED_AI_STORAGE", "").strip()
            storage_candidate = Path(storage_override) if storage_override else Path(str(raw_paths.get("storage_dir") or "storage"))
            storage_dir = storage_candidate if storage_candidate.is_absolute() else workspace / storage_candidate
            active_config = storage_dir / "active_config.yaml"
            if active_config.is_file():
                self._raw = _deep_merge(self._raw, self._load_yaml(active_config))
                self.environment = self._resolve_environment()

        if overrides:
            self._raw = _deep_merge(self._raw, overrides)
        self.data = self._apply_runtime_resolution(self._raw)

    @staticmethod
    def _load_yaml(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration root must be a mapping in {path}")
        return loaded

    def _resolve_environment(self) -> str:
        configured = str(self._raw.get("app", {}).get("environment", "auto")).lower()
        if configured in {"kaggle", "local"}:
            return configured
        return detect_environment()

    def _resolve_workspace(self, raw_paths: Dict[str, Any]) -> Path:
        env_ws = os.environ.get("RED_AI_WORKSPACE", "").strip()
        if env_ws:
            return Path(env_ws).resolve()
        cfg_ws = str(raw_paths.get("workspace", "") or "").strip()
        if cfg_ws:
            return Path(cfg_ws).resolve()
        if self.environment == "kaggle":
            # Keep generated assets, checkpoints, and cloned model source outside
            # the Git checkout so Kaggle outputs cannot dirty the repository.
            return Path("/kaggle/working/RED_AI_CORE")
        return REPO_ROOT

    def _apply_runtime_resolution(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        cfg = copy.deepcopy(raw)
        paths = cfg.setdefault("paths", {})
        workspace = self._resolve_workspace(paths)
        paths["workspace"] = str(workspace)
        paths["repo_root"] = str(REPO_ROOT)

        path_keys = {
            "assets_dir": ("RED_AI_ASSETS", "assets"),
            "model_library_dir": ("RED_AI_MODEL_LIBRARY", "model_library"),
            "exports_dir": ("RED_AI_EXPORTS", "exports"),
            "storage_dir": ("RED_AI_STORAGE", "storage"),
            "logs_dir": ("RED_AI_LOGS", "logs"),
            "backups_dir": ("RED_AI_BACKUPS", "backups"),
            "third_party_dir": ("RED_AI_THIRD_PARTY", "third_party"),
        }
        for key, (env_var, default_rel) in path_keys.items():
            env_val = os.environ.get(env_var, "").strip()
            candidate = Path(env_val) if env_val else Path(str(paths.get(key) or default_rel))
            if not candidate.is_absolute():
                candidate = workspace / candidate
            paths[key] = str(candidate.resolve())

        output_override = os.environ.get("RED_AI_OUTPUT", "").strip()
        paths["output_dir"] = str(Path(output_override).resolve()) if output_override else str((workspace / "output").resolve())

        datasets = cfg.setdefault("datasets", {})
        ds_env = os.environ.get("RED_AI_HUNYUAN_DATASET", "").strip()
        if ds_env:
            datasets["hunyuan3d_2_1_root"] = str(Path(ds_env).resolve())
        shape_subfolder_env = os.environ.get("RED_AI_HUNYUAN_SHAPE_SUBFOLDER", "").strip()
        if shape_subfolder_env:
            normalized_subfolder = shape_subfolder_env.replace("\\", "/").strip("/")
            if not normalized_subfolder or ".." in Path(normalized_subfolder).parts:
                raise ValueError("RED_AI_HUNYUAN_SHAPE_SUBFOLDER must be a safe relative folder path.")
            datasets["shape_subfolder"] = normalized_subfolder
        elif self.environment == "kaggle":
            default_ds = Path(str(datasets.get("hunyuan3d_2_1_root", "")))
            if not (default_ds / str(datasets.get("shape_subfolder", "hunyuan3d-dit-v2-1")) / "model.fp16.ckpt").is_file():
                kaggle_input = Path("/kaggle/input")
                if kaggle_input.is_dir():
                    found = next(kaggle_input.rglob("hunyuan3d-dit-v2-1/model.fp16.ckpt"), None)
                    if found is not None:
                        datasets["hunyuan3d_2_1_root"] = str(found.parent.parent)

        repo_env = os.environ.get("RED_AI_HUNYUAN_REPO", "").strip()
        if repo_env:
            datasets["hunyuan3d_repo_path"] = str(Path(repo_env).resolve())
        else:
            repo_rel = Path(str(datasets.get("hunyuan3d_repo_subpath", "third_party/Hunyuan3D-2.1")))
            datasets["hunyuan3d_repo_path"] = str(
                (repo_rel if repo_rel.is_absolute() else workspace / repo_rel).resolve()
            )

        blender_cfg = cfg.setdefault("blender", {})
        blender_env = os.environ.get("BLENDER_EXECUTABLE", "").strip()
        if blender_env:
            blender_cfg["executable_path"] = blender_env
        if os.environ.get("RED_AI_BLENDER_HOST"):
            blender_cfg["host"] = os.environ["RED_AI_BLENDER_HOST"]
        if os.environ.get("RED_AI_BLENDER_PORT"):
            raw_port = os.environ["RED_AI_BLENDER_PORT"].strip()
            try:
                port = int(raw_port)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("RED_AI_BLENDER_PORT must be an integer from 1 to 65535.") from exc
            if not 1 <= port <= 65535:
                raise ValueError("RED_AI_BLENDER_PORT must be an integer from 1 to 65535.")
            blender_cfg["port"] = port

        return cfg

    def get(self, dotted_key: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        node = self.data
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value

    def path(self, key: str) -> Path:
        raw = self.get(f"paths.{key}")
        if not raw:
            raise KeyError(f"Unknown configured path key: {key}")
        return Path(raw)

    def ensure_directories(self) -> Dict[str, str]:
        created: Dict[str, str] = {}
        for key in (
            "workspace",
            "assets_dir",
            "model_library_dir",
            "exports_dir",
            "storage_dir",
            "logs_dir",
            "backups_dir",
            "output_dir",
        ):
            target = self.path(key)
            target.mkdir(parents=True, exist_ok=True)
            created[key] = str(target)
        return created

    @staticmethod
    def _safe_dataset_relative_path(value: Any, label: str) -> Path:
        raw = str(value or "").replace("\\", "/").strip()
        candidate = Path(raw)
        if (
            not raw
            or candidate.is_absolute()
            or raw.startswith("//")
            or (len(raw) >= 2 and raw[1] == ":")
            or ".." in candidate.parts
        ):
            raise ValueError(f"datasets.{label} must be a safe relative path beneath the dataset root.")
        return candidate

    def dataset_paths(self) -> Dict[str, Path]:
        root_value = self.get("datasets.hunyuan3d_2_1_root")
        ds_root = Path(str(root_value)).expanduser().resolve() if root_value else (
            Path("/kaggle/input") if self.environment == "kaggle" else self.path("model_library_dir") / "Hunyuan3D-2.1"
        )
        subfolder = self._safe_dataset_relative_path(
            self.get("datasets.shape_subfolder", "hunyuan3d-dit-v2-1"), "shape_subfolder"
        )
        ckpt_name = self._safe_dataset_relative_path(
            self.get("datasets.shape_checkpoint_name", "model.fp16.ckpt"), "shape_checkpoint_name"
        )
        cfg_name = self._safe_dataset_relative_path(
            self.get("datasets.shape_config_name", "config.yaml"), "shape_config_name"
        )
        paint_sub = self._safe_dataset_relative_path(
            self.get("datasets.paint_subfolder", "hunyuan3d-paint-pbr-v2-1"), "paint_subfolder"
        )
        repo_value = self.get("datasets.hunyuan3d_repo_path")
        repo_path = Path(str(repo_value)).expanduser().resolve() if repo_value else self.path("third_party_dir") / "Hunyuan3D-2.1"
        return {
            "dataset_root": ds_root,
            "shape_checkpoint": ds_root / subfolder / ckpt_name,
            "shape_config": ds_root / subfolder / cfg_name,
            "paint_dir": ds_root / paint_sub,
            "hunyuan_repo": repo_path,
        }

    def save_user_config(self, target_path: Optional[Path | str] = None) -> Path:
        dest = Path(target_path) if target_path else self.path("storage_dir") / "active_config.yaml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                yaml.safe_dump(self.data, handle, sort_keys=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, dest)
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise
        return dest

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)
