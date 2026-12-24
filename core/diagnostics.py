"""System diagnostics and dependency compatibility checks for RED AI CORE."""
from __future__ import annotations

import importlib
import importlib.util
import platform
import shutil
import sys
from typing import Any, Dict, List

from config import ConfigManager


def _package_status(import_name: str, pip_name: str | None = None) -> Dict[str, Any]:
    spec = importlib.util.find_spec(import_name)
    if spec is None:
        return {"installed": False, "version": None, "package": pip_name or import_name}
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "unknown")
        return {"installed": True, "version": str(version), "package": pip_name or import_name}
    except Exception as exc:
        return {
            "installed": True,
            "version": None,
            "import_error": f"{type(exc).__name__}: {exc}",
            "package": pip_name or import_name,
        }


def run_system_diagnostics(
    config: ConfigManager | None = None,
    hardware: Any = None,
    model_manager: Any = None,
) -> Dict[str, Any]:
    """Inspect runtime, GPU, datasets, Hunyuan3D-2.1 compatibility, and Blender availability."""
    cfg = config or ConfigManager()
    cfg.ensure_directories()
    ds = cfg.dataset_paths()

    dependencies = {
        "numpy": _package_status("numpy"),
        "scipy": _package_status("scipy"),
        "PIL": _package_status("PIL", "Pillow"),
        "yaml": _package_status("yaml", "PyYAML"),
        "trimesh": _package_status("trimesh"),
        "pygltflib": _package_status("pygltflib"),
        "gradio": _package_status("gradio"),
        "fastapi": _package_status("fastapi"),
        "torch": _package_status("torch"),
        "torchvision": _package_status("torchvision"),
        "transformers": _package_status("transformers"),
        "diffusers": _package_status("diffusers"),
        "accelerate": _package_status("accelerate"),
        "safetensors": _package_status("safetensors"),
        "einops": _package_status("einops"),
        "omegaconf": _package_status("omegaconf"),
        "cv2": _package_status("cv2", "opencv-python-headless"),
        "skimage": _package_status("skimage", "scikit-image"),
        "pymeshlab": _package_status("pymeshlab"),
        "rembg": _package_status("rembg"),
        "xatlas": _package_status("xatlas"),
        "custom_rasterizer": _package_status("custom_rasterizer"),
        "mesh_inpaint_processor": _package_status("mesh_inpaint_processor"),
    }

    compatibility_notes: List[str] = []
    if not dependencies["pymeshlab"]["installed"]:
        compatibility_notes.append(
            "pymeshlab missing: hy3dshape/__init__.py eagerly imports postprocessors.py which requires pymeshlab."
        )
    if not dependencies["cv2"]["installed"]:
        compatibility_notes.append(
            "cv2 (opencv) missing: hy3dshape/__init__.py eagerly imports preprocessors.py which requires cv2."
        )
    if not dependencies["skimage"]["installed"]:
        compatibility_notes.append(
            "skimage (scikit-image) missing: Hunyuan3D MCSurfaceExtractor requires skimage.measure.marching_cubes."
        )
    if not dependencies["custom_rasterizer"]["installed"]:
        compatibility_notes.append(
            "custom_rasterizer not compiled: Hunyuan3D-Paint will fall back to procedural/UV PBR texture generation."
        )

    gpu_report: Dict[str, Any] = {}
    memory_report: Dict[str, Any] = {}
    disk_report: Dict[str, Any] = {}
    if hardware is not None:
        snap = hardware.snapshot()
        gpu_report = snap["gpu"]
        memory_report = snap["memory"]
        disk_report = snap["disk"]
    else:
        try:
            from core.hardware import HardwareMonitor

            snap = HardwareMonitor(cfg.path("workspace"), cfg.get("storage.kaggle_working_limit_gb", 20.0)).snapshot()
            gpu_report = snap["gpu"]
            memory_report = snap["memory"]
            disk_report = snap["disk"]
        except Exception as exc:
            gpu_report = {"error": f"{type(exc).__name__}: {exc}"}

    blender_exe = cfg.get("blender.executable_path") or shutil.which("blender") or ""
    report: Dict[str, Any] = {
        "app": cfg.get("app.name", "RED AI") or "RED AI",
        "version": cfg.get("app.version"),
        "environment": cfg.environment,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "workspace": str(cfg.path("workspace")),
        "output_dir": str(cfg.path("output_dir")),
        "logs_dir": str(cfg.path("logs_dir")),
        "dataset_root_exists": ds["dataset_root"].is_dir(),
        "shape_checkpoint_exists": ds["shape_checkpoint"].is_file(),
        "shape_config_exists": ds["shape_config"].is_file(),
        "paint_dir_exists": ds["paint_dir"].is_dir(),
        "repo_exists": (ds["hunyuan_repo"] / "hy3dshape" / "hy3dshape" / "pipelines.py").is_file(),
        "dataset_root": str(ds["dataset_root"]),
        "repo_path": str(ds["hunyuan_repo"]),
        "gpu": gpu_report,
        "memory": memory_report,
        "disk": disk_report,
        "dependencies": dependencies,
        "compatibility_notes": compatibility_notes,
        "blender_detected": bool(blender_exe),
        "blender_executable": blender_exe,
        "models": model_manager.status() if model_manager else {},
    }

    # Preserve legacy top-level keys expected by Stage 1 diagnostics consumers
    if gpu_report.get("torch_installed"):
        report["torch"] = gpu_report.get("torch_version")
        report["cuda_available"] = gpu_report.get("cuda_available")
        if gpu_report.get("primary_gpu"):
            report["gpu_name"] = gpu_report.get("primary_gpu")
            report["gpu_free_gb"] = gpu_report.get("free_vram_gb")
            report["gpu_total_gb"] = gpu_report.get("total_vram_gb")
    if dependencies["gradio"]["installed"]:
        report["gradio"] = dependencies["gradio"]["version"]

    return report
