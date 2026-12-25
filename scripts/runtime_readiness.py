"""Read-only runtime readiness audit for RED AI.

This command inspects configured paths and optional runtime dependencies. It does
not download weights, initialize model pipelines, generate meshes, launch Blender,
or open Unreal Editor.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _file_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else 0,
    }


def build_report() -> dict[str, Any]:
    # Importing configuration is intentionally the only RED AI subsystem import.
    from config import ConfigManager

    cfg = ConfigManager()
    ds = cfg.dataset_paths()
    shape_repo = ds["hunyuan_repo"]
    blender_executable = str(cfg.get("blender.executable_path", "") or "").strip()
    blender_path = Path(blender_executable).expanduser() if blender_executable else None
    blender_on_path = shutil.which(blender_executable) if blender_executable else None

    required_files = {
        "shape_checkpoint": _file_status(ds["shape_checkpoint"]),
        "shape_config": _file_status(ds["shape_config"]),
        "hunyuan_pipeline_source": _file_status(
            shape_repo / "hy3dshape" / "hy3dshape" / "pipelines.py"
        ),
    }

    vae_subfolder = str(cfg.get("datasets.vae_subfolder", "hunyuan3d-vae-v2-1"))
    vae_checkpoint_name = str(cfg.get("datasets.vae_checkpoint_name", "model.fp16.ckpt"))
    vae_config_name = str(cfg.get("datasets.vae_config_name", "config.yaml"))
    vae_root = ds["dataset_root"] / vae_subfolder
    optional_files = {
        "vae_checkpoint": _file_status(vae_root / vae_checkpoint_name),
        "vae_config": _file_status(vae_root / vae_config_name),
    }

    modules = {
        name: _module_available(name)
        for name in ("torch", "trimesh", "PIL", "diffusers", "transformers", "gradio")
    }

    cuda = False
    gpu_names: list[str] = []
    if modules["torch"]:
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            if cuda:
                gpu_names = [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ]
        except Exception:
            # Readiness audit should report an unavailable runtime, not crash.
            cuda = False

    blender_exists = bool(
        (blender_path and blender_path.is_file()) or blender_on_path
    )
    required_ok = all(item["is_file"] for item in required_files.values())
    report = {
        "mode": "read_only_readiness_audit",
        "python": sys.version.split()[0],
        "environment": cfg.environment,
        "workspace": str(cfg.path("workspace")),
        "hunyuan": {
            "dataset_root": str(ds["dataset_root"]),
            "source_repository": str(shape_repo),
            "required_files": required_files,
            "optional_texture_vae_files": optional_files,
            "required_shape_assets_ready": required_ok,
        },
        "runtime": {
            "modules": modules,
            "cuda_available": cuda,
            "gpu_names": gpu_names,
        },
        "blender": {
            "configured_executable": blender_executable or None,
            "executable_available": blender_exists,
            "bridge_host": str(cfg.get("blender.host", "127.0.0.1")),
            "bridge_port": int(cfg.get("blender.port", 8765)),
            "bridge_checked": False,
            "note": "The audit does not launch Blender or probe its control socket.",
        },
        "unreal": {
            "target_version": str(cfg.get("unreal.target_version", "5.8")),
            "exporter_module_available": _module_available("exports.unreal_exporter"),
            "editor_checked": False,
            "note": "The audit does not launch Unreal Editor or import assets.",
        },
        "safety": {
            "weights_downloaded": False,
            "model_pipeline_loaded": False,
            "inference_run": False,
            "mesh_generated": False,
            "blender_launched": False,
            "unreal_launched": False,
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()
    try:
        report = build_report()
    except Exception as exc:
        print(f"Readiness audit could not complete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("RED AI — READ-ONLY RUNTIME READINESS")
        print(f"Environment: {report['environment']}")
        print(f"Python: {report['python']}")
        print(f"Hunyuan shape assets: {'READY' if report['hunyuan']['required_shape_assets_ready'] else 'INCOMPLETE'}")
        for name, item in report["hunyuan"]["required_files"].items():
            print(f"  {'OK' if item['is_file'] else 'MISSING'}  {name}: {item['path']}")
        print(f"CUDA: {'AVAILABLE' if report['runtime']['cuda_available'] else 'NOT AVAILABLE'}")
        print(f"Blender executable: {'FOUND' if report['blender']['executable_available'] else 'NOT CONFIGURED / NOT FOUND'}")
        print(f"Unreal exporter module: {'AVAILABLE' if report['unreal']['exporter_module_available'] else 'MISSING'}")
        print("Safety: no weights downloaded, no inference, no mesh generation, no applications launched.")
    return 0 if report["hunyuan"]["required_shape_assets_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
