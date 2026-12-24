"""Read-only Kaggle preflight for RED AI.

This script does not install packages, download model weights, or modify datasets.
Run it before any GPU setup or inference.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

WEIGHT_NAMES = ("model.fp16.ckpt", "model.safetensors", "pytorch_model.bin")
CONFIG_NAMES = ("config.yaml", "config.json")


def _find_files(root: Path, names: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    if not root.exists():
        return found
    for name in names:
        found.extend(p for p in root.rglob(name) if p.is_file())
    return found


def _torch_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpus": [],
    }
    try:
        import torch  # type: ignore
        report.update(
            installed=True,
            version=torch.__version__,
            cuda_available=bool(torch.cuda.is_available()),
            cuda_version=torch.version.cuda,
            gpu_count=torch.cuda.device_count(),
        )
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            report["gpus"].append({
                "index": index,
                "name": props.name,
                "total_vram_gib": round(props.total_memory / (1024 ** 3), 2),
            })
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def inspect() -> dict[str, Any]:
    working = Path("/kaggle/working")
    inputs = Path("/kaggle/input")
    disk_path = working if working.exists() else Path.cwd()
    usage = shutil.disk_usage(disk_path)

    # Search only likely model folders; avoid scanning every dataset file.
    candidates = [
        inputs / "datasets" / "volo000" / "red-ai-hunyuan3d-2-1-models",
        inputs / "volo000" / "red-ai-hunyuan3d-2-1-models",
        inputs,
    ]
    roots = [p for p in candidates if p.exists()]
    weights: list[Path] = []
    configs: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root.resolve())
        if key in seen:
            continue
        seen.add(key)
        weights.extend(_find_files(root, WEIGHT_NAMES))
        configs.extend(_find_files(root, CONFIG_NAMES))
        if any("dit" in str(p).lower() or "shape" in str(p).lower() for p in weights):
            break

    shape_weights = [p for p in weights if "dit" in str(p).lower() or "shape" in str(p).lower()]
    shape_configs = [p for p in configs if "dit" in str(p).lower() or "shape" in str(p).lower()]
    torch_info = _torch_report()
    compatibility_notes = []
    if sys.version_info[:2] != (3, 10):
        compatibility_notes.append(
            "Hunyuan3D-2.1 upstream documents Python 3.10; this runtime uses "
            + sys.version.split()[0] + ". Import and inference compatibility must be verified."
        )
    if torch_info.get("version") and not str(torch_info["version"]).startswith("2.5.1"):
        compatibility_notes.append(
            "The tested Hunyuan environment used PyTorch 2.5.1; installed version is "
            + str(torch_info["version"]) + ". Keep the Kaggle CUDA build and verify upstream compatibility."
        )
    if torch_info.get("cuda_version") and str(torch_info["cuda_version"]) != "12.4":
        compatibility_notes.append(
            "The documented environment used CUDA 12.4; runtime reports CUDA "
            + str(torch_info["cuda_version"]) + "."
        )
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or inputs.exists()),
        "torch": torch_info,
        "compatibility_notes": compatibility_notes,
        "disk": {
            "path": str(disk_path),
            "free_gib": round(usage.free / (1024 ** 3), 2),
            "total_gib": round(usage.total / (1024 ** 3), 2),
        },
        "dataset_roots_checked": [str(p) for p in roots],
        "shape_checkpoint_candidates": [str(p) for p in shape_weights[:10]],
        "config_candidates": [str(p) for p in shape_configs[:10]],
    }


def main() -> int:
    report = inspect()
    print(json.dumps(report, indent=2))
    for note in report.get("compatibility_notes", []):
        print("COMPATIBILITY WARNING:", note)
    torch_info = report["torch"]
    if not torch_info["installed"]:
        print("\nBLOCKER: PyTorch is not importable.")
        return 2
    if not torch_info["cuda_available"]:
        print("\nBLOCKER: CUDA is unavailable. Select a Kaggle GPU accelerator; do not install CPU-only torch over the Kaggle runtime.")
        return 3
    if not report["shape_checkpoint_candidates"]:
        print("\nBLOCKER: Hunyuan3D DiT shape checkpoint was not found under /kaggle/input (a VAE-only file is not sufficient).")
        return 4
    if not report["config_candidates"]:
        print("\nBLOCKER: Hunyuan3D DiT shape config was not found under /kaggle/input.")
        return 5
    print("\nPREFLIGHT: CUDA and at least one checkpoint candidate detected. Full model compatibility is not yet proven.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
