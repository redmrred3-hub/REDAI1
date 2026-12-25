"""Read-only compatibility report for the Kaggle Hunyuan3D-2.1 runtime.

This script does not install packages, create environments, load model weights,
import the Hunyuan pipeline, run inference, or generate assets. It compares the
active Kaggle interpreter against the upstream environment documented by
Hunyuan3D-2.1 and reports drift without changing the CUDA PyTorch installation.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

BASELINE = {
    "python": "3.10",
    "torch": "2.5.1",
    "cuda": "12.4",
}
PACKAGES = (
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface-hub",
    "numpy",
    "scipy",
    "einops",
    "omegaconf",
    "pymeshlab",
    "trimesh",
    "xatlas",
    "gradio",
    "Pillow",
)
OPTIONAL_EXTENSIONS = (
    "custom_rasterizer",
    "mesh_inpaint_processor",
)


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def _module_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _torch_report() -> dict[str, Any]:
    result: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_build": None,
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "error": None,
    }
    try:
        import torch

        result.update(
            installed=True,
            version=str(torch.__version__),
            cuda_build=str(torch.version.cuda) if torch.version.cuda else None,
            cuda_available=bool(torch.cuda.is_available()),
            gpu_count=int(torch.cuda.device_count()),
        )
        if result["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                result["gpus"].append({
                    "index": index,
                    "name": props.name,
                    "vram_gib": round(props.total_memory / (1024 ** 3), 2),
                })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _git_commit(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def build_report() -> dict[str, Any]:
    torch_info = _torch_report()
    package_versions = {name: _version(name) for name in PACKAGES}
    hunyuan_root = Path("/kaggle/working/RED_AI_CORE/third_party/Hunyuan3D-2.1")
    python310 = shutil.which("python3.10") or shutil.which("python3.10.exe")

    python_match = platform.python_version().startswith(BASELINE["python"] + ".")
    torch_match = str(torch_info.get("version") or "").split("+")[0] == BASELINE["torch"]
    cuda_match = str(torch_info.get("cuda_build") or "") == BASELINE["cuda"]

    blockers: list[str] = []
    warnings: list[str] = []
    if not torch_info["installed"]:
        blockers.append("PyTorch cannot be imported by the active interpreter.")
    elif not torch_info["cuda_available"]:
        blockers.append("CUDA is unavailable; select a Kaggle GPU runtime.")
    if not python_match:
        warnings.append(
            f"Python baseline is {BASELINE['python']}; active runtime is {platform.python_version()}."
        )
    if not torch_match:
        warnings.append(
            f"Documented PyTorch baseline is {BASELINE['torch']}; active runtime is {torch_info.get('version')}."
        )
    if not cuda_match:
        warnings.append(
            f"Documented CUDA build is {BASELINE['cuda']}; active PyTorch CUDA build is {torch_info.get('cuda_build')}."
        )
    missing_packages = [name for name, version in package_versions.items() if version is None]
    if missing_packages:
        warnings.append("Missing Python distributions: " + ", ".join(missing_packages) + ".")
    missing_extensions = [name for name in OPTIONAL_EXTENSIONS if not _module_spec(name)]
    if missing_extensions:
        warnings.append(
            "Optional Hunyuan3D-Paint extensions are unavailable: "
            + ", ".join(missing_extensions)
            + ". Shape generation is a separate capability; Paint may use its fallback path."
        )

    return {
        "mode": "read_only_hunyuan_runtime_compatibility",
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python310_executable_found": python310,
        "baseline": BASELINE,
        "baseline_matches": {
            "python": python_match,
            "torch": torch_match,
            "cuda": cuda_match,
        },
        "torch": torch_info,
        "packages": package_versions,
        "optional_paint_extensions": {
            name: _module_spec(name) for name in OPTIONAL_EXTENSIONS
        },
        "hunyuan_source": {
            "path": str(hunyuan_root),
            "exists": hunyuan_root.is_dir(),
            "commit": _git_commit(hunyuan_root),
        },
        "blockers": blockers,
        "warnings": warnings,
        "safety": {
            "packages_installed_or_changed": False,
            "torch_replaced": False,
            "model_weights_loaded": False,
            "pipeline_imported": False,
            "inference_run": False,
            "mesh_generated": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()
    report = build_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("RED AI — READ-ONLY HUNYUAN RUNTIME COMPATIBILITY")
        print(f"Python: {report['python']} (baseline {BASELINE['python']})")
        print(f"PyTorch: {report['torch']['version']} (baseline {BASELINE['torch']})")
        print(f"CUDA build: {report['torch']['cuda_build']} (baseline {BASELINE['cuda']})")
        print(f"CUDA available: {report['torch']['cuda_available']}")
        print(f"GPU devices: {report['torch']['gpu_count']}")
        print(f"Python 3.10 executable: {report['python310_executable_found'] or 'not found'}")
        print(f"Hunyuan source commit: {report['hunyuan_source']['commit'] or 'not detected'}")
        for item in report["blockers"]:
            print("BLOCKER:", item)
        for item in report["warnings"]:
            print("WARNING:", item)
        print("No packages changed; no model loaded; no inference or generation performed.")
    return 2 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
