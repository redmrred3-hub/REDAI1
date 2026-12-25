"""Complete System Health Check for RED AI CORE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import get_core


def evaluate_health() -> dict:
    core = get_core()
    diag = core.diagnostics()
    storage = core.storage.storage_health()
    blender = core.blender_controller.status()
    paint = core.texture.hunyuan_paint_status()
    i23d = core.image_to_3d.availability()

    core_deps_ok = all(
        diag["dependencies"][name]["installed"]
        for name in ("numpy", "scipy", "PIL", "yaml", "trimesh", "pygltflib", "pymeshlab", "xatlas", "fastapi", "gradio")
    )
    kaggle_ai_ready = bool(
        i23d["cuda_available"]
        and i23d["dataset"]
        and i23d["shape_checkpoint"]
        and i23d["shape_config"]
        and i23d["source_repo"]
        and diag["dependencies"]["torch"]["installed"]
        and diag["dependencies"]["pymeshlab"]["installed"]
        and diag["dependencies"]["xatlas"]["installed"]
        and diag["dependencies"]["cv2"]["installed"]
        and diag["dependencies"]["skimage"]["installed"]
    )

    return {
        "status": "ok" if core_deps_ok else "degraded",
        "environment": diag["environment"],
        "core_dependencies_ok": core_deps_ok,
        "kaggle_neural_3d_ready": kaggle_ai_ready,
        "hunyuan_paint_ready": paint["available"],
        "hunyuan_paint_notes": paint["blocking_reasons"],
        "blender_detected": blender["blender_detected"],
        "blender_bridge_connected": blender["bridge_connected"],
        "storage": storage,
        "gpu": diag["gpu"],
        "compatibility_notes": diag["compatibility_notes"],
        "diagnostics": diag,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RED AI Complete System Health Check")
    parser.add_argument("--json", action="store_true", help="Print full JSON health report.")
    args = parser.parse_args()

    report = evaluate_health()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== RED AI SYSTEM HEALTH CHECK ===")
        print(f"Overall Core Status:     {report['status'].upper()}")
        print(f"Runtime Environment:     {report['environment']}")
        print(f"Core Dependencies OK:    {report['core_dependencies_ok']}")
        print(f"Kaggle Neural 3D Ready:  {report['kaggle_neural_3d_ready']}")
        print(f"Hunyuan3D-Paint Ready:   {report['hunyuan_paint_ready']}")
        print(f"Blender 5.1 Detected:    {report['blender_detected']}")
        print(f"Blender Bridge Live:     {report['blender_bridge_connected']}")
        print(f"Primary GPU:             {report['gpu'].get('primary_gpu')} (CUDA={report['gpu'].get('cuda_available')})")
        if report["compatibility_notes"]:
            print("\nCompatibility Notes:")
            for n in report["compatibility_notes"]:
                print(f"  * {n}")
    return 0 if report["core_dependencies_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
