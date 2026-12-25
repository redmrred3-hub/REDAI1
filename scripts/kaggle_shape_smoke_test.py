"""Run a real Hunyuan3D-2.1 shape-generation smoke test in a Kaggle GPU session.

Example:
  python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Input PNG/JPG/WEBP image")
    parser.add_argument("--output", default="/kaggle/working/RED_AI_CORE/output/RED_AI_shape_smoke.glb")
    parser.add_argument("--dataset-root", default=os.environ.get("RED_AI_HUNYUAN_DATASET", ""))
    parser.add_argument("--repo-root", default=os.environ.get("RED_AI_HUNYUAN_REPO", ""))
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-1")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--num-chunks", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = Path(args.image).expanduser()
    output_path = Path(args.output).expanduser()
    dataset_root = Path(args.dataset_root).expanduser() if args.dataset_root else None
    if dataset_root is None:
        try:
            from config import ConfigManager
            dataset_root = ConfigManager().dataset_paths()["dataset_root"]
        except Exception as exc:
            print(f"Could not auto-resolve the Hunyuan dataset path: {exc}")
    if args.repo_root:
        repo_root = Path(args.repo_root).expanduser()
    else:
        try:
            from config import ConfigManager
            repo_root = ConfigManager().dataset_paths()["hunyuan_repo"]
        except Exception as exc:
            print(f"Could not auto-resolve the Hunyuan source path: {exc}")
            return 7
    checkpoint_name = "model.fp16.ckpt"
    config_name = "config.yaml"

    if not image_path.is_file():
        print(f"BLOCKER: input image not found: {image_path}")
        return 2
    if dataset_root is None:
        print("BLOCKER: set RED_AI_HUNYUAN_DATASET or pass --dataset-root.")
        return 3

    checkpoint = dataset_root / args.subfolder / checkpoint_name
    config = dataset_root / args.subfolder / config_name
    pipeline_file = repo_root / "hy3dshape" / "hy3dshape" / "pipelines.py"
    missing = [str(p) for p in (checkpoint, config, pipeline_file) if not p.is_file()]
    if missing:
        print("BLOCKER: required Hunyuan files are missing:")
        print("\n".join(missing))
        return 4

    try:
        import torch
        from PIL import Image
        import trimesh
    except Exception as exc:
        print(f"BLOCKER: runtime dependency import failed: {type(exc).__name__}: {exc}")
        return 5

    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "dataset_root": str(dataset_root),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "image": str(image_path),
    }
    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        print("BLOCKER: CUDA is unavailable. Select a Kaggle GPU accelerator.")
        return 6

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        report.setdefault("gpus", []).append({
            "name": props.name,
            "vram_gib": round(props.total_memory / (1024 ** 3), 2),
        })
    print("RUNTIME")
    print(json.dumps(report, indent=2))

    shape_pkg_root = repo_root / "hy3dshape"
    sys.path.insert(0, str(shape_pkg_root))
    try:
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    except Exception as exc:
        print(f"BLOCKER: Hunyuan import failed: {type(exc).__name__}: {exc}")
        return 7

    pipeline = None
    try:
        print("Loading Hunyuan3D-2.1 shape checkpoint...")
        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            str(dataset_root),
            subfolder=args.subfolder,
            use_safetensors=False,
            variant="fp16",
            device="cuda",
            dtype=torch.float16,
        )
        if hasattr(pipeline, "enable_model_cpu_offload"):
            pipeline.enable_model_cpu_offload()
            print("Enabled model CPU offload for the Kaggle T4 smoke test.")
        with Image.open(image_path) as source:
            image = source.convert("RGBA")
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        print("Generating shape...")
        with torch.inference_mode():
            result = pipeline(
                image=image,
                num_inference_steps=args.steps,
                guidance_scale=5.0,
                generator=generator,
                octree_resolution=args.octree_resolution,
                num_chunks=args.num_chunks,
                output_type="trimesh",
                enable_pbar=True,
            )
        if not result:
            raise RuntimeError("Hunyuan returned an empty result list.")
        mesh = result[0]
        if isinstance(mesh, (list, tuple)):
            mesh = mesh[0]
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected trimesh.Trimesh, got {type(mesh).__name__}")
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise RuntimeError("Hunyuan returned an empty mesh.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(output_path), file_type="glb")
        if not output_path.is_file() or output_path.stat().st_size < 256:
            raise RuntimeError("GLB export failed or produced an unexpectedly small file.")

        verification = trimesh.load(str(output_path), force="mesh")
        result_report = {
            "status": "PASS",
            "output": str(output_path),
            "size_mib": round(output_path.stat().st_size / (1024 ** 2), 2),
            "vertices": int(len(verification.vertices)),
            "faces": int(len(verification.faces)),
            "bounds": verification.bounds.tolist(),
            "steps": args.steps,
            "octree_resolution": args.octree_resolution,
        }
        print("RESULT")
        print(json.dumps(result_report, indent=2))
        return 0
    except Exception as exc:
        print(f"GENERATION FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        if pipeline is not None:
            del pipeline
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
