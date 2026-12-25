"""Strict Kaggle launcher for neural Text -> Image -> Hunyuan3D-2.1 -> GLB."""
from __future__ import annotations
import argparse, json, os, shutil, sys
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", default="/kaggle/working/RED_AI_CORE/output/RED_AI_text_to_3d.glb")
    p.add_argument("--text-image-model", default=os.environ.get("RED_AI_TEXT_IMAGE_MODEL", ""))
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--octree-resolution", type=int, default=192)
    p.add_argument("--num-chunks", type=int, default=8000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-image-color-projection", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    if not args.prompt.strip() or args.steps < 1 or args.octree_resolution < 64 or args.num_chunks < 1:
        print("BLOCKER: provide a prompt, positive steps/chunks, and octree resolution >= 64.")
        return 2
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["RED_AI_OUTPUT"] = str(output.parent)
    try:
        import torch, trimesh
        from config import ConfigManager
        from core.core import RedAICore
    except Exception as exc:
        print(f"BLOCKER: RED AI imports failed: {type(exc).__name__}: {exc}")
        return 3
    cfg = ConfigManager()
    ds = cfg.dataset_paths()
    checkpoint, shape_config = ds["shape_checkpoint"], ds["shape_config"]
    source = ds["hunyuan_repo"] / "hy3dshape" / "hy3dshape" / "pipelines.py"
    report = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "dataset_root": str(ds["dataset_root"]),
        "shape_subfolder": str(cfg.get("datasets.shape_subfolder")),
        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else 0,
        "hunyuan_source": str(ds["hunyuan_repo"]),
        "text_image_model": args.text_image_model or cfg.get("generation.text_to_image.model_id", cfg.get("text_to_3d.default_model_id", "stabilityai/sd-turbo")),
    }
    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        print("BLOCKER: CUDA unavailable; enable a Kaggle GPU accelerator.")
        return 4
    missing = [str(p) for p in (checkpoint, shape_config, source) if not p.is_file()]
    if missing:
        print("BLOCKER: missing required Hunyuan files:\n" + "\n".join(missing))
        print(json.dumps(report, indent=2))
        return 5
    overrides = {"image_to_3d": {"default_num_chunks": args.num_chunks}}\n    if args.text_image_model:\n        overrides.setdefault("generation", {}).setdefault("text_to_image", {})["model_id"] = args.text_image_model
    core = None
    try:
        print("RED AI NEURAL TEXT-TO-3D PREFLIGHT\n" + json.dumps(report, indent=2))
        print("Procedural fallback is disabled.")
        core = RedAICore(overrides=overrides)
        availability = core.image_to_3d.availability()
        required = ("cuda_available", "source_repo", "shape_checkpoint", "shape_config")
        blocked = [key for key in required if not availability.get(key)]
        if blocked:
            raise RuntimeError("Image-to-3D preflight failed: " + ", ".join(blocked))
        result = core.text_to_3d.generate(
            prompt=args.prompt, steps=args.steps, octree_resolution=args.octree_resolution,
            seed=args.seed, export_formats=["glb"], allow_procedural_fallback=False,
            project_colors=not args.no_image_color_projection, enhance_prompt=True,
        )
        if result.get("pipeline") != "text_to_image_to_3d" or not result.get("neural_generation"):
            raise RuntimeError("Both neural stages did not report success; refusing fallback output.")
        generated = Path(result.get("glb_path") or result.get("mesh_path", ""))
        if not generated.is_file() or generated.stat().st_size < 256:
            raise RuntimeError(f"Generated GLB is missing or too small: {generated}")
        if generated.resolve() != output:
            shutil.copy2(generated, output)
        mesh = trimesh.load(str(output), force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices) or not len(mesh.faces):
            raise RuntimeError("GLB reload/geometry validation failed.")
        result_report = {
            "status": "PASS", "pipeline": result["pipeline"], "neural_generation": True,
            "prompt": args.prompt, "reference_image": result.get("reference_image"),
            "output": str(output), "size_mib": round(output.stat().st_size / 1024**2, 2),
            "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
            "bounds": mesh.bounds.tolist(), "seed": args.seed,
            "hunyuan_steps": args.steps, "octree_resolution": args.octree_resolution,
            "num_chunks": args.num_chunks,
        }
        report_path = output.with_suffix(".report.json")
        report_path.write_text(json.dumps(result_report, indent=2), encoding="utf-8")
        print("END-TO-END RESULT\n" + json.dumps(result_report, indent=2))
        print("Report:", report_path)
        return 0
    except Exception as exc:
        print(f"NEURAL TEXT-TO-3D FAILED: {type(exc).__name__}: {exc}")
        return 10
    finally:
        if core is not None:
            try:
                core.models.unload_all()
            except Exception:
                pass

if __name__ == "__main__":
    raise SystemExit(main())
