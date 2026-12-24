"""Image (or existing mesh) -> finished asset.

python -m maker.run --image chair.png --out out
python -m maker.run --mesh shape.glb --textures /kaggle/input/a23d-pbr-materials-sample/<material>
"""
import argparse, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_blender(root="/kaggle/input", workdir="/kaggle/working/blender"):
    """BLENDER_PATH, then PATH, then a folder or Linux tarball in the dataset."""
    for hit in (os.environ.get("BLENDER_PATH"), shutil.which("blender")):
        if hit and Path(hit).is_file():
            return hit

    def search(base):
        return next((p for p in Path(base).rglob("blender") if p.is_file()), None)

    exe = search(workdir) or search(root)
    if not exe:
        tar = next(Path(root).rglob("blender-*linux*.tar.*"), None)
        if not tar:
            raise FileNotFoundError("Blender not found; set BLENDER_PATH (a Linux build is required)")
        with tarfile.open(tar) as archive:
            archive.extractall(workdir, filter="tar")
        exe = search(workdir)
    if not os.access(exe, os.X_OK):  # datasets are read-only and can lose the exec bit
        copy = Path(workdir)
        shutil.copytree(exe.parent, copy, dirs_exist_ok=True)
        exe = copy / "blender"
        exe.chmod(0o755)
    return str(exe)


def default_steps(textures=None, rig=False, bake=True):
    steps = [{"do": "cleanup"}, {"do": "uv"}, {"do": "material", "textures": textures}]
    if bake:
        steps.append({"do": "bake"})
    if rig:
        steps += [{"do": "rig"}, {"do": "animate"}]
    return steps + [{"do": "export"}]


def generate_shape(image):
    """Uses the repo's existing Hunyuan3D-2.1 adapter."""
    from core.core import RedAICore
    from engines.image_to_3d.hunyuan_adapter import HunyuanImageTo3DEngine
    return HunyuanImageTo3DEngine(RedAICore()).generate(image, export_formats=["glb"])


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--mesh")
    source.add_argument("--catalog", action="store_true", help="list every Blender operator")
    ap.add_argument("--textures")
    ap.add_argument("--steps", help="JSON file with a custom step list")
    ap.add_argument("--rig", action="store_true")
    ap.add_argument("--no-bake", action="store_true")
    ap.add_argument("--out", default="maker_output")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    job = {"out": str(out), "catalog": a.catalog, "steps": []}
    if not a.catalog:
        mesh = generate_shape(a.image)["glb_path"] if a.image else a.mesh
        job["mesh"] = str(Path(mesh).resolve())
        job["steps"] = (json.loads(Path(a.steps).read_text()) if a.steps
                        else default_steps(a.textures, a.rig, not a.no_bake))
    job_file = out / "job.json"
    job_file.write_text(json.dumps(job, indent=2))
    sys.exit(subprocess.call([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1",
                              "-P", str(HERE / "blender_brain.py"), "--", str(job_file)]))


if __name__ == "__main__":
    main()
