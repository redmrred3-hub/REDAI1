"""Image (or existing mesh) -> finished asset.

python -m maker.run --demo --humanoid --cape --skin --preview
python -m maker.run --image chair.png --out out
python -m maker.run --mesh shape.glb --textures /kaggle/input/a23d-pbr-materials-sample/<material>
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz"
SHA256 = "32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe"


def download_blender(workdir="/tmp/maker_blender"):
    """Official 5.3.1 build, checksum verified. Needs internet."""
    workdir = Path(workdir)
    exe = workdir / "blender-5.3.1-linux-x64" / "blender"
    if exe.is_file():
        return str(exe)
    workdir.mkdir(parents=True, exist_ok=True)
    tar, digest = workdir / "blender.tar.xz", hashlib.sha256()
    print("Blender not found, downloading 5.3.1 (about 390 MB)...", flush=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(tar, "wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != SHA256:
        tar.unlink()
        raise RuntimeError("Blender download failed its checksum")
    with tarfile.open(tar) as archive:
        archive.extractall(workdir, filter="tar")
    tar.unlink()
    return str(exe)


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
            return download_blender()
        with tarfile.open(tar) as archive:
            archive.extractall(workdir, filter="tar")
        exe = search(workdir)
    if not os.access(exe, os.X_OK):  # datasets are read-only and can lose the exec bit
        copy = Path(workdir)
        shutil.copytree(exe.parent, copy, dirs_exist_ok=True)
        exe = copy / "blender"
        exe.chmod(0o755)
    return str(exe)


def default_steps(textures=None, rig=False, bake=True, humanoid=False, cape=False,
                  skin=False, preview=False, lowpoly=None):
    material = {"do": "material", "textures": textures}
    if skin:
        material["preset"] = "skin"
    steps = [{"do": "cleanup"}, {"do": "uv"}, material]
    if bake:
        steps.append({"do": "bake"})
    if lowpoly:  # replaces the steps above and keeps the model's own textures as the source
        steps = [{"do": "lowpoly", "faces": lowpoly}]
    if humanoid:
        steps += [{"do": "humanoid_rig"}, {"do": "walk"}]
        if cape:
            steps.append({"do": "cape"})
    elif rig:
        steps += [{"do": "rig"}, {"do": "animate"}]
    steps.append({"do": "export"})
    if preview:
        steps.append({"do": "render"})
    return steps


def generate_shape(image):
    """Uses the repo's existing Hunyuan3D-2.1 adapter."""
    weights = "hunyuan3d-dit-v2-1/model.fp16.ckpt"
    if not os.environ.get("RED_AI_HUNYUAN_DATASET") and not next(Path("/kaggle/input").rglob(weights), None):
        sys.exit(f"Hunyuan weights not found. Attach a dataset containing {weights} "
                 "or set RED_AI_HUNYUAN_DATASET.")
    from core.core import RedAICore
    from engines.image_to_3d.hunyuan_adapter import HunyuanImageTo3DEngine
    return HunyuanImageTo3DEngine(RedAICore()).generate(image, export_formats=["glb"])


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--mesh")
    source.add_argument("--demo", action="store_true", help="built-in test character, no model needed")
    source.add_argument("--catalog", action="store_true", help="list every Blender operator")
    ap.add_argument("--textures")
    ap.add_argument("--steps", help="JSON file with a custom step list")
    ap.add_argument("--rig", action="store_true")
    ap.add_argument("--no-bake", action="store_true")
    ap.add_argument("--humanoid", action="store_true", help="biped rig and walk (A/T-pose characters)")
    ap.add_argument("--cape", action="store_true", help="simulated cape, needs --humanoid")
    ap.add_argument("--skin", action="store_true")
    ap.add_argument("--lowpoly", type=int, metavar="TRIS",
                    help="bake a high-poly model onto a low-poly copy, e.g. 30000")
    ap.add_argument("--preview", action="store_true", help="render preview.png")
    ap.add_argument("--gui", action="store_true", help="full Blender window on a virtual display")
    ap.add_argument("--out", default="maker_output")
    a = ap.parse_args()
    if a.lowpoly and (a.skin or a.textures):
        ap.error("--lowpoly keeps the model's own textures; drop --skin/--textures")
    if a.cape and not a.humanoid:
        ap.error("--cape needs --humanoid")
    if a.gui and not shutil.which("xvfb-run"):
        ap.error("--gui needs: apt-get install -y xvfb xauth x11-apps imagemagick")

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    job = {"out": str(out), "catalog": a.catalog, "gui": a.gui, "steps": []}
    if not a.catalog:
        if not a.demo:
            mesh = generate_shape(a.image)["glb_path"] if a.image else a.mesh
            job["mesh"] = str(Path(mesh).resolve())
        job["steps"] = (json.loads(Path(a.steps).read_text()) if a.steps
                        else default_steps(a.textures, a.rig, not a.no_bake, a.humanoid,
                                           a.cape, a.skin, a.preview, a.lowpoly))
        if a.demo:
            job["steps"].insert(0, {"do": "demo"})
    job_file = out / "job.json"
    job_file.write_text(json.dumps(job, indent=2))
    command = [find_blender(), "--factory-startup", "--python-exit-code", "1"]
    if a.gui:
        command = ["xvfb-run", "-a", "-s", "-screen 0 1600x900x24 +extension GLX", *command,
                   "--gpu-backend", "opengl", "-noaudio"]
    else:
        command.append("-b")
    sys.exit(subprocess.call(command + ["-P", str(HERE / "blender_brain.py"), "--", str(job_file)]))


if __name__ == "__main__":
    main()
