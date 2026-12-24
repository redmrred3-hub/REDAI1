"""Kaggle & Local Setup Script for RED AI CORE.

Prepares workspace directories, verifies GPU/CUDA PyTorch preservation,
inspects the attached Hunyuan3D-2.1 dataset (without downloading weights),
fetches the pinned Hunyuan3D-2.1 source commit if missing, and runs diagnostics.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ConfigManager
from core.diagnostics import run_system_diagnostics


def run(command, cwd=None):
    print("$", " ".join(map(str, command)))
    subprocess.check_call(command, cwd=cwd)


def prepare_hunyuan_source(cfg: ConfigManager) -> Path:
    ds = cfg.dataset_paths()
    hunyuan_dir = ds["hunyuan_repo"]
    repo_url = str(cfg.get("datasets.hunyuan3d_repo_url", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"))
    commit = str(cfg.get("datasets.hunyuan3d_commit", "82920d643c0dc2f7bfd7255f45f62d386edfe60c"))
    expected_pipeline = hunyuan_dir / "hy3dshape" / "hy3dshape" / "pipelines.py"

    hunyuan_dir.parent.mkdir(parents=True, exist_ok=True)
    if not expected_pipeline.is_file():
        if hunyuan_dir.exists() and any(hunyuan_dir.iterdir()):
            raise RuntimeError(
                f"Hunyuan source folder exists but is incomplete: {hunyuan_dir}. "
                "It was preserved. Move or rename that folder yourself, then rerun setup."
            )
        hunyuan_dir.mkdir(parents=True, exist_ok=True)
        run(["git", "init"], cwd=hunyuan_dir)
        run(["git", "remote", "add", "origin", repo_url], cwd=hunyuan_dir)
        try:
            run(["git", "fetch", "--depth", "1", "origin", commit], cwd=hunyuan_dir)
            run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=hunyuan_dir)
        except subprocess.CalledProcessError:
            # Fallback if server/proxy disallows direct SHA fetch
            run(["git", "fetch", "--depth", "50", "origin", "main"], cwd=hunyuan_dir)
            run(["git", "checkout", "--detach", commit], cwd=hunyuan_dir)
        if not expected_pipeline.is_file():
            raise RuntimeError(f"Hunyuan3D-2.1 checkout incomplete; expected {expected_pipeline}")
    else:
        print(f"Using existing Hunyuan3D-2.1 source at: {hunyuan_dir}")
    return hunyuan_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare RED AI runtime on Kaggle or local machine.")
    parser.add_argument("--install-deps", action="store_true", help="Install compatible Python dependencies without touching torch.")
    parser.add_argument("--skip-hunyuan-clone", action="store_true", help="Skip cloning Tencent-Hunyuan/Hunyuan3D-2.1 source.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip the Kaggle preflight when it has already been run by the bootstrap.")
    args = parser.parse_args()

    cfg = ConfigManager()
    cfg.ensure_directories()

    # On Kaggle, confirm CUDA and the mounted shape checkpoint before any
    # package installation or source checkout.
    if cfg.environment == "kaggle" and not args.skip_preflight:
        run([sys.executable, str(ROOT / "scripts" / "kaggle_preflight.py")], cwd=ROOT)

    if args.install_deps:
        req_file = ROOT / ("requirements-kaggle.txt" if cfg.environment == "kaggle" else "requirements.txt")
        run([sys.executable, "-m", "pip", "install", "-r", str(req_file)])

    if not args.skip_hunyuan_clone:
        prepare_hunyuan_source(cfg)

    report = run_system_diagnostics(cfg)
    print("\n=== RED AI SETUP DIAGNOSTICS ===")
    print(f"Environment: {report['environment']}")
    print(f"Workspace:   {report['workspace']}")
    print(f"Dataset OK:  {report['dataset_root_exists']} ({report['dataset_root']})")
    print(f"Checkpoint:  {report['shape_checkpoint_exists']}")
    print(f"Config YAML: {report['shape_config_exists']}")
    print(f"CUDA Ready:  {report['gpu'].get('cuda_available')} | Primary GPU: {report['gpu'].get('primary_gpu')}")
    if report["compatibility_notes"]:
        print("Compatibility notes:")
        for note in report["compatibility_notes"]:
            print(f"  - {note}")

    print("\nModel weights were NOT downloaded or preloaded.")
    print("Next step: python scripts/health_check.py")
    print("Launch UI: python browser/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
