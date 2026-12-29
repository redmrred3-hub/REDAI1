"""Safe Kaggle checkout and optional dependency setup for RED AI.

The repository checkout is kept separate from generated outputs. Existing user
files are never reset, cleaned, or deleted by this script.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
DEFAULT_DIR = Path("/kaggle/working/REDAI1")
DEFAULT_BRANCH = "new-things"


def run(args: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(args))
    subprocess.run(args, cwd=str(cwd) if cwd else None, check=True)


def _assert_kaggle_requirements_preserve_torch(requirements_file: Path) -> None:
    """Fail before pip if the Kaggle requirements ever add a torch package."""
    forbidden = {"torch", "torchvision", "torchaudio"}
    for raw_line in requirements_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-e ", "--editable ")):
            line = line.split(None, 1)[1].strip()
        elif line.startswith("-"):
            continue

        # Detect direct URL/VCS requirements through their explicit egg name;
        # ordinary PEP 508 direct references are parsed from the left-hand name.
        if line.startswith(("git+", "http:", "https:")):
            egg = re.search(r"[#&]egg=([A-Za-z0-9_.-]+)", line)
            if not egg:
                continue
            package = egg.group(1)
        else:
            package = re.split(r"\s*@\s*", line, maxsplit=1)[0]
            package = re.split(r"[<>=!~;\[]", package, maxsplit=1)[0]

        normalized = package.strip().lower().replace("_", "-")
        if normalized in forbidden:
            raise RuntimeError(
                f"{requirements_file.name} must not install {normalized}; "
                "Kaggle's CUDA-enabled PyTorch runtime must be preserved."
            )


def checkout(repo_dir: Path, branch: str = DEFAULT_BRANCH) -> Path:
    if not (repo_dir / ".git").exists():
        if repo_dir.exists() and any(repo_dir.iterdir()):
            raise RuntimeError(
                f"{repo_dir} exists and is not a Git checkout. Choose a new --repo-dir; "
                "the script will not overwrite or delete existing files."
            )
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--branch", branch, REPO_URL, str(repo_dir)])
    else:
        # Switching branches is intentionally non-destructive: Git refuses if
        # the current checkout has conflicting uncommitted changes.
        run(["git", "fetch", "origin", branch], cwd=repo_dir)
        run(["git", "switch", branch], cwd=repo_dir)
        run(["git", "pull", "--ff-only", "origin", branch], cwd=repo_dir)

    current = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=repo_dir, text=True
    ).strip()
    if current != branch:
        raise RuntimeError(f"Expected branch '{branch}', found '{current}'.")
    return repo_dir.resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help="Git branch to check out (default: new-things).")
    parser.add_argument("--install-deps", action="store_true")
    parser.add_argument("--skip-blender-install", action="store_true", help="Skip installing Blender inside the Kaggle runtime.")
    args = parser.parse_args()

    root = checkout(args.repo_dir, branch=args.branch)
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    print(f"\nRED AI checkout: {root}")
    print("Generated assets should be written outside the Git checkout, the configured /kaggle/working/RED_AI_CORE workspace.")
    # Validate the attached GPU/checkpoint before installing anything.
    # A failed preflight stops here, preserving the Kaggle runtime.
    run([sys.executable, str(root / "scripts" / "kaggle_preflight.py")], cwd=root)

    if args.install_deps:
        req = root / "requirements-kaggle.txt"
        if not req.is_file():
            raise FileNotFoundError(req)
        # Enforce the CUDA runtime contract before pip can alter the Kaggle image.
        _assert_kaggle_requirements_preserve_torch(req)
        run([sys.executable, "-m", "pip", "install", "-r", str(req)])

    # Fetch the pinned Hunyuan source code only; model weights stay in /kaggle/input.
    run([sys.executable, str(root / "scripts" / "kaggle_setup.py"), "--skip-preflight"], cwd=root)

    # Install Blender in this same Kaggle Linux runtime. It runs headlessly;
    # no Windows machine, desktop session, VPN, or external bridge is involved.
    if Path("/kaggle").exists() and not args.skip_blender_install:
        blender_installer = root / "scripts" / "install_blender_kaggle.py"
        run([sys.executable, str(blender_installer)], cwd=root)
        os.environ["BLENDER_EXECUTABLE"] = str(
            Path("/kaggle/working/RED_AI_CORE/tools/blender-5.1.1-linux-x64/blender")
        )

    print("\nSETUP COMPLETE: RED AI code, Hunyuan source, and Kaggle Blender runtime are ready.")
    print("Next: launch Studio with: python browser/app.py --share")
    print("Blender is started headlessly inside Kaggle automatically when a Blender operation is requested.")
    print("Launching Studio does not generate a model; generation starts only when you press a Studio generation button.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
