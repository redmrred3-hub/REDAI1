"""Install the official Blender Linux build inside a Kaggle workspace."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

DEFAULT_VERSION = "5.1.1"
DEFAULT_ROOT = Path("/kaggle/working/RED_AI_CORE/tools")


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with tarfile.open(archive, "r:xz") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe path in Blender archive: {member.name}")
        tar.extractall(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--install-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    if not sys.platform.startswith("linux"):
        raise RuntimeError("This installer is specifically for the Linux Kaggle runtime.")
    version = args.version
    major_minor = ".".join(version.split(".")[:2])
    archive_name = f"blender-{version}-linux-x64.tar.xz"
    url = f"https://download.blender.org/release/Blender{major_minor}/{archive_name}"
    args.install_dir.mkdir(parents=True, exist_ok=True)
    target_dir = args.install_dir / f"blender-{version}-linux-x64"
    executable = target_dir / "blender"

    if executable.is_file():
        out = subprocess.check_output([str(executable), "--version"], text=True, stderr=subprocess.STDOUT, timeout=20)
        if f"Blender {version}" in out:
            print(f"BLENDER_READY={executable}")
            print(out.splitlines()[0])
            return 0

    archive = args.install_dir / archive_name
    if not archive.is_file():
        print(f"Downloading official Blender {version} Linux archive...")
        request = urllib.request.Request(url, headers={"User-Agent": "RED-AI-Kaggle-Installer/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
    if archive.stat().st_size < 100_000_000:
        raise RuntimeError(f"Blender archive is unexpectedly small ({archive.stat().st_size} bytes).")
    staging = args.install_dir / f".blender-{version}-extracting"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    safe_extract(archive, staging)
    extracted = staging / f"blender-{version}-linux-x64"
    if not (extracted / "blender").is_file():
        raise RuntimeError("The downloaded archive did not contain the expected Blender executable.")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    extracted.rename(target_dir)
    shutil.rmtree(staging, ignore_errors=True)
    if not args.keep_archive:
        archive.unlink(missing_ok=True)

    out = subprocess.check_output([str(executable), "--version"], text=True, stderr=subprocess.STDOUT, timeout=30)
    if f"Blender {version}" not in out:
        raise RuntimeError(f"Installed Blender version mismatch: {out.splitlines()[0] if out else 'unknown'}")
    print(f"BLENDER_READY={executable}")
    print(out.splitlines()[0])
    print("Blender is installed headlessly in the Kaggle workspace; no desktop UI is required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
