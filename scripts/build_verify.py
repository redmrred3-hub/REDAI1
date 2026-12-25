"""Repository build verification without running model inference or creating assets.

This check compiles tracked project Python sources and validates required entrypoints.
It is safe to run during the build phase: it never loads model weights, launches Studio,
starts Blender/Unreal, or invokes a 3D generation callback.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "third_party",
    "site-packages", "node_modules", "build", "dist",
}
REQUIRED_FILES = (
    "browser/app.py",
    "browser/server.py",
    "core/core.py",
    "config/__init__.py",
    "engines/image_to_3d/engine.py",
    "engines/text_to_3d/pipeline.py",
    "engines/geometry/engine.py",
    "engines/texture/engine.py",
    "blender/communication/bridge_server.py",
    "exports/unreal_exporter.py",
    "scripts/kaggle_setup.py",
)
REQUIRED_SYMBOLS = {
    "browser/app.py": {"build_gradio_interface", "main"},
    "browser/server.py": {"create_app"},
    "core/core.py": {"get_core"},
    "scripts/kaggle_setup.py": {"main", "prepare_hunyuan_source"},
}


def source_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        files.append(path)
    return sorted(files)


def verify_sources() -> list[str]:
    errors: list[str] = []
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required project file: {relative}")

    for path in source_files():
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            compile(tree, str(path), "exec")
        except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
            errors.append(f"Python source check failed for {path.relative_to(ROOT)}: {exc}")
            continue

        relative = path.relative_to(ROOT).as_posix()
        expected = REQUIRED_SYMBOLS.get(relative)
        if expected:
            found = {
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            missing = sorted(expected - found)
            if missing:
                errors.append(f"{relative} is missing required symbols: {', '.join(missing)}")

    for req_name in ("requirements.txt", "requirements-kaggle.txt"):
        req_path = ROOT / req_name
        if not req_path.is_file():
            errors.append(f"Missing dependency manifest: {req_name}")
            continue
        lines = [
            line.strip().lower()
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not any(line.startswith("pymeshlab") for line in lines):
            errors.append(f"{req_name} does not declare PyMeshLab.")

    return errors


def build_studio_without_launch() -> None:
    """Construct the UI only; no event callback or model generation is invoked."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from browser.app import build_gradio_interface

    interface = build_gradio_interface()
    if interface is None:
        raise RuntimeError("build_gradio_interface() returned None.")
    print(f"Studio construction: PASS ({type(interface).__name__}); server not launched.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-studio",
        action="store_true",
        help="Import and construct the Gradio UI without launching it or invoking generation.",
    )
    args = parser.parse_args()

    errors = verify_sources()
    if errors:
        print("RED AI repository build verification: FAIL")
        for error in errors:
            print(f" - {error}")
        return 1

    print(f"Python source compilation: PASS ({len(source_files())} files)")
    print(f"Required subsystem entrypoints: PASS ({len(REQUIRED_FILES)} files)")
    print("Dependency manifests: PASS")
    print("Model inference/generation: NOT RUN")
    print("Blender/Unreal runtime: NOT STARTED")

    if args.build_studio:
        try:
            build_studio_without_launch()
        except Exception as exc:
            print(f"Studio construction: FAIL ({type(exc).__name__}: {exc})")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
