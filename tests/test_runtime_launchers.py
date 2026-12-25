"""Static integrity checks for the final runtime launcher artifacts.

These tests validate syntax and notebook structure without importing Blender,
Unreal, or running Hunyuan GPU inference. Live execution remains a separate gate.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_live_application_launchers_are_valid_python():
    launchers = (
        ROOT / "scripts" / "blender_live_smoke_test.py",
        ROOT / "scripts" / "unreal_live_import_smoke.py",
        ROOT / "scripts" / "kaggle_text_to_3d_smoke_test.py",
    )
    for path in launchers:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))


def test_kaggle_gpu_notebook_is_valid_and_non_destructive():
    path = ROOT / "notebooks" / "RED_AI_Hunyuan3D21_Kaggle_GPU_Smoke_Test.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"]
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"{path}#cell-{index}")

    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "torch.cuda.is_available()" in source
    assert "kaggle_text_to_3d_smoke_test.py" in source
    launcher = (ROOT / "scripts" / "kaggle_text_to_3d_smoke_test.py").read_text(encoding="utf-8")
    assert "allow_procedural_fallback=False" in launcher
    assert "default_num_chunks" in launcher
    assert '"text_to_image_to_3d"' in launcher
    assert "git reset --hard" not in source
    assert "git clean -fd" not in source
    assert "pip install" not in source

def test_live_smoke_tests_are_non_destructive():
    blender = (ROOT / "scripts" / "blender_live_smoke_test.py").read_text(encoding="utf-8")
    unreal = (ROOT / "scripts" / "unreal_live_import_smoke.py").read_text(encoding="utf-8")
    assert 'if not bpy.app.background:' in blender
    assert 'read_factory_settings(use_empty=True)' in blender
    assert 'task.replace_existing = False' in unreal
    shape = (ROOT / "scripts" / "kaggle_shape_smoke_test.py").read_text(encoding="utf-8")
    assert "del pipeline" in shape
    assert "torch.cuda.empty_cache()" in shape
