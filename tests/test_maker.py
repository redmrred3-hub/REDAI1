import pytest

from maker.run import default_steps, find_blender, generate_shape


def names(**kw):
    return [s["do"] for s in default_steps(**kw)]


def test_static_asset():
    assert names() == ["cleanup", "uv", "material", "bake", "export"]


def test_rigged_without_bake():
    assert names(rig=True, bake=False) == ["cleanup", "uv", "material", "rig", "animate", "export"]


def test_character():
    steps = names(humanoid=True, cape=True, preview=True)
    assert steps[-5:] == ["humanoid_rig", "walk", "cape", "export", "render"]


def test_lowpoly_keeps_model_textures():
    assert names(lowpoly=30000) == ["lowpoly", "export"]


def test_blender_path_wins(tmp_path, monkeypatch):
    exe = tmp_path / "blender"
    exe.touch()
    monkeypatch.setenv("BLENDER_PATH", str(exe))
    assert find_blender() == str(exe)


def test_missing_weights_is_explained(monkeypatch):
    monkeypatch.delenv("RED_AI_HUNYUAN_DATASET", raising=False)
    with pytest.raises(SystemExit, match="weights not found"):
        generate_shape("photo.png")
