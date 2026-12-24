from maker.run import default_steps


def names(**kw):
    return [s["do"] for s in default_steps(**kw)]


def test_static_asset():
    assert names() == ["cleanup", "uv", "material", "bake", "export"]


def test_rigged_without_bake():
    assert names(rig=True, bake=False) == ["cleanup", "uv", "material", "rig", "animate", "export"]
