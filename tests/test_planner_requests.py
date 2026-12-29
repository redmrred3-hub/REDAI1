"""Requests that used to lose the new object or the chosen export format."""
import pytest


def _plan(core, prompt):
    return core.blender_intelligence.translate(prompt)["operations"]


def test_it_refers_to_the_object_being_created(isolated_core):
    ops = _plan(isolated_core, "Make a sphere with a gold material, bevel it, export as OBJ")
    actions = [o["action"] for o in ops]
    assert "create_primitive" in actions and "export_asset" in actions
    # Character animation actions are no longer part of the general 3D allowlist.
    assert "animate_object" not in actions


@pytest.mark.parametrize("word,expected", [("OBJ", "obj"), ("STL", "stl"), ("FBX", "fbx"), ("GLB", "glb")])
def test_named_export_format_is_used(isolated_core, word, expected):
    ops = _plan(isolated_core, f"Create a cube and export as {word}")
    assert [o["params"]["format"] for o in ops if o["action"] == "export_asset"] == [expected]
