"""Tests for the shared speed / detail presets."""
import pytest

from core.presets import available_presets, resolve_preset


def test_available_presets_cover_the_configured_names(isolated_core):
    presets = available_presets(isolated_core)
    assert {"fast", "balanced", "detailed"} <= set(presets)
    for values in presets.values():
        assert {"steps", "octree_resolution", "texture_resolution"} <= set(values)
    fast = resolve_preset(isolated_core, "FAST")
    detailed = resolve_preset(isolated_core, "detailed")
    assert fast["steps"] <= detailed["steps"]
    assert fast["octree_resolution"] <= detailed["octree_resolution"]
    assert fast["texture_resolution"] <= detailed["texture_resolution"]


def test_resolve_preset_rejects_unknown_name(isolated_core):
    with pytest.raises(KeyError, match="Unknown speed preset"):
        resolve_preset(isolated_core, "cinematic")
