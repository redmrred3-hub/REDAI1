"""Tests for the shared generation profiles."""
import pytest

from core.presets import available_presets, available_profiles, blender_material_preset, profile_label, resolve_preset, resolve_profile


def test_profiles_cover_fast_balanced_high_quality(isolated_core):
    profiles = available_profiles(isolated_core)
    assert list(profiles) == ["fast", "balanced", "high_quality"]
    assert available_presets(isolated_core) == profiles
    for values in profiles.values():
        assert {"steps", "guidance", "octree_resolution", "texture_resolution", "paint_max_num_view", "paint_resolution"} <= set(values)
    fast = resolve_profile(isolated_core, "FAST")
    high = resolve_profile(isolated_core, "high-quality")
    assert fast["steps"] <= high["steps"]
    assert fast["octree_resolution"] <= high["octree_resolution"]
    assert fast["texture_resolution"] <= high["texture_resolution"]
    # Back-compat alias used earlier.
    assert resolve_preset(isolated_core, "detailed") == high
    assert profile_label("high_quality") == "High Quality"


def test_resolve_profile_rejects_unknown_name(isolated_core):
    with pytest.raises(KeyError, match="Unknown generation profile"):
        resolve_profile(isolated_core, "cinematic")


def test_blender_material_preset_mapping():
    assert blender_material_preset("military_armor") == "metal"
    assert blender_material_preset("oak_wood") == "wood"
    assert blender_material_preset("matte_plastic") == "plastic"
    assert blender_material_preset("wood") == "wood"
    assert blender_material_preset("unknown_preset") == "metal"
