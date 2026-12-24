"""Regression tests for CPU animation blending and preview playback."""
import numpy as np
import pytest

from core.exceptions import ValidationError
from engines.animation.engine import AnimationClip, AnimationEngine, Skeleton
from engines.animation.preview import AnimationPreview
from engines.animation.procedural import MotionParameters, ProceduralAnimation


def _skeleton():
    return Skeleton(
        name="test_rig",
        bones=[
            {"name": "root", "parent": None, "bind_pos": [0.0, 0.0, 0.0], "bind_rot": [0.0, 0.0, 0.0, 1.0]},
            {"name": "spine", "parent": "root", "bind_pos": [0.0, 0.0, 1.0], "bind_rot": [0.0, 0.0, 0.0, 1.0]},
        ],
    )


def _clip():
    return AnimationClip(
        name="translate_root",
        duration=1.0,
        fps=2,
        tracks={
            "root": np.asarray(
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        },
        skeleton_hierarchy=[{"name": "root", "parent": None}],
    )


def test_animation_engine_blends_clip_and_preserves_bind_pose(isolated_core):
    engine = isolated_core.animation
    engine.register_skeleton(_skeleton())
    clip_id = engine.register_clip(_clip())
    engine.create_layer("base", clip_id)

    pose = engine.evaluate(0.25)
    assert pose["bone_names"] == ["root", "spine"]
    assert np.allclose(pose["positions"][0], [1.0, 0.0, 0.0])
    assert np.allclose(pose["positions"][1], [0.0, 0.0, 1.0])
    assert np.allclose(pose["rotations"][0], [0.0, 0.0, 0.0, 1.0])


def test_animation_update_without_active_clip_is_safe(isolated_core):
    engine = isolated_core.animation
    engine.register_skeleton(_skeleton())
    engine.play()
    pose = engine.update(0.1)
    assert pose["bone_names"] == ["root", "spine"]
    assert np.allclose(pose["positions"][1], [0.0, 0.0, 1.0])


def test_animation_preview_loads_clip_into_evaluation_layer(isolated_core):
    preview = isolated_core.animation_preview
    preview.load_skeleton(_skeleton())
    preview.load_clip(_clip())
    pose = preview.get_frame_pose(1)
    assert np.allclose(pose["root"]["position"], [1.0, 0.0, 0.0])
    assert preview.get_timeline_data()["total_frames"] == 2


def test_animation_clip_rejects_invalid_track(isolated_core):
    engine = isolated_core.animation
    invalid = AnimationClip(
        name="bad",
        duration=1.0,
        fps=30,
        tracks={"root": np.zeros((4, 6), dtype=np.float32)},
        skeleton_hierarchy=[],
    )
    with pytest.raises(ValidationError):
        engine.register_clip(invalid)


def test_procedural_locomotion_has_nonzero_frame_count(isolated_core):
    generator = isolated_core.procedural_animation
    clip = generator.generate_locomotion(
        _skeleton(),
        motion_type="walk",
        params=MotionParameters(speed=60.0),
    )
    assert clip.num_frames() >= 2
    assert clip.tracks["root"].shape == (clip.num_frames(), 7)
