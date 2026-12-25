"""Regression tests for CPU animation blending and preview playback."""
import numpy as np
from pathlib import Path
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
    assert np.allclose(pose["root"]["position"], [2.0, 0.0, 0.0])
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


def test_rigging_weights_and_exports_are_valid_json(isolated_core, tmp_path):
    import json
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    skeleton = isolated_core.rigging.auto_rig(mesh, preset_name="biped_simple")
    weights = isolated_core.rigging.compute_skinning_weights(
        mesh, skeleton, method="heat_diffusion", max_influences=4
    )
    matrix = np.column_stack([weights[bone["name"]] for bone in skeleton.bones])
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(np.count_nonzero(matrix, axis=1) <= 4)

    rig_path = tmp_path / "rig" / "skeleton_weights.json"
    report = isolated_core.rigging.export_rig_data(skeleton, weights, rig_path)
    assert rig_path.is_file()
    payload = json.loads(rig_path.read_text(encoding="utf-8"))
    assert len(payload["skeleton"]["bones"]) == len(skeleton.bones)
    assert report["format"] == "json"

    operations = isolated_core.rigging.create_rig_in_blender(skeleton, str(tmp_path / "mesh.glb"))
    json.dumps(operations)
    assert [op["action"] for op in operations["operations"]] == ["import_asset", "create_armature"]
    assert operations["operations"][1]["params"]["preset"] == "custom"
    assert operations["blender_preset"] == "custom"
    assert operations["custom_weights"] is False


def test_animation_baking_resamples_without_shortening_duration(isolated_core):
    from engines.animation.baking import BakeSettings

    source = AnimationClip(
        name="one_second",
        duration=1.0,
        fps=30,
        tracks={
            "root": np.column_stack((
                np.linspace(0.0, 1.0, 30),
                np.zeros(30),
                np.zeros(30),
                np.zeros(30),
                np.zeros(30),
                np.zeros(30),
                np.ones(30),
            )).astype(np.float32)
        },
        skeleton_hierarchy=[{"name": "root", "parent": None}],
    )
    baked = isolated_core.animation_baking.optimize_clip(
        source, BakeSettings(resample_fps=60, loop_match=False)
    )
    assert baked.fps == 60
    assert baked.tracks["root"].shape == (60, 7)
    assert baked.duration == 1.0
    assert baked.metadata["keyframe_reduction_applied"] is False


def test_animation_retargeting_preserves_duration(isolated_core):
    from engines.animation.retargeting import BoneMapping, RetargetConfig

    source_skeleton = Skeleton(name="source", bones=[
        {"name": "root", "parent": None, "pos": [0, 0, 0], "rot": [0, 0, 0, 1]}
    ])
    target_skeleton = Skeleton(
        name="target",
        bones=[{"name": "root", "parent": None, "pos": [0, 0, 0], "rot": [0, 0, 0, 1]}],
        metadata={"fps": 60},
    )
    source_track = np.zeros((30, 7), dtype=np.float32)
    source_track[:, 0] = np.linspace(0.0, 1.0, 30)
    source_track[:, 6] = 1.0
    clip = AnimationClip(
        name="source_walk",
        duration=1.0,
        fps=30,
        tracks={"root": source_track},
        skeleton_hierarchy=[{"name": "root", "parent": None}],
    )
    result = isolated_core.animation_retargeting.retarget_animation(
        clip,
        source_skeleton,
        target_skeleton,
        RetargetConfig(
            bone_mappings=[BoneMapping("root", "root")],
            root_motion=False,
            preserve_hip_height=False,
            fps_match=True,
        ),
    )
    assert result.fps == 60
    assert result.duration == 1.0
    assert result.tracks["root"].shape == (60, 7)


def test_core_animation_workflow_writes_rig_clip_and_execution_plan(isolated_core, tmp_path):
    import json
    import trimesh

    mesh_path = tmp_path / "character.glb"
    trimesh.creation.icosphere(subdivisions=1, radius=1.0).export(str(mesh_path))
    result = isolated_core.generate_animation(
        mesh_path=mesh_path,
        preset_name="biped_simple",
        motion_type="walk",
        speed=1.0,
        output_dir=tmp_path / "animation_output",
    )
    assert result["status"] == "animation_data_created"
    assert Path(result["rig_bundle"]["weights_path"]).is_file()
    assert Path(result["animation_clip"]).is_file()
    assert Path(result["preview_data"]).is_file()
    plan = json.loads(Path(result["blender_plan"]).read_text(encoding="utf-8"))
    from blender.validation.schema import validate_blender_operation
    for operation in plan["operations"]:
        validate_blender_operation(
            operation,
            allowed_roots=[isolated_core.config.path("workspace")],
        )
    actions = [item["action"] for item in plan["operations"]]
    assert "create_armature" in actions
    assert "animate_object" in actions
    assert "bake_animation" in actions
    assert result["live_blender_executed"] is False


def test_non_looping_animation_holds_final_frame(isolated_core):
    engine = isolated_core.animation
    engine.register_skeleton(_skeleton())
    clip_id = engine.register_clip(_clip())
    engine.create_layer("base", clip_id)
    engine.set_loop(False)
    engine.play()
    pose = engine.update(1.2)
    assert np.allclose(pose["positions"][0], [2.0, 0.0, 0.0])
    assert engine.playback_state["playing"] is False


def test_animation_clip_builds_bridge_operation(isolated_core):
    from engines.animation.baking import AnimationBaking

    clip = AnimationClip(
        name="walk_cycle",
        duration=1.0,
        fps=24,
        tracks={"root": np.asarray([
            [0, 0, 0, 0, 0, 0, 1],
            [0.1, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)},
        skeleton_hierarchy=[],
    )
    operation = AnimationBaking(isolated_core).to_blender_operation(clip, "RED_AI_Armature")
    from blender.validation.schema import validate_blender_operation
    validated = validate_blender_operation(operation)
    assert validated["action"] == "apply_animation_clip"
    assert validated["params"]["target"] == "RED_AI_Armature"
    assert validated["params"]["fps"] == 24
