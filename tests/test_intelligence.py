"""Tests for Stage 2: AI Understanding Engine."""
from pathlib import Path


def test_understanding_prompt_examples(isolated_core):
    p1 = isolated_core.understanding.analyze("Create a futuristic military vehicle.")
    assert p1["task_type"] == "text_to_3d"
    assert p1["parameters"]["archetype"] == "vehicle"
    assert "futuristic" in p1["parameters"]["styles"]

    p2 = isolated_core.understanding.analyze("Generate a realistic abandoned building.")
    assert p2["task_type"] == "text_to_3d"
    assert p2["parameters"]["archetype"] == "building"
    assert p2["parameters"]["material_preset"] == "weathered_concrete"

    # Simulate an active mesh in context
    mesh_file = isolated_core.config.path("output_dir") / "sample.glb"
    mesh_file.write_bytes(b"glTF")
    isolated_core.understanding.context.active_mesh_path = str(mesh_file)

    p3 = isolated_core.understanding.analyze("Make this object more detailed.")
    assert p3["task_type"] == "geometry_process"
    assert p3["resolved_inputs"]["mesh_path"] == str(mesh_file)

    p4 = isolated_core.understanding.analyze("Add materials to this model.")
    assert p4["task_type"] == "material_texture"
    assert p4["resolved_inputs"]["mesh_path"] == str(mesh_file)

    p5 = isolated_core.understanding.analyze("Open Blender and modify this object.")
    assert p5["task_type"] == "blender_operation"


def test_dimension_extraction(isolated_core):
    plan = isolated_core.understanding.analyze("Create a wooden table 2m x 100cm x 75cm")
    dims = plan["parameters"]["dimensions"]
    assert dims == {"width_m": 2.0, "depth_m": 1.0, "height_m": 0.75}
    assert plan["subject"] == "wooden table"
    assert "studio 3D product render" in plan["enhanced_prompt"]


def test_conversational_assistant_advisory_inspect_and_compound_chain(isolated_core):
    # Keep CI fast while exercising the complete CPU pipeline.
    isolated_core.config.set("texture.default_texture_resolution", 128)
    advice = isolated_core.execute_command("How should I optimize polycount for Unreal Engine?")
    assert advice["plan"]["task_type"] == "assistant_advice"
    assert "generation" not in advice
    assert "Unreal Engine 5.8" in advice["assistant_reply"]
    assert len(advice["suggestions"]) >= 2

    # Compound multi-stage command: generate vehicle + apply PBR material + prepare UE 5.8 export
    compound = isolated_core.execute_command(
        "Create a futuristic military vehicle with red armor material and prepare for Unreal Engine",
        allow_procedural_fallback=True,
    )
    assert compound["plan"]["task_type"] == "text_to_3d"
    assert Path(compound["generation"]["glb_path"]).is_file()
    assert Path(compound["texture"]["glb_path"]).is_file()
    assert Path(compound["unreal_export"]["exports"]["glb"]).is_file()
    assert len(isolated_core.understanding.context.gradio_chat_messages()) >= 4

    # Active mesh inspection via natural language
    insp = isolated_core.execute_command("Inspect active mesh topology and UVs")
    assert insp["plan"]["task_type"] == "inspect_asset"
    assert insp["inspection"]["geometry"]["has_uvs"] is True

    # Animation + Baking parameter extraction
    anim_plan = isolated_core.understanding.analyze(
        "Create a mech robot with biped rig armature, animate wave 72 frames at 30 fps, bake AO and normal maps 1024px"
    )
    assert anim_plan["parameters"]["wants_rig"] is True
    assert anim_plan["parameters"]["rig_preset"] == "biped_simple"
    assert anim_plan["parameters"]["wants_animation"] is True
    assert anim_plan["parameters"]["animation_type"] == "wave"
    assert anim_plan["parameters"]["animation_frames"] == 72
    assert anim_plan["parameters"]["animation_fps"] == 30
    assert anim_plan["parameters"]["wants_bake"] is True
    assert "AO" in anim_plan["parameters"]["bake_types"]
    assert "NORMAL" in anim_plan["parameters"]["bake_types"]
