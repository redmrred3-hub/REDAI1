"""End-to-End Integration Test across all 12 RED AI stages."""
from pathlib import Path
import pygltflib
import trimesh


def test_full_red_ai_pipeline_end_to_end(isolated_core):
    # Exercise every stage with compact maps to keep CPU CI bounded.
    isolated_core.config.set("texture.default_texture_resolution", 128)
    # 1. User enters natural language request -> Stage 2 Understanding + Stage 3 Text-to-3D fallback
    cmd_res = isolated_core.execute_command(
        prompt="Generate a realistic abandoned building 4m x 4m x 3m",
        allow_procedural_fallback=True,
    )
    assert cmd_res["plan"]["task_type"] == "text_to_3d"
    raw_glb = cmd_res["generation"]["glb_path"]
    assert Path(raw_glb).is_file()

    # 2. User asks to improve geometry ("Make this object more detailed") -> Stage 5 Geometry
    geo_cmd = isolated_core.execute_command(prompt="Make this object more detailed.")
    assert geo_cmd["plan"]["task_type"] == "geometry_process"
    proc_mesh = geo_cmd["geometry"]["mesh_path"]
    assert geo_cmd["geometry"]["after_stats"]["has_uvs"] is True

    # 3. User applies weathered concrete PBR material -> Stage 6 Materials
    mat_cmd = isolated_core.execute_command(prompt="Add weathered concrete materials to this model.")
    assert mat_cmd["plan"]["task_type"] == "material_texture"
    textured_glb = mat_cmd["texture"]["glb_path"]
    gltf = pygltflib.GLTF2().load(textured_glb)
    assert len(gltf.materials) == 1

    # 4. User translates Blender 5.1 preparation instructions -> Stage 8/9 Blender
    bl_cmd = isolated_core.execute_command(prompt="Open Blender and unwrap the UVs and prepare this asset for Unreal Engine")
    assert bl_cmd["plan"]["task_type"] == "blender_operation"
    actions = [op["action"] for op in bl_cmd["blender_plan"]["operations"]]
    assert "import_asset" in actions
    assert "prepare_unreal_export" in actions

    # 5. Export for Unreal Engine 5.8 -> Stage 10 Unreal Exporter
    ue_cmd = isolated_core.execute_command(prompt="Prepare this model for Unreal Engine 5.8", mesh_path=textured_glb)
    assert ue_cmd["plan"]["task_type"] == "unreal_export"
    assert Path(ue_cmd["unreal_export"]["exports"]["glb"]).is_file()

    # 6. Verify Model Library (Stage 11) and Backup/Recovery (Stage 12)
    assets = isolated_core.library.list_assets()
    assert len(assets) >= 1
    backup = isolated_core.storage.create_backup_archive(include_outputs=True)
    assert backup["verified"] is True
    recovery = isolated_core.storage.latest_session_recovery()
    assert recovery["checkpoint_count"] >= 1
