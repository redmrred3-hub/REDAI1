"""Tests for Stages 8, 9, 10: Blender Intelligence, Controller, Socket Bridge, and UE 5.8 Export."""
import json
from pathlib import Path
import socket
import threading

import pytest
import trimesh

from blender.validation.schema import validate_blender_operation
from core.exceptions import SecurityError, ValidationError


def test_blender_command_validation_and_safety(isolated_core, tmp_path: Path):
    # Valid operation passes
    ok = validate_blender_operation(
        {"action": "create_primitive", "params": {"primitive": "cube", "size": 2.0}},
        allowed_roots=[tmp_path],
    )
    assert ok["action"] == "create_primitive"

    # Arbitrary code/shell payload rejected
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "create_primitive", "params": {"code": "__import__('os').system('calc')"}})

    # Disallowed action rejected
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "run_arbitrary_python", "params": {}})

    # Destructive action blocked without confirmation
    with pytest.raises(SecurityError):
        validate_blender_operation({"action": "clear_scene", "params": {}}, confirm_destructive=False)

    # Destructive action allowed when confirmed
    confirmed = validate_blender_operation({"action": "clear_scene", "params": {}}, confirm_destructive=True)
    assert confirmed["destructive"] is True

    # Invalid primitive rejected
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_primitive", "params": {"primitive": "spaceship"}})

    # New allowlisted procedural prop validated
    prop_ok = validate_blender_operation(
        {"action": "build_procedural_prop", "params": {"prop_type": "barrel", "scale": 1.5}},
        allowed_roots=[tmp_path],
    )
    assert prop_ok["params"]["prop_type"] == "barrel"


def test_blender_intelligence_translations(isolated_core):
    for prompt, expected_action in [
        ("Create a cube.", "create_primitive"),
        ("Make a realistic wooden table.", "build_wooden_table"),
        ("Add a camera.", "setup_camera"),
        ("Create lighting.", "setup_lighting"),
        ("Apply a material.", "create_pbr_material"),
        ("Unwrap the UVs.", "unwrap_uvs"),
        ("Optimize this mesh.", "modify_geometry"),
        ("Prepare this asset for Unreal Engine.", "prepare_unreal_export"),
        ("Create a wooden barrel and scale by 2x", "build_procedural_prop"),
    ]:
        plan = isolated_core.blender_intelligence.translate(prompt)
        actions = [op["action"] for op in plan["operations"]]
        assert expected_action in actions, f"Expected {expected_action} in {actions} for '{prompt}'"


def test_blender_socket_controller_roundtrip(isolated_core):
    # Spin up an in-process mock Blender bridge TCP server on an ephemeral port
    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    stop_flag = threading.Event()

    def _serve():
        while not stop_flag.is_set():
            srv.settimeout(0.2)
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                raw = conn.recv(65536).decode("utf-8").strip()
                req = json.loads(raw)
                received.append(req)
                action = req["action"]
                if action == "ping":
                    resp = {"ok": True, "blender_version": "5.1.1"}
                elif action == "inspect_scene":
                    resp = {"ok": True, "objects": [{"name": "Wooden_Table", "type": "MESH"}]}
                else:
                    resp = {"ok": True, "action": action, "object_name": req.get("params", {}).get("name", "Wooden_Table")}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        ctrl = isolated_core.blender_controller
        ctrl.host = "127.0.0.1"
        ctrl.port = port
        ctrl.client.host = "127.0.0.1"
        ctrl.client.port = port

        plan = isolated_core.blender_intelligence.translate("Make a realistic wooden table")
        batch = ctrl.execute_batch(plan["operations"])
        assert batch["executed_live"] is True
        assert batch["operation_count"] == len(plan["operations"])

        scene = ctrl.inspect_scene()
        assert scene["ok"] is True
        assert scene["objects"][0]["name"] == "Wooden_Table"
        assert any(r["action"] == "build_wooden_table" for r in received)
    finally:
        stop_flag.set()
        t.join(timeout=2)
        srv.close()


def test_unreal_engine_5_8_export_preparation(isolated_core, tmp_path: Path):
    mesh = trimesh.creation.box(extents=(1.5, 2.0, 1.0))
    src = tmp_path / "armored_hull.glb"
    mesh.export(str(src))

    report = isolated_core.unreal_exporter.prepare_asset(mesh_path=src, asset_name="ArmoredHull")
    assert report["target_engine"] == "Unreal Engine 5.8"
    assert report["live_unreal_connection"] is False
    assert report["asset_name"] == "SM_ArmoredHull"
    assert Path(report["exports"]["glb"]).is_file()
    assert Path(report["exports"]["obj"]).is_file()
    assert Path(report["report_path"]).is_file()
    assert report["scale_recommendation"]["ue_import_uniform_scale"] == 100.0


def test_cross_machine_kaggle_bundle_remapping(isolated_core):
    from core.exceptions import BlenderConnectionError

    ctrl = isolated_core.blender_controller
    exports_dir = isolated_core.config.path("exports_dir")
    assets_dir = isolated_core.config.path("assets_dir")
    local_hero = exports_dir / "hero.glb"
    trimesh.creation.box().export(str(local_hero))

    kaggle_ops = [
        {"action": "import_asset", "params": {"filepath": "/kaggle/working/RED_AI_CORE/exports/hero.glb"}},
        {"action": "unwrap_uvs", "params": {"method": "smart_project"}},
        {"action": "export_asset", "params": {"filepath": "/kaggle/working/RED_AI_CORE/exports/Blender/SM_Hero.fbx", "format": "fbx"}},
    ]
    remapped = ctrl.remap_cross_machine_operations(kaggle_ops)
    assert Path(remapped[0]["params"]["filepath"]).resolve() == local_hero.resolve()
    assert Path(remapped[2]["params"]["filepath"]).resolve() == (exports_dir / "Blender" / "SM_Hero.fbx").resolve()
    assert remapped[1] == {"action": "unwrap_uvs", "params": {"method": "smart_project"}}

    alt_mesh = assets_dir / "uploads" / "pc_transfer.glb"
    alt_mesh.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box().export(str(alt_mesh))
    remapped_override = ctrl.remap_cross_machine_operations(
        [{"action": "import_asset", "params": {"filepath": "/kaggle/input/other/unseen_model.glb"}}],
        local_mesh_path=alt_mesh,
    )
    assert Path(remapped_override[0]["params"]["filepath"]).resolve() == alt_mesh.resolve()

    with pytest.raises(BlenderConnectionError) as exc_info:
        ctrl.remap_cross_machine_operations(
            [{"action": "import_asset", "params": {"filepath": "/kaggle/working/nonexistent_mesh.glb"}}]
        )
    assert exc_info.value.code == "LOCAL_MESH_MISSING"


def test_blender_animation_rigging_baking_hops_boxcutter_validation_and_planning(isolated_core, tmp_path: Path):
    export_dir = isolated_core.config.path("exports_dir")
    bake_dir = export_dir / "Baked"
    render_dir = export_dir / "Renders"

    for op in [
        {"action": "inspect_addons", "params": {}},
        {"action": "hardops_workflow", "params": {"target": "Chassis", "operation": "bevel_finish", "width": 0.02, "segments": 3}},
        {"action": "boxcutter_workflow", "params": {"target": "Chassis", "operation": "box_cut", "side": "front", "count": 3}},
        {"action": "create_armature", "params": {"target": "Chassis", "preset": "biped_simple", "bind_weights": "AUTOMATIC"}},
        {"action": "animate_object", "params": {"target": "Chassis_Rig", "preset": "wave", "frame_start": 1, "frame_end": 72, "fps": 24}},
        {"action": "bake_animation", "params": {"target": "Chassis_Rig", "frame_start": 1, "frame_end": 72}},
        {"action": "bake_textures", "params": {"target": "Chassis", "output_dir": str(bake_dir), "bake_types": ["AO", "NORMAL"], "resolution": 512}},
        {"action": "render_preview", "params": {"filepath": str(render_dir / "prev.png"), "resolution": 512, "samples": 8}},
    ]:
        res = validate_blender_operation(op, allowed_roots=[isolated_core.config.path("workspace"), export_dir])
        assert res["action"] == op["action"]

    # Compound intelligence prompt produces rig + animate + bake_animation + bake_textures + hops + bc + unreal FBX
    plan = isolated_core.blender_intelligence.translate(
        "Create a crate, cut 3 vents on front with boxcutter, hard ops bevel width 0.02, "
        "bake AO and normal textures 512px, add biped rig armature, animate turntable 96 frames, render preview, prepare for Unreal Engine"
    )
    actions = [o["action"] for o in plan["operations"]]
    for expected in (
        "build_procedural_prop",
        "boxcutter_workflow",
        "hardops_workflow",
        "unwrap_uvs",
        "bake_textures",
        "create_armature",
        "animate_object",
        "bake_animation",
        "render_preview",
        "prepare_unreal_export",
        "export_asset",
    ):
        assert expected in actions, f"Missing {expected} in {actions}"

    # Verify security gates reject invalid animation/bake params and out-of-root outputs
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "animate_object", "params": {"preset": "flying_spaghetti"}})
    with pytest.raises(SecurityError):
        validate_blender_operation(
            {"action": "bake_textures", "params": {"output_dir": "C:/Windows/Temp/evil", "bake_types": ["AO"]}},
            allowed_roots=[export_dir],
        )


def test_stage9_all_10_acceptance_scenarios(isolated_core, tmp_path: Path):
    bi = isolated_core.blender_intelligence

    # Pre-create an active mesh file so TEST 7 (Unreal export preparation) can reference an existing model when needed
    mesh_file = isolated_core.config.path("exports_dir") / "active_asset.glb"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box().export(str(mesh_file))

    # TEST 1: Create a wooden table with four legs
    t1 = bi.translate("Create a wooden table with four legs.", probe_live_bridge=False)
    assert t1["user_intent"] == "create_asset"
    assert not t1["needs_clarification"]
    assert any(
        op["action"] == "build_wooden_table" and op["params"]["legs"] == 4
        for op in t1["operations"]
    ), f"TEST 1 failed: {t1['operations']}"
    assert "Wooden_Table" in t1["target_objects"]

    # TEST 2: Make it twice as wide (contextual reference to Wooden_Table)
    t2 = bi.translate("Make it twice as wide.", probe_live_bridge=False)
    assert t2["user_intent"] == "modify_transform"
    t2_ops = [op for op in t2["operations"] if op["action"] == "transform_object"]
    assert t2_ops and t2_ops[0]["params"]["object_name"] == "Wooden_Table"
    assert t2_ops[0]["params"]["scale"][0] == pytest.approx(2.0)
    assert t2_ops[0]["params"]["relative"] is True

    # TEST 3: Change the wood to dark walnut
    t3 = bi.translate("Change the wood to dark walnut.", probe_live_bridge=False)
    t3_actions = [op["action"] for op in t3["operations"]]
    assert "create_pbr_material" in t3_actions and "assign_material" in t3_actions
    mat_op = next(op for op in t3["operations"] if op["action"] == "create_pbr_material")
    assign_op = next(op for op in t3["operations"] if op["action"] == "assign_material")
    assert "Walnut" in mat_op["params"]["name"]
    assert assign_op["params"]["object_name"] == "Wooden_Table"

    # TEST 4: Add a bevel but keep the edges relatively sharp
    t4 = bi.translate("Add a bevel but keep the edges relatively sharp.", probe_live_bridge=False)
    assert t4["constraints"].get("sharp_edges") is True
    assert not any(
        op["action"] == "modify_geometry" and op["params"].get("operation") == "subdivide"
        for op in t4["operations"]
    )
    bevel_ops = [
        op for op in t4["operations"]
        if (op["action"] == "modify_geometry" and op["params"].get("operation") == "bevel")
        or op["action"] == "hardops_workflow"
    ]
    assert bevel_ops and bevel_ops[0]["params"]["width"] <= 0.015

    # TEST 5: Create a gaming desk with drawers, a monitor stand and RGB lighting
    t5 = bi.translate(
        "Create a gaming desk with drawers, a monitor stand and RGB lighting.",
        probe_live_bridge=False,
    )
    created_names = [
        op["params"].get("name", "")
        for op in t5["operations"]
        if op["action"] in {"build_wooden_table", "create_primitive"}
    ]
    assert any("Gaming_Desk" in n for n in created_names)
    assert any("Drawers" in n for n in created_names)
    assert any("MonitorStand" in n for n in created_names)
    assert any("RGB" in n for n in created_names)
    assert any(op["action"] == "organize_scene" for op in t5["operations"])

    # TEST 6: Don't create a camera yet. Just prepare the model.
    t6 = bi.translate(
        "Don't create a camera yet. Just prepare the model.",
        asset_path=mesh_file,
        probe_live_bridge=False,
    )
    assert "camera" in t6["exclusions"]
    assert all(op["action"] != "setup_camera" for op in t6["operations"])
    assert any(op["action"] in {"modify_geometry", "unwrap_uvs"} for op in t6["operations"])

    # TEST 7: Prepare the existing model for Unreal Engine 5.
    t7 = bi.translate(
        "Prepare the existing model for Unreal Engine 5.",
        asset_path=mesh_file,
        probe_live_bridge=False,
    )
    t7_actions = [op["action"] for op in t7["operations"]]
    assert "prepare_unreal_export" in t7_actions
    assert "export_asset" in t7_actions
    exp_op = next(op for op in t7["operations"] if op["action"] == "export_asset")
    assert exp_op["params"]["format"] == "fbx"
    assert t7_actions.index("prepare_unreal_export") < t7_actions.index("export_asset")

    # TEST 8: Make the object smoother but preserve its overall details.
    t8 = bi.translate(
        "Make the object smoother but preserve its overall details.",
        probe_live_bridge=False,
    )
    assert t8["constraints"].get("preserve_details") is True
    assert all(
        not (op["action"] == "modify_geometry" and op["params"].get("operation") == "remesh")
        for op in t8["operations"]
    )
    assert any(
        op["action"] == "modify_geometry" and op["params"].get("operation") == "shade_smooth"
        for op in t8["operations"]
    )

    # TEST 9: Delete the table but keep everything else (confirmation gate + non-scene-clear)
    t9_held = bi.translate("Delete the table but keep everything else.", probe_live_bridge=False)
    assert "clear_scene" in t9_held["exclusions"]
    assert t9_held["requires_confirmation"] is True
    assert all(op["action"] != "clear_scene" for op in t9_held["operations"])
    assert t9_held["pending_destructive_operations"][0]["action"] == "delete_object"
    assert t9_held["pending_destructive_operations"][0]["params"]["object_name"] == "Wooden_Table"

    t9_confirmed = bi.translate(
        "Delete the table but keep everything else.",
        confirm_destructive=True,
        probe_live_bridge=False,
    )
    assert t9_confirmed["requires_confirmation"] is False
    assert [op["action"] for op in t9_confirmed["operations"]] == ["delete_object"]
    assert t9_confirmed["operations"][0]["params"]["object_name"] == "Wooden_Table"

    # TEST 10: Create a professional studio render of the current scene.
    t10 = bi.translate(
        "Create a professional studio render of the current scene.",
        probe_live_bridge=False,
    )
    t10_actions = [op["action"] for op in t10["operations"]]
    for req in ("setup_lighting", "setup_camera", "render_preview"):
        assert req in t10_actions
    assert t10_actions.index("setup_lighting") < t10_actions.index("render_preview")
    assert t10_actions.index("setup_camera") < t10_actions.index("render_preview")
    # Dependency metadata checks
    render_step = next(s for s in t10["steps"] if s["action"] == "render_preview")
    assert len(render_step["depends_on"]) == 2


def test_stage9_negation_units_context_and_clarification(isolated_core):
    bi = isolated_core.blender_intelligence

    # Empty scene clarifications
    ambig = bi.translate("Create something cool.", probe_live_bridge=False)
    assert ambig["needs_clarification"] is True
    assert ambig["clarification_question"]

    unreal_empty = bi.translate("Make it realistic.", probe_live_bridge=False)
    assert unreal_empty["needs_clarification"] is True

    # Negation: "Create a wooden table but don't add materials yet."
    no_mat = bi.translate("Create a wooden table 150 cm x 80 cm x 75 cm but don't add materials yet.", probe_live_bridge=False)
    assert "materials" in no_mat["exclusions"]
    assert all(op["action"] not in {"create_pbr_material", "assign_material"} for op in no_mat["operations"])
    tbl = next(op for op in no_mat["operations"] if op["action"] == "build_wooden_table")
    assert tbl["params"]["width_m"] == pytest.approx(1.5)
    assert tbl["params"]["depth_m"] == pytest.approx(0.8)
    assert tbl["params"]["height_m"] == pytest.approx(0.75)

    # Scene-aware deletion rejects missing objects gracefully instead of guessing
    live_scene = {
        "blender_version": "5.1.1",
        "render_engine": "BLENDER_EEVEE_NEXT",
        "active_object": "Cube",
        "objects": [
            {"name": "Cube", "type": "MESH", "dimensions": [2.0, 2.0, 2.0], "materials": ["M_Dark_Walnut"]},
            {"name": "Hero_Crate", "type": "MESH", "dimensions": [1.0, 1.0, 1.0], "materials": []},
        ],
        "materials": ["M_Dark_Walnut"],
        "collections": ["Collection"],
        "cameras": [],
        "lights": [],
    }
    missing_del = bi.translate("Delete the spaceship", scene_payload=live_scene, confirm_destructive=True)
    assert missing_del["needs_clarification"] is True
    assert missing_del["operations"] == []

    # Create material on Cube then copy same material to the other object (Hero_Crate)
    bi.translate("Apply brushed steel material to Cube.", scene_payload=live_scene)
    copy_mat = bi.translate("Apply the same material to the other object.", scene_payload=live_scene)
    assign_ops = [op for op in copy_mat["operations"] if op["action"] == "assign_material"]
    assert assign_ops and assign_ops[0]["params"]["object_name"] != "Cube"

    # Undo request maps cleanly to undo_step
    undo = bi.translate("Undo the previous modification.", scene_payload=live_scene)
    assert [op["action"] for op in undo["operations"]] == ["undo_step"]


def test_stage9_llm_bridge_validation_and_malformed_fallback(isolated_core):
    bi = isolated_core.blender_intelligence

    # 1. Valid structured JSON response from LLM is dependency-ordered & validated
    bi.llm_provider.provider = "openai_compatible"
    bi.llm_provider.model = "mock-gpt"
    bi.llm_provider.transport = lambda url, payload, headers, t: json.dumps({
        "user_intent": "create_asset",
        "target_objects": ["SciFi_Cube"],
        "operations": [
            {"action": "assign_material", "params": {"object_name": "SciFi_Cube", "material_name": "M_Steel"}},
            {"action": "create_pbr_material", "params": {"name": "M_Steel", "metallic": 0.9, "roughness": 0.2}},
            {"action": "create_primitive", "params": {"primitive": "cube", "name": "SciFi_Cube", "size": 1.5}},
        ],
    })
    plan_llm = bi.translate("Create a steel cube", probe_live_bridge=False)
    assert plan_llm["planner_provider"] == "llm:openai_compatible"
    # DependencyResolver should reorder: create_primitive -> create_pbr_material -> assign_material
    assert [o["action"] for o in plan_llm["operations"]] == [
        "create_primitive",
        "create_pbr_material",
        "assign_material",
    ]

    # 2. Malformed JSON from LLM falls back gracefully to deterministic Stage-9 NLU
    bi.llm_provider.transport = lambda url, payload, headers, t: "NOT VALID JSON {oops"
    plan_fallback = bi.translate("Create a wooden table with 4 legs.", probe_live_bridge=False)
    assert plan_fallback["planner_provider"] == "deterministic_nlu"
    assert any(op["action"] == "build_wooden_table" for op in plan_fallback["operations"])

    # 3. LLM trying to smuggle arbitrary Python code is rejected cleanly & falls back safely
    bi.llm_provider.transport = lambda url, payload, headers, t: json.dumps({
        "user_intent": "create_asset",
        "operations": [
            {"action": "create_primitive", "params": {"primitive": "cube", "code": "__import__('os').system('calc')"}}
        ],
    })
    plan_safe = bi.translate("Create a cube.", probe_live_bridge=False)
    assert plan_safe["planner_provider"] == "deterministic_nlu"
    assert all("code" not in op.get("params", {}) for op in plan_safe["operations"])
    bi.llm_provider.provider = "disabled"
    bi.llm_provider.transport = None


def test_stage9_execution_feedback_self_correction_loop(isolated_core, tmp_path: Path):
    """Simulate a live bridge that fails once on missing UVs during bake_textures, triggers unwrap_uvs recovery, and succeeds."""
    export_dir = isolated_core.config.path("exports_dir")
    bake_dir = export_dir / "Baked"
    bake_dir.mkdir(parents=True, exist_ok=True)
    call_log = []
    uv_fixed = {"done": False}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(8)

    def serve():
        for _ in range(10):
            try:
                srv.settimeout(2.0)
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                raw = conn.recv(65536).decode("utf-8").strip()
                if not raw:
                    continue
                req = json.loads(raw)
                act = req.get("action")
                call_log.append(act)
                if act == "ping":
                    resp = {"ok": True, "blender_version": "5.1.1"}
                elif act == "inspect_scene":
                    resp = {
                        "ok": True,
                        "blender_version": "5.1.1",
                        "render_engine": "CYCLES",
                        "active_object": "Hero_Box",
                        "objects": [{"name": "Hero_Box", "type": "MESH", "dimensions": [1.0, 1.0, 1.0], "materials": []}],
                        "materials": [],
                        "collections": ["Collection"],
                    }
                elif act == "unwrap_uvs":
                    uv_fixed["done"] = True
                    resp = {"ok": True, "object_name": "Hero_Box"}
                elif act == "bake_textures":
                    if not uv_fixed["done"]:
                        resp = {"ok": False, "error": "Mesh has missing UV layer; cannot bake AO"}
                    else:
                        resp = {"ok": True, "object_name": "Hero_Box", "baked": {"AO": str(bake_dir / "ao.png")}}
                else:
                    resp = {"ok": True, "object_name": "Hero_Box"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()

    isolated_core.blender_controller.client.port = port
    from blender.operations.planner import PlanStep, TaskPlan

    # Deliberately test recovery: TaskPlan asks for bake_textures on a mesh without prior UV unwrap
    step = PlanStep(
        step_id="s01",
        action="bake_textures",
        params={"target": "Hero_Box", "output_dir": str(bake_dir), "bake_types": ["AO"], "resolution": 512},
    )
    tp = TaskPlan(
        user_intent="bake",
        target_objects=["Hero_Box"],
        steps=[step],
        dependencies={"s01": []},
        constraints={},
        exclusions=[],
        risks=[],
        validation_requirements=["allowlist_check"],
        expected_results=["Bake AO texture"],
    )
    exec_res = isolated_core.blender_controller.execute_plan(tp, context=isolated_core.blender_intelligence.context)
    t.join(timeout=3.0)

    assert exec_res["executed_live"] is True
    assert exec_res["status"] == "executed"
    assert exec_res["verified"] is True
    assert len(exec_res["recovery_events"]) == 1
    assert exec_res["recovery_events"][0]["recovery_action"] == "unwrap_uvs"
    assert call_log == ["ping", "bake_textures", "unwrap_uvs", "bake_textures"]


def test_bridge_server_execute_bpy_action_with_mock_bpy(monkeypatch):
    """Verify bridge_server.execute_bpy_action inspect_scene, undo_step, and confirmation gates via mocked bpy."""
    import sys
    from types import SimpleNamespace
    from blender.communication import bridge_server

    obj_table = SimpleNamespace(
        name="Wooden_Table",
        type="MESH",
        location=(0.0, 0.0, 0.0),
        rotation_euler=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        dimensions=(1.8, 0.95, 0.76),
        users_collection=[SimpleNamespace(name="Collection")],
        data=SimpleNamespace(
            vertices=[1, 2, 3, 4],
            polygons=[1],
            uv_layers=[SimpleNamespace(name="UVMap")],
            materials=[SimpleNamespace(name="M_Dark_Walnut")],
        ),
        modifiers=[SimpleNamespace(name="Bevel", type="BEVEL")],
    )
    cam_obj = SimpleNamespace(
        name="RED_AI_Camera",
        type="CAMERA",
        location=(3.0, -3.0, 2.0),
        rotation_euler=(1.0, 0.0, 0.8),
        scale=(1.0, 1.0, 1.0),
        dimensions=(0.5, 0.5, 0.5),
        users_collection=[SimpleNamespace(name="Collection")],
        data=SimpleNamespace(lens=50.0, type="PERSP"),
    )
    fake_bpy = SimpleNamespace(
        app=SimpleNamespace(version=(5, 1, 1)),
        context=SimpleNamespace(
            active_object=obj_table,
            selected_objects=[obj_table],
            scene=SimpleNamespace(
                unit_settings=SimpleNamespace(scale_length=1.0),
                render=SimpleNamespace(engine="BLENDER_EEVEE_NEXT", resolution_x=1024, resolution_y=1024),
                camera=cam_obj,
            ),
        ),
        data=SimpleNamespace(
            objects=[obj_table, cam_obj],
            collections=[SimpleNamespace(name="Collection")],
            materials=[SimpleNamespace(name="M_Dark_Walnut")],
            actions=[],
        ),
        ops=SimpleNamespace(ed=SimpleNamespace(undo=lambda: {"FINISHED"}, undo_push=lambda message="": {"FINISHED"})),
    )
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)

    inspect_res = bridge_server.execute_bpy_action("inspect_scene", {})
    assert inspect_res["ok"] is True
    assert inspect_res["blender_version"] == "5.1.1"
    assert inspect_res["active_object"] == "Wooden_Table"
    assert inspect_res["cameras"][0]["lens_mm"] == pytest.approx(50.0)
    assert inspect_res["objects"][0]["modifiers"][0]["type"] == "BEVEL"

    undo_res = bridge_server.execute_bpy_action("undo_step", {"steps": 1})
    assert undo_res["ok"] is True and undo_res["undone"] == 1

    del_blocked = bridge_server.execute_bpy_action("delete_object", {"object_name": "Wooden_Table"}, confirmed=False)
    assert del_blocked["ok"] is False
    assert "confirmation" in del_blocked["error"].lower()




def test_custom_rig_definition_validation():
    """Custom CPU skeletons are accepted only with a valid bounded hierarchy."""
    valid = validate_blender_operation({
        "action": "create_armature",
        "params": {
            "preset": "custom",
            "bone_definitions": [
                {"name": "root", "parent": None, "head": [0, 0, 0], "tail": [0, 0, 1]},
                {"name": "child", "parent": "root", "head": [0, 0, 1], "tail": [0, 0, 2]},
            ],
            "bind_weights": "AUTOMATIC",
        },
    })
    assert valid["params"]["preset"] == "custom"
    assert len(valid["params"]["bone_definitions"]) == 2

    invalid_cases = [
        [{"name": "root", "head": [0, 0, 0], "tail": [0, 0, 0]}],
        [{"name": "root", "head": [0, 0, 0], "tail": [0, 0, 1]},
         {"name": "child", "parent": "missing", "head": [0, 0, 1], "tail": [0, 0, 2]}],
        [{"name": "root", "head": [0, 0, 0], "tail": [0, 0, 1]},
         {"name": "root", "head": [0, 0, 1], "tail": [0, 0, 2]}],
        [{"name": "root", "parent": "child", "head": [0, 0, 0], "tail": [0, 0, 1]},
         {"name": "child", "parent": "root", "head": [0, 0, 1], "tail": [0, 0, 2]}],
    ]
    for definitions in invalid_cases:
        with pytest.raises(ValidationError):
            validate_blender_operation({
                "action": "create_armature",
                "params": {"bone_definitions": definitions},
            })


def test_custom_skinning_weight_bundle_path_validation(tmp_path):
    import numpy as np

    weight_file = tmp_path / "weights.npz"
    np.savez_compressed(weight_file, root=np.asarray([1.0], dtype=np.float32))
    validated = validate_blender_operation({
        "action": "create_armature",
        "params": {"preset": "custom", "bone_definitions": [
            {"name": "root", "head": [0, 0, 0], "tail": [0, 0, 1]}
        ], "weights_path": str(weight_file)},
    }, allowed_roots=[tmp_path])
    assert validated["params"]["weights_path"] == str(weight_file.resolve())
    assert validated["params"]["bind_weights"] == "NONE"

    with pytest.raises(SecurityError):
        validate_blender_operation({
            "action": "create_armature",
            "params": {"weights_path": str(weight_file)},
        }, allowed_roots=[tmp_path / "outside"])


def test_wave_uses_only_an_armature_associated_with_the_target_mesh():
    from types import SimpleNamespace
    from blender.communication.bridge_server import _associated_armature

    linked = SimpleNamespace(type="ARMATURE", name="LinkedRig")
    unrelated = SimpleNamespace(type="ARMATURE", name="UnrelatedRig")
    mesh_parented = SimpleNamespace(type="MESH", parent=linked, modifiers=[])
    mesh_modified = SimpleNamespace(
        type="MESH",
        parent=None,
        modifiers=[SimpleNamespace(type="ARMATURE", object=linked)],
    )
    mesh_unrigged = SimpleNamespace(
        type="MESH",
        parent=None,
        modifiers=[SimpleNamespace(type="BEVEL", object=unrelated)],
    )

    assert _associated_armature(mesh_parented) is linked
    assert _associated_armature(mesh_modified) is linked
    assert _associated_armature(mesh_unrigged) is None


def test_rigged_wave_targets_named_biped_arm_bone(isolated_core):
    plan = isolated_core.blender_intelligence.translate(
        "Create a crate, add a biped rig armature, and animate a wave for 72 frames at 30 fps"
    )
    animation = next(
        op for op in plan["operations"]
        if op["action"] == "animate_object"
    )
    assert animation["params"]["target"].endswith("_Rig")
    assert animation["params"]["bone_name"] == "Arm.L"
    validated = validate_blender_operation(animation)
    assert validated["params"]["bone_name"] == "Arm.L"


def test_apply_animation_clip_schema_validation():
    valid = validate_blender_operation({
        "action": "apply_animation_clip",
        "params": {"target": "Armature", "tracks": {
            "root": [[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]]
        }},
    })
    assert valid["action"] == "apply_animation_clip"
    assert valid["params"]["target"] == "Armature"
    assert len(valid["params"]["tracks"]["root"]) == 2

    with pytest.raises(ValidationError) as missing_target:
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"tracks": {"root": [[0, 0, 0, 0, 0, 0, 1]]}},
        })
    assert missing_target.value.code == "ANIMATION_TARGET_REQUIRED"

    with pytest.raises(ValidationError):
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"target": "Armature", "tracks": {"root": [[0, 0, 0, 0, 0, 0, 0]]}},
        })

    with pytest.raises(ValidationError) as length_error:
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"target": "Armature", "tracks": {
                "root": [[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]],
                "spine": [[0, 0, 0, 0, 0, 0, 1]],
            }},
        })
    assert length_error.value.code == "ANIMATION_TRACK_LENGTH_MISMATCH"

    with pytest.raises(ValidationError) as interpolation_error:
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"target": "Armature", "interpolation": "MAGIC", "tracks": {
                "root": [[0, 0, 0, 0, 0, 0, 1]],
            }},
        })
    assert interpolation_error.value.code == "INVALID_ANIMATION_INTERPOLATION"

    with pytest.raises(ValidationError) as numeric_error:
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"target": "Armature", "tracks": {
                "root": [["not-a-number", 0, 0, 0, 0, 0, 1]],
            }},
        })
    assert numeric_error.value.code == "INVALID_ANIMATION_SAMPLE"

    for timing in (
        {"frame_start": "invalid"},
        {"fps": "invalid"},
        {"frame_start": 0},
        {"frame_start": 1_000_001},
        {"fps": 11},
        {"fps": 121},
    ):
        with pytest.raises(ValidationError) as timing_error:
            validate_blender_operation({
                "action": "apply_animation_clip",
                "params": {"target": "Armature", "tracks": {
                    "root": [[0, 0, 0, 0, 0, 0, 1]],
                }, **timing},
            })
        assert timing_error.value.code == "INVALID_ANIMATION_TIMING"

    # Whitespace-normalized names must not silently overwrite one another.
    with pytest.raises(ValidationError) as exc_info:
        validate_blender_operation({
            "action": "apply_animation_clip",
            "params": {"target": "Armature", "tracks": {
                "root": [[0, 0, 0, 0, 0, 0, 1]],
                " root ": [[1, 0, 0, 0, 0, 0, 1]],
            }},
        })
    assert exc_info.value.code == "DUPLICATE_ANIMATION_TRACK"


def test_animation_clip_dependencies_precede_bake_and_unreal_export(isolated_core):
    from blender.operations.planner import DependencyResolver

    steps = [
        {"action": "apply_animation_clip", "params": {"target": "Hero_Rig"}},
        {"action": "bake_animation", "params": {"target": "Hero_Rig"}},
        {"action": "prepare_unreal_export", "params": {"target": "Hero"}},
        {"action": "export_asset", "params": {"target": "Hero"}},
        {"action": "create_armature", "params": {"target": "Hero", "preset": "biped_simple"}},
    ]
    planned = DependencyResolver.resolve(steps, exclusions=set())
    by_action = {step.action: step for step in planned}
    ids = {action: step.step_id for action, step in by_action.items()}
    assert ids["create_armature"] in by_action["apply_animation_clip"].depends_on
    assert ids["apply_animation_clip"] in by_action["bake_animation"].depends_on
    assert ids["apply_animation_clip"] in by_action["prepare_unreal_export"].depends_on
    assert ids["bake_animation"] in by_action["prepare_unreal_export"].depends_on
    assert ids["apply_animation_clip"] in by_action["export_asset"].depends_on
    assert ids["bake_animation"] in by_action["export_asset"].depends_on


def test_unreal_export_preserves_animated_skinned_glb(isolated_core, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    source = tmp_path / "animated_character.glb"
    trimesh.creation.box().export(str(source))
    class FakeGLTF:
        def __init__(self):
            self.animations = [object()]
            self.skins = [object()]
            self.buffers = []
            self.images = []
        def load(self, path):
            return self

    monkeypatch.setitem(sys.modules, "pygltflib", SimpleNamespace(GLTF2=FakeGLTF))
    report = isolated_core.unreal_exporter.prepare_asset(
        mesh_path=source, asset_name="AnimatedCharacter", apply_pbr_if_untextured=True
    )
    preserved = Path(report["exports"]["glb"])
    assert preserved.read_bytes() == source.read_bytes()
    assert report["animation_summary"]["has_animation"] is True
    assert report["animation_summary"]["has_skin"] is True
    assert report["material_compatibility"]["source_scene_preserved"] is True


def test_unreal_fbx_export_requires_fresh_live_batch_result(isolated_core, tmp_path, monkeypatch):
    from types import SimpleNamespace

    source = tmp_path / "fresh_export.glb"
    trimesh.creation.box().export(str(source))
    calls = []

    class FakeClient:
        def ping(self, connect_timeout=1.0):
            return {"ok": True}

    class FakeController:
        client = FakeClient()

        def execute_batch(self, operations, **kwargs):
            calls.append((operations, kwargs))
            target = Path(operations[-1]["params"]["filepath"])
            target.write_bytes(b"fresh-fbx")
            return {"executed_live": True, "operation_count": 3, "results": [{"ok": True}] * 3}

    monkeypatch.setattr(isolated_core, "_blender_controller", FakeController())
    report = isolated_core.unreal_exporter.prepare_asset(
        mesh_path=source,
        asset_name="FreshExport",
        apply_pbr_if_untextured=False,
    )

    final_fbx = Path(report["exports"]["fbx"]["path"])
    assert report["exports"]["fbx"]["exported"] is True
    assert final_fbx.read_bytes() == b"fresh-fbx"
    assert calls[0][1]["save_bundle_if_offline"] is False
    assert calls[0][0][-1]["params"]["filepath"].endswith(".pending.fbx")
    assert not list(final_fbx.parent.glob("*.pending.fbx"))


def test_unreal_fbx_export_does_not_report_offline_batch_as_success(isolated_core, tmp_path, monkeypatch):
    from types import SimpleNamespace

    source = tmp_path / "offline_export.glb"
    trimesh.creation.box().export(str(source))

    class FakeClient:
        def ping(self, connect_timeout=1.0):
            return {"ok": True}

    class FakeController:
        client = FakeClient()

        def execute_batch(self, operations, **kwargs):
            Path(operations[-1]["params"]["filepath"]).write_bytes(b"stale-like")
            return {"executed_live": False, "operation_count": 3, "results": []}

    monkeypatch.setattr(isolated_core, "_blender_controller", FakeController())
    report = isolated_core.unreal_exporter.prepare_asset(
        mesh_path=source,
        asset_name="OfflineExport",
        apply_pbr_if_untextured=False,
    )

    assert report["exports"]["fbx"]["exported"] is False
    assert "did not execute" in report["exports"]["fbx"]["reason"]
    assert report["exports"]["fbx"]["path"] is None
    assert not (Path(report["export_root"]) / "Meshes" / ".SM_OfflineExport.pending.fbx").exists()



def test_unreal_export_fails_closed_when_gltf_metadata_cannot_be_read(isolated_core, tmp_path, monkeypatch):
    import sys

    source = tmp_path / "uninspectable_scene.glb"
    trimesh.creation.box().export(str(source))
    monkeypatch.setitem(sys.modules, "pygltflib", None)

    with pytest.raises(ValidationError) as exc_info:
        isolated_core.unreal_exporter.prepare_asset(
            mesh_path=source,
            asset_name="UninspectableScene",
            apply_pbr_if_untextured=False,
        )
    assert exc_info.value.code == "UE_GLTF_INSPECTION_FAILED"



def test_unreal_gltf_dependency_copy_decodes_uri_paths_and_rejects_traversal(tmp_path):
    from types import SimpleNamespace
    from exports.unreal_exporter import _copy_gltf_dependencies

    source_root = tmp_path / "source"
    destination_root = tmp_path / "bundle" / "SourceScene"
    source_root.mkdir()
    (source_root / "my texture.bin").write_bytes(b"texture-data")

    warnings = _copy_gltf_dependencies(
        source_root / "scene.gltf",
        destination_root,
        ([SimpleNamespace(uri="my%20texture.bin")],),
    )
    assert warnings == []
    assert (destination_root / "my texture.bin").read_bytes() == b"texture-data"

    with pytest.raises(ValidationError) as exc_info:
        _copy_gltf_dependencies(
            source_root / "scene.gltf",
            destination_root,
            ([SimpleNamespace(uri="../outside.bin")],),
        )
    assert exc_info.value.code == "UE_GLTF_DEPENDENCY"


def test_unreal_gltf_dependency_copy_reports_external_resources(tmp_path):
    from types import SimpleNamespace
    from exports.unreal_exporter import _copy_gltf_dependencies

    warnings = _copy_gltf_dependencies(
        tmp_path / "scene.gltf",
        tmp_path / "bundle",
        ([SimpleNamespace(uri="https://assets.example.test/texture.bin")],),
    )
    assert len(warnings) == 1
    assert "External glTF dependency was not bundled" in warnings[0]



def test_unreal_gltf_dependency_copy_rejects_encoded_backslash_traversal(tmp_path):
    from types import SimpleNamespace
    from exports.unreal_exporter import _copy_gltf_dependencies

    with pytest.raises(ValidationError) as exc_info:
        _copy_gltf_dependencies(
            tmp_path / "scene.gltf",
            tmp_path / "bundle",
            ([SimpleNamespace(uri="..%5Coutside.bin")],),
        )
    assert exc_info.value.code == "UE_GLTF_DEPENDENCY"



def test_blender_pbr_material_presets_and_parameter_bounds(tmp_path: Path):
    for preset in ("metal", "plastic", "rubber", "wood", "ceramic", "glass", "emissive", "custom"):
        result = validate_blender_operation(
            {"action": "create_pbr_material", "params": {"name": f"Test_{preset}", "preset": preset}},
            allowed_roots=[tmp_path],
        )
        assert result["params"]["preset"] == preset

    custom = validate_blender_operation(
        {"action": "create_pbr_material", "params": {
            "preset": "custom", "base_color": [0.1, 0.2, 0.3, 1.0],
            "emission_color": [0.0, 0.1, 0.2, 1.0], "roughness": 0.4, "metallic": 0.7,
        }},
        allowed_roots=[tmp_path],
    )
    assert custom["params"]["roughness"] == pytest.approx(0.4)
    assert custom["params"]["metallic"] == pytest.approx(0.7)

    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_pbr_material", "params": {"preset": "liquid_gold"}})
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_pbr_material", "params": {"base_color": [2, 0, 0, 1]}})
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_pbr_material", "params": {"emission_color": [0, 0, float("nan"), 1]}})
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_pbr_material", "params": {"roughness": float("inf")}})


def test_natural_language_material_presets_reach_blender_bridge(isolated_core):
    from blender.operations.nlu import ParameterResolver

    expected = {
        "dark walnut": "wood",
        "brushed steel": "metal",
        "matte plastic": "plastic",
        "ceramic": "ceramic",
        "glass": "glass",
        "rubber": "rubber",
        "cyber neon metal": "emissive",
    }
    for prompt, preset in expected.items():
        spec = ParameterResolver.resolve_material(prompt)
        assert spec is not None, prompt
        assert spec["preset"] == preset, (prompt, spec)
        operation = validate_blender_operation({"action": "create_pbr_material", "params": spec})
        assert operation["params"]["preset"] == preset
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "create_pbr_material", "params": {"preset": "glass", "transmission": 1.5}})


def test_texture_bake_validation_rejects_mixed_invalid_types(tmp_path: Path):
    from blender.validation.schema import validate_blender_operation

    valid = validate_blender_operation(
        {"action": "bake_textures", "params": {
            "output_dir": str(tmp_path / "maps"), "bake_types": ["ao", "normal", "AO"],
        }},
        allowed_roots=[tmp_path],
    )
    assert valid["params"]["bake_types"] == ["AO", "NORMAL"]

    with pytest.raises(ValidationError):
        validate_blender_operation(
            {"action": "bake_textures", "params": {
                "output_dir": str(tmp_path / "maps"), "bake_types": ["AO", "INVALID"],
            }},
            allowed_roots=[tmp_path],
        )
    with pytest.raises(ValidationError):
        validate_blender_operation(
            {"action": "bake_textures", "params": {
                "output_dir": str(tmp_path / "maps"), "bake_types": [],
            }},
            allowed_roots=[tmp_path],
        )


def test_apply_pbr_textures_validation_and_path_safety(tmp_path: Path):
    from PIL import Image

    maps_dir = tmp_path / "pbr_maps"
    maps_dir.mkdir()
    albedo = maps_dir / "albedo.png"
    normal = maps_dir / "normal.png"
    Image.new("RGB", (8, 8), (128, 64, 32)).save(albedo)
    Image.new("RGB", (8, 8), (128, 128, 255)).save(normal)

    result = validate_blender_operation(
        {"action": "apply_pbr_textures", "params": {
            "object_name": "TestMesh",
            "maps": {"albedo": str(albedo), "normal": str(normal)},
        }},
        allowed_roots=[tmp_path],
    )
    assert result["params"]["maps"]["albedo"] == str(albedo.resolve())
    assert result["params"]["maps"]["normal"] == str(normal.resolve())

    with pytest.raises(ValidationError):
        validate_blender_operation(
            {"action": "apply_pbr_textures", "params": {
                "object_name": "TestMesh", "maps": {"albedo": str(maps_dir / "missing.png")},
            }},
            allowed_roots=[tmp_path],
        )
    with pytest.raises(SecurityError):
        validate_blender_operation(
            {"action": "apply_pbr_textures", "params": {
                "object_name": "TestMesh", "maps": {"albedo": str(albedo)},
            }},
            allowed_roots=[tmp_path / "different_root"],
        )
    with pytest.raises(ValidationError):
        validate_blender_operation(
            {"action": "apply_pbr_textures", "params": {
                "object_name": "TestMesh", "maps": {"height": str(albedo)},
            }},
            allowed_roots=[tmp_path],
        )


def test_nlu_recognizes_rig_and_animation_requests_without_verb_form():
    from blender.operations.nlu import IntentUnderstandingEngine

    parsed = IntentUnderstandingEngine.parse(
        "Create a humanoid character, add a rig and animation, use a wave for 96 frames at 30 fps"
    )
    assert parsed.wants_rig is True
    assert parsed.rig_preset == "biped_simple"
    assert parsed.wants_animation is True
    assert parsed.animation_type == "wave"
    assert parsed.animation_frames == 96
    assert parsed.animation_fps == 30


def test_animation_amplitude_must_be_finite_and_bounded():
    for amplitude in (float("nan"), float("inf"), -float("inf"), 10.01, -10.01):
        with pytest.raises(ValidationError):
            validate_blender_operation({
                "action": "animate_object",
                "params": {"preset": "wave", "amplitude": amplitude},
            })


def test_animation_dependencies_precede_unreal_export():
    from blender.operations.planner import DependencyResolver

    steps = DependencyResolver.resolve([
        {"action": "create_armature", "params": {"name": "Hero_Rig"}},
        {"action": "animate_object", "params": {"target": "Hero_Rig", "preset": "wave"}},
        {"action": "bake_animation", "params": {"target": "Hero_Rig"}},
        {"action": "prepare_unreal_export", "params": {"target": "Hero"}},
        {"action": "export_asset", "params": {"target": "Hero"}},
    ], exclusions=set())
    by_action = {step.action: step for step in steps}
    ids = {step.action: step.step_id for step in steps}

    assert ids["create_armature"] in by_action["animate_object"].depends_on
    assert ids["animate_object"] in by_action["bake_animation"].depends_on
    assert ids["create_armature"] in by_action["bake_animation"].depends_on
    assert ids["bake_animation"] in by_action["prepare_unreal_export"].depends_on
    assert ids["bake_animation"] in by_action["export_asset"].depends_on
    assert ids["prepare_unreal_export"] in by_action["export_asset"].depends_on
