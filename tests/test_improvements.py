"""Tests for the new-things branch improvements: profiles, performance reporting, Blender workflow, exports."""
from pathlib import Path
import json
import sys
import types
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import trimesh

from blender.validation.schema import validate_blender_operation
from browser.server import create_app
from core.exceptions import GenerationError, ValidationError


def test_cleanup_mesh_operation_validation():
    op = validate_blender_operation({"action": "cleanup_mesh", "params": {"merge_distance": 0.001, "fix_normals": True}})
    assert op["params"]["merge_distance"] == 0.001
    assert op["params"]["fix_normals"] is True
    assert op["params"]["remove_loose"] is True
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "cleanup_mesh", "params": {"fix_normals": "yes"}})
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "cleanup_mesh", "params": {"merge_distance": 1.0}})


def test_export_asset_object_name_validation():
    op = validate_blender_operation({
        "action": "export_asset",
        "params": {"filepath": "/tmp/redai_out/out.fbx", "format": "fbx", "object_name": "Mesh_0"},
    })
    assert op["params"]["object_name"] == "Mesh_0"
    with pytest.raises(ValidationError):
        validate_blender_operation({
            "action": "export_asset",
            "params": {"filepath": "/tmp/redai_out/out.fbx", "format": "fbx", "selected_only": "yes"},
        })


GLB_BYTES = trimesh.creation.box().export(file_type="glb")
FBX_BYTES = b"Kaydara FBX Binary  \x00\x1a\x00" + b"0" * 64


class FakeBlenderClient:
    def __init__(self):
        self.actions = []

    def ping(self, connect_timeout=None):
        return {"ok": True, "version": "5.1.1"}

    def send(self, payload, connect_timeout=None):
        action = payload["action"]
        params = payload.get("params", {})
        self.actions.append(action)
        if action == "import_asset":
            return {"ok": True, "active_mesh": "Mesh_0", "imported_objects": ["Mesh_0"]}
        if action == "create_pbr_material":
            return {"ok": True, "material_name": params["name"]}
        if action == "apply_image_texture":
            return {"ok": True, "object_name": "Mesh_0", "material_name": params.get("material_name") or "M_Image"}
        if action == "bake_textures":
            out_dir = Path(params["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "ao.png").write_bytes(b"baked")
            return {"ok": True, "baked": {"AO": str(out_dir / "ao.png")}}
        if action == "export_asset":
            fmt = str(params.get("format", "glb")).lower()
            data = FBX_BYTES if fmt == "fbx" else GLB_BYTES
            Path(params["filepath"]).write_bytes(data)
            return {"ok": True, "filepath": params["filepath"], "size_bytes": len(data)}
        if action == "render_preview":
            Path(params["filepath"]).write_bytes(b"png-preview")
            return {"ok": True, "filepath": params["filepath"], "engine": "CYCLES", "size_bytes": 11}
        return {"ok": True}


def test_blender_process_mesh_workflow(isolated_core, tmp_path):
    exports_dir = isolated_core.config.path("exports_dir")
    exports_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = exports_dir / "unit_asset.glb"
    trimesh.creation.box().export(str(mesh_path))

    controller = isolated_core.blender_controller
    fake_client = FakeBlenderClient()
    controller.client = fake_client
    out_dir = exports_dir / "Blender"
    result = controller.process_mesh_in_blender(
        mesh_path,
        output_dir=out_dir,
        material_preset="military_armor",
        export_formats=["glb", "fbx"],
        render_preview=True,
    )

    assert result["executed_live"] is True
    assert result["ok"] is True
    assert result["object_name"] == "Mesh_0"
    assert result["material_preset"] == "metal"
    assert {item["format"] for item in result["exports"]} == {"glb", "fbx"}
    assert all(item["validation"]["valid"] for item in result["exports"])
    assert result["preview_path"] and Path(result["preview_path"]).is_file()
    assert fake_client.actions[:4] == ["import_asset", "cleanup_mesh", "unwrap_uvs", "create_pbr_material"]
    assert "render_preview" in fake_client.actions
    assert result["duration_sec"] >= 0
    assert all(step["status"] in {"completed", "skipped", "failed"} for step in result["steps"])


def test_fbx_export_without_blender_reports_clear_error(isolated_core):
    out = isolated_core.config.path("exports_dir") / "box_export.fbx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(
        isolated_core.blender_controller,
        "detect_blender",
        return_value={"detected": False, "executable": "", "version": None, "target_version": "5.1"},
    ):
        with pytest.raises(ValidationError) as error:
            isolated_core.geometry.export_mesh(trimesh.creation.box(), out, fmt="fbx")
    assert error.value.code == "FBX_EXPORT_REQUIRES_BLENDER"


def test_fbx_export_uses_blender_bridge(isolated_core, tmp_path):
    controller = isolated_core.blender_controller
    calls = []

    def fake_execute(op, confirm_destructive=False, auto_recover=True):
        calls.append(op["action"])
        if op["action"] == "import_asset":
            return {"ok": True, "active_mesh": "Mesh_0"}
        if op["action"] == "export_asset":
            Path(op["params"]["filepath"]).write_bytes(FBX_BYTES)
            return {"ok": True, "filepath": op["params"]["filepath"], "size_bytes": len(FBX_BYTES)}
        return {"ok": True}

    out = tmp_path / "box.fbx"
    with patch.object(controller, "ensure_bridge", return_value={"connected": True}), patch.object(
        controller, "execute_operation", side_effect=fake_execute
    ):
        result = isolated_core.geometry.export_mesh(trimesh.creation.box(), out, fmt="fbx")
    assert result["format"] == "fbx"
    assert result["exporter"] == "blender_bridge"
    assert calls == ["import_asset", "export_asset"]


def test_image_generation_records_profile_performance(isolated_core, tmp_path, monkeypatch):
    img_path = tmp_path / "perf_input.png"
    Image.new("RGBA", (128, 128), (200, 120, 80, 255)).save(img_path)
    sample_mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    fake_torch = types.SimpleNamespace(Generator=lambda device=None: types.SimpleNamespace(manual_seed=lambda s: s))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seen_steps = {}

    def fake_pipeline(**kwargs):
        seen_steps["steps"] = kwargs.get("num_inference_steps")
        return [sample_mesh]

    with (
        patch.object(isolated_core.models, "acquire", return_value=fake_pipeline),
        patch.object(isolated_core.models, "clear_cuda_cache"),
    ):
        res = isolated_core.image_to_3d.generate(image_path=img_path, profile="fast", remove_background=False)

    assert res["profile"] == "fast"
    assert seen_steps["steps"] == 12
    performance = res["performance"]
    assert performance["duration_sec"] is not None
    assert {"prepare_seconds", "load_seconds", "inference_seconds", "export_seconds", "total_seconds"} <= set(performance["timings"])
    assert "gpu_memory" in performance
    assert performance["output"]["profile"] == "fast"


def test_api_profiles_and_blender_health(isolated_core):
    client = TestClient(create_app(core_instance=isolated_core))
    r = client.get("/api/generation/profiles")
    assert r.status_code == 200
    labels = [item["label"] for item in r.json()["profiles"]]
    assert labels == ["Fast", "Balanced", "High Quality"]

    fake_health = {
        "ok": True, "connected": True, "blender_detected": True,
        "executable": "/opt/blender/blender", "version": "Blender 5.1.1",
        "host": "127.0.0.1", "port": 9876, "error": None,
    }
    with patch.object(isolated_core.blender_controller, "health_check", return_value=fake_health):
        h = client.get("/api/blender/health")
    assert h.status_code == 200
    assert h.json()["connected"] is True

    # Character-motion endpoints are gone.
    assert client.post("/api/animation/generate", json={}).status_code in (404, 422)
    assert client.post("/api/rigging/auto", json={}).status_code in (404, 422)



def test_paint_is_marked_unavailable_on_kaggle_t4(isolated_core, tmp_path, monkeypatch):
    import importlib.util
    from core.exceptions import GPUConstraintError

    repo = tmp_path / "hunyuan"
    (repo / "hy3dpaint").mkdir(parents=True)
    paint_dir = tmp_path / "paint_weights"
    paint_dir.mkdir()
    monkeypatch.setattr(
        isolated_core.config,
        "dataset_paths",
        lambda: {"hunyuan_repo": repo, "dataset_root": tmp_path, "paint_dir": paint_dir},
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in {"custom_rasterizer", "mesh_inpaint_processor"} else None)
    monkeypatch.setattr(
        isolated_core.hardware,
        "gpu_status",
        lambda: {"cuda_available": True, "free_vram_gb": 14.56, "total_vram_gb": 14.56},
    )
    status = isolated_core.texture.hunyuan_paint_status()
    assert status["available"] is False
    assert any("14.56" in reason for reason in status["blocking_reasons"])
    assert status["total_vram_gb"] == 14.56

    with pytest.raises(GPUConstraintError) as error:
        isolated_core.texture._run_hunyuan_paint(tmp_path / "m.glb", tmp_path / "r.png", tmp_path / "out.glb")
    assert error.value.code == "PAINT_INSUFFICIENT_VRAM"


def test_blender_controller_rejects_false_success_export(isolated_core, tmp_path):
    from core.exceptions import BlenderConnectionError

    class LyingClient(FakeBlenderClient):
        def send(self, payload, connect_timeout=None):
            action = payload["action"]
            if action == "import_asset":
                return {"ok": True, "active_mesh": "Mesh_0", "imported_objects": ["Mesh_0"]}
            if action == "export_asset":
                return {"ok": True, "filepath": payload["params"]["filepath"], "size_bytes": 99}
            return super().send(payload, connect_timeout=connect_timeout)

    exports_dir = isolated_core.config.path("exports_dir")
    exports_dir.mkdir(parents=True, exist_ok=True)
    controller = isolated_core.blender_controller
    controller.client = LyingClient()
    with pytest.raises(BlenderConnectionError) as error:
        controller.execute_operation(
            {"action": "export_asset", "params": {"filepath": str(exports_dir / "missing.glb"), "format": "glb"}}
        )
    assert error.value.code == "BLENDER_OUTPUT_INVALID"


def test_blender_process_uses_reference_image_texture(isolated_core, tmp_path):
    exports_dir = isolated_core.config.path("exports_dir")
    exports_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = exports_dir / "ref_asset.glb"
    trimesh.creation.box().export(str(mesh_path))
    image_path = tmp_path / "reference.png"
    Image.new("RGB", (64, 64), (120, 60, 200)).save(image_path)

    controller = isolated_core.blender_controller
    fake_client = FakeBlenderClient()
    controller.client = fake_client
    result = controller.process_mesh_in_blender(
        mesh_path,
        output_dir=exports_dir / "Blender",
        export_formats=["glb"],
        render_preview=False,
        image_path=image_path,
        bake_types=["AO"],
    )
    assert result["texturing_mode"] == "reference_image"
    assert "apply_image_texture" in fake_client.actions
    assert "bake_textures" in fake_client.actions
    assert result["baked_maps_dir"] and Path(result["baked_maps_dir"]).is_dir()
    assert result["ok"] is True


def test_apply_image_texture_validation(tmp_path, monkeypatch):
    image = tmp_path / "ref.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(image)
    op = validate_blender_operation(
        {"action": "apply_image_texture", "params": {"object_name": "Mesh_0", "image": str(image)}},
        allowed_roots=[tmp_path],
    )
    assert op["params"]["projection"] == "uv"
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "apply_image_texture", "params": {"object_name": "Mesh_0", "image": str(tmp_path / "missing.png")}})
    with pytest.raises(ValidationError):
        validate_blender_operation({"action": "apply_image_texture", "params": {"image": str(image)}})


def test_validate_export_file_detects_bad_files(tmp_path):
    from engines.geometry.processor import validate_export_file

    good_glb = tmp_path / "ok.glb"
    trimesh.creation.box().export(str(good_glb))
    assert validate_export_file(good_glb)["valid"] is True
    bad_fbx = tmp_path / "bad.fbx"
    bad_fbx.write_bytes(b"not really fbx")
    assert validate_export_file(bad_fbx)["valid"] is False
    empty = tmp_path / "empty.stl"
    empty.write_bytes(b"")
    assert validate_export_file(empty)["valid"] is False


def test_download_bundle_contains_manifest_textures_and_preview(tmp_path):
    from browser.app import _make_asset_download_bundle
    import zipfile

    asset = tmp_path / "asset.glb"
    trimesh.creation.box().export(str(asset))
    textures = tmp_path / "asset_textures"
    textures.mkdir()
    (textures / "albedo.png").write_bytes(b"texture")
    (tmp_path / "asset_preview.png").write_bytes(b"preview")
    bundle = _make_asset_download_bundle(asset, {"profile": "balanced", "duration_sec": 3.2})
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        assert "manifest.json" in names
        assert "textures/albedo.png" in names
        assert "asset_preview.png" in names
        assert "asset.glb" in names
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["asset"] == "asset.glb"
        assert manifest["metadata"]["profile"] == "balanced"


def test_image_generation_appends_performance_record(isolated_core, tmp_path, monkeypatch):
    from core.performance import recent_performance
    import sys
    import types

    img_path = tmp_path / "perf_log_input.png"
    Image.new("RGBA", (64, 64), (30, 120, 80, 255)).save(img_path)
    sample_mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    fake_torch = types.SimpleNamespace(Generator=lambda device=None: types.SimpleNamespace(manual_seed=lambda s: s))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with (
        patch.object(isolated_core.models, "acquire", return_value=lambda **kw: [sample_mesh]),
        patch.object(isolated_core.models, "clear_cuda_cache"),
    ):
        isolated_core.image_to_3d.generate(image_path=img_path, profile="fast", remove_background=False)
    records = recent_performance(isolated_core, limit=5)
    assert records and records[0]["stage"] == "image_to_3d"
    assert "duration_sec" in records[0]

def test_blender_result_evaluator_is_fail_closed():
    from blender.communication.result_check import OpStatus, evaluate_blender_result

    assert evaluate_blender_result({"ok": True, "status": "completed"}) == OpStatus.COMPLETED
    assert evaluate_blender_result({"status": "completed"}) == OpStatus.COMPLETED
    assert evaluate_blender_result({"status": "skipped"}) == OpStatus.SKIPPED
    assert evaluate_blender_result({"ok": False, "error": "nope"}) == OpStatus.FAILED
    assert evaluate_blender_result({"ok": False, "status": "skipped"}) == OpStatus.FAILED
    assert evaluate_blender_result(None) == OpStatus.NOT_EXECUTED
    assert evaluate_blender_result("not-json") == OpStatus.FAILED
    assert evaluate_blender_result({"message": "maybe"}) == OpStatus.FAILED


def test_animation_controller_helper_uses_generic_allowlisted_action(isolated_core):
    controller = isolated_core.blender_controller
    calls = []
    def fake_execute(op, **kwargs):
        calls.append(op)
        return {"ok": True, "keyframes": 2}
    controller.execute_operation = fake_execute
    result = controller.animate_object("Gear_A", [
        {"frame": 1, "rotation_deg": [0, 0, 0]},
        {"frame": 24, "rotation_deg": [0, 0, 360]},
    ])
    assert result["ok"] is True
    assert calls[0]["action"] == "animate_object"
    assert calls[0]["params"]["object_name"] == "Gear_A"


def test_animation_operation_validation():
    valid = validate_blender_operation({
        "action": "animate_object",
        "params": {
            "object_name": "Gear_A",
            "keyframes": [
                {"frame": 1, "rotation_deg": [0, 0, 0]},
                {"frame": 24, "rotation_deg": [0, 0, 360], "location": [0, 0, 1]},
            ],
        },
    })
    assert valid["params"]["object_name"] == "Gear_A"
    assert valid["params"]["keyframes"][1]["frame"] == 24

    with pytest.raises(ValidationError):
        validate_blender_operation({
            "action": "animate_object",
            "params": {"object_name": "Gear_A", "keyframes": [{"frame": 1}]},
        })
    with pytest.raises(ValidationError):
        validate_blender_operation({
            "action": "animate_object",
            "params": {"object_name": "Gear_A", "keyframes": [
                {"frame": 24, "location": [0, 0, 0]},
                {"frame": 12, "location": [1, 0, 0]},
            ]},
        })


def test_blender_reference_image_invalid_path_is_not_silently_ignored(isolated_core, tmp_path):
    mesh = tmp_path / "input.glb"
    trimesh.creation.box().export(str(mesh))
    with pytest.raises(FileNotFoundError, match="Reference image not found"):
        isolated_core.blender_controller.process_mesh_in_blender(
            mesh, image_path=tmp_path / "missing-reference.png"
        )

