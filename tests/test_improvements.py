"""Tests for the new-things branch improvements: profiles, performance reporting, Blender workflow, exports."""
from pathlib import Path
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
        if action == "export_asset":
            Path(params["filepath"]).write_bytes(b"exported-model")
            return {"ok": True, "filepath": params["filepath"], "size_bytes": 14}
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
    assert result["object_name"] == "Mesh_0"
    assert result["material_preset"] == "metal"
    assert {item["format"] for item in result["exports"]} == {"glb", "fbx"}
    assert result["preview_path"] and Path(result["preview_path"]).is_file()
    assert fake_client.actions[:4] == ["import_asset", "cleanup_mesh", "unwrap_uvs", "create_pbr_material"]
    assert "render_preview" in fake_client.actions
    assert result["duration_sec"] >= 0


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
            Path(op["params"]["filepath"]).write_bytes(b"fbxdata")
            return {"ok": True, "filepath": op["params"]["filepath"], "size_bytes": 7}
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
