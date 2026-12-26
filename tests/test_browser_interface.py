"""Tests for Stage 7: FastAPI Browser Server & Gradio Browser Interface."""
from fastapi.testclient import TestClient

from browser.app import build_gradio_interface
from browser.server import create_app


def test_fastapi_studio_endpoints(isolated_core):
    app = create_app(core_instance=isolated_core)
    client = TestClient(app)

    # Index HTML renders the RED AI Studio
    r = client.get("/")
    assert r.status_code == 200
    assert "RED AI" in r.text

    # Health & Diagnostics
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Understanding endpoint
    u = client.post("/api/understand", json={"prompt": "Create a futuristic military vehicle"})
    assert u.status_code == 200
    assert u.json()["task_type"] == "text_to_3d"

    # Conversational Assistant endpoints
    ac = client.post("/api/assistant/chat", json={"prompt": "What GPU models are ready right now?"})
    assert ac.status_code == 200
    assert ac.json()["plan"]["task_type"] == "assistant_advice"
    assert len(ac.json()["chat_history"]) == 2
    assert client.get("/api/assistant/history").status_code == 200
    assert client.post("/api/assistant/clear").status_code == 200

    # Inline reference image upload endpoint for Dashboard AI Command bar
    up = client.post("/api/assets/upload-image", files={"file": ("ref.png", b"\x89PNG\r\n\x1a\nfakepng", "image/png")})
    assert up.status_code == 200
    assert "image_path" in up.json()

    # Async task queueing + polling (prevents Kaggle proxy timeouts during long GPU jobs)
    import time as _time

    q_chat = client.post("/api/assistant/chat", json={"prompt": "What GPU models are ready?", "async_mode": True})
    assert q_chat.status_code == 200
    assert q_chat.json()["queued"] is True
    tid = q_chat.json()["task"]["task_id"]
    for _ in range(120):
        td = client.get(f"/api/tasks/{tid}").json()
        assert td["status"] != "failed", f"Assistant task failed: {td.get('error')}"
        if td["status"] == "completed":
            assert td["result"]["plan"]["task_type"] == "assistant_advice"
            break
        _time.sleep(0.05)
    else:
        raise AssertionError(f"Queued assistant task timed out (status={td['status']})")

    # Text-to-3D generation endpoint (CPU procedural fallback)
    g = client.post("/api/generate/text", json={"prompt": "Create a wooden table", "allow_procedural_fallback": True})
    assert g.status_code == 200
    glb_path = g.json()["glb_path"]

    # Geometry process endpoint
    gp = client.post("/api/geometry/process", json={"mesh_path": glb_path, "optimize": False, "generate_uvs": True})
    assert gp.status_code == 200
    assert gp.json()["after_stats"]["valid_geometry"] is True

    # Material apply endpoint
    mp = client.post("/api/materials/apply", json={"mesh_path": glb_path, "preset": "oak_wood", "resolution": 256})
    assert mp.status_code == 200
    assert mp.json()["preset"] == "oak_wood"

    q_mat = client.post("/api/materials/apply", json={"mesh_path": glb_path, "preset": "oak_wood", "resolution": 128, "async_mode": True})
    assert q_mat.status_code == 200
    assert q_mat.json()["queued"] is True
    mid = q_mat.json()["task"]["task_id"]
    for _ in range(120):
        md = client.get(f"/api/tasks/{mid}").json()
        assert md["status"] != "failed", f"Material task failed: {md.get('error')}"
        if md["status"] == "completed":
            assert md["result"]["preset"] == "oak_wood"
            break
        _time.sleep(0.05)
    else:
        raise AssertionError(f"Queued material task timed out (status={md['status']})")

    # Blender plan & offline bundle endpoint
    bp = client.post("/api/blender/execute", json={"prompt": "Add a camera and lighting", "execute": False})
    assert bp.status_code == 200
    assert bp.json()["executed_live"] is False

    # One-click pipeline endpoint (used to fail with a removed keyword argument)
    run = client.post("/api/pipeline/run", json={"mesh_path": mp.json()["glb_path"], "apply_material": False})
    assert run.status_code == 200, run.text
    assert client.post("/api/unreal/export", json={"mesh_path": "x"}).status_code in (404, 405)

    # Library listing, delete & secure download
    lib = client.get("/api/library")
    assert lib.status_code == 200
    assert len(lib.json()["assets"]) >= 1
    first_id = lib.json()["assets"][0]["asset_id"]

    # Cross-machine PC transfer: upload GLB mesh & import Kaggle blender_ops_bundle.json
    import trimesh as _trimesh

    exports_dir = isolated_core.config.path("exports_dir")
    transfer_glb = isolated_core.config.path("workspace") / "_tmp_kaggle_transfer.glb"
    _trimesh.creation.box().export(str(transfer_glb))
    with transfer_glb.open("rb") as fh:
        up_mesh = client.post(
            "/api/assets/upload-mesh",
            files={"file": ("kaggle_wolf.glb", fh.read(), "model/gltf-binary")},
        )
    assert up_mesh.status_code == 200
    up_mesh_data = up_mesh.json()
    assert up_mesh_data["filename"] == "kaggle_wolf.glb"
    assert up_mesh_data["geometry"]["valid_geometry"] is True
    assert up_mesh_data["asset_id"]

    kaggle_bundle = {
        "schema_version": "red_ai.blender_ops.v1",
        "operations": [
            {"action": "import_asset", "params": {"filepath": "/kaggle/working/RED_AI_CORE/exports/kaggle_wolf.glb"}},
            {"action": "unwrap_uvs", "params": {"method": "smart_project"}},
            {"action": "export_asset", "params": {"filepath": "/kaggle/working/RED_AI_CORE/exports/Blender/SM_KaggleWolf.fbx", "format": "fbx"}},
        ],
    }
    imp_bundle = client.post(
        "/api/blender/import-bundle",
        json={"bundle": kaggle_bundle, "local_mesh_path": up_mesh_data["mesh_path"], "execute": False},
    )
    assert imp_bundle.status_code == 200
    imp_data = imp_bundle.json()
    assert imp_data["executed_live"] is False
    remapped_ops = imp_data["plan"]["operations"]
    assert remapped_ops[0]["params"]["filepath"] == up_mesh_data["mesh_path"]
    assert "SM_KaggleWolf.fbx" in remapped_ops[2]["params"]["filepath"]
    assert str(exports_dir) in remapped_ops[2]["params"]["filepath"]

    dl = client.get("/api/files/download", params={"path": glb_path})
    assert dl.status_code == 200
    assert len(dl.content) > 100

    # Delete asset from library
    del_res = client.delete(f"/api/library/{first_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] == first_id

    # Path traversal blocked on download
    bad_dl = client.get("/api/files/download", params={"path": "C:/Windows/System32/drivers/etc/hosts"})
    assert bad_dl.status_code == 403

    # Backup, Logs & GPU VRAM unload endpoint
    assert client.post("/api/storage/backup").status_code == 200
    assert client.get("/api/logs").status_code == 200
    gpu_free = client.post("/api/gpu/unload")
    assert gpu_free.status_code == 200
    assert "unloaded_count" in gpu_free.json()


def test_gradio_interface_builds_cleanly(isolated_core, monkeypatch):
    monkeypatch.setattr("browser.app.get_core", lambda: isolated_core)
    demo = build_gradio_interface()
    assert demo is not None
