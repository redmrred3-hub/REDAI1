"""Stage 7: FastAPI REST backend and optional static web shell for RED AI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from core import RedAIError, get_core

STATIC_DIR = Path(__file__).resolve().parent / "static"


class UnderstandRequest(BaseModel):
    prompt: str = ""
    image_path: Optional[str] = None
    mesh_path: Optional[str] = None


class AssistantChatRequest(BaseModel):
    prompt: str = ""
    image_path: Optional[str] = None
    mesh_path: Optional[str] = None
    allow_procedural_fallback: bool = True
    execute_blender: bool = False
    confirm_destructive: bool = False
    async_mode: bool = False


class TextTo3DRequest(BaseModel):
    prompt: str
    style: Optional[str] = None
    steps: Optional[int] = 25
    octree_resolution: Optional[int] = 256
    seed: Optional[int] = 1234
    allow_procedural_fallback: bool = True
    project_colors: bool = True
    enhance_prompt: bool = True
    export_formats: List[str] = Field(default_factory=lambda: ["glb", "obj"])
    async_mode: bool = False


class GeometryRequest(BaseModel):
    mesh_path: str
    optimize: bool = False
    target_faces: Optional[int] = None
    generate_uvs: bool = True


class OptimizationRequest(BaseModel):
    mesh_path: str
    target_faces: Optional[int] = None
    output_path: Optional[str] = None
    async_mode: bool = False


class TerrainRequest(BaseModel):
    prompt: str = ""
    config: Dict[str, Any] = Field(default_factory=dict)
    output_dir: Optional[str] = None
    async_mode: bool = False


class RigRequest(BaseModel):
    mesh_path: str
    preset_name: str = "biped_simple"
    skinning_method: str = "heat_diffusion"
    max_influences: int = Field(default=4, ge=1, le=8)
    output_dir: Optional[str] = None
    async_mode: bool = False


class AnimationGenerateRequest(BaseModel):
    mesh_path: str
    preset_name: str = "biped_simple"
    motion_type: str = "walk"
    speed: float = Field(default=1.0, gt=0.0, le=10.0)
    skinning_method: str = "heat_diffusion"
    max_influences: int = Field(default=4, ge=1, le=8)
    output_dir: Optional[str] = None
    async_mode: bool = False


class AssetPipelineRequest(BaseModel):
    prompt: str = ""
    image_path: Optional[str] = None
    mesh_path: Optional[str] = None
    allow_procedural_fallback: bool = True
    apply_material: bool = True
    optimize_mesh: bool = True
    target_faces: Optional[int] = None
    prepare_unreal: bool = True
    texture_resolution: int = 512
    steps: int = 25
    async_mode: bool = False


class MaterialRequest(BaseModel):
    mesh_path: str
    prompt: str = ""
    preset: Optional[str] = None
    image_path: Optional[str] = None
    resolution: int = 512
    prefer_hunyuan_paint: bool = False
    bake_mesh_maps: bool = True
    use_blender_cycles: bool = False
    bake_types: Optional[List[str]] = None
    async_mode: bool = False


class BlenderRequest(BaseModel):
    prompt: str = ""
    asset_path: Optional[str] = None
    execute: bool = False
    confirm_destructive: bool = False
    operations: Optional[List[Dict[str, Any]]] = None


class BlenderLaunchRequest(BaseModel):
    headless: bool = False


class BlenderBundleRequest(BaseModel):
    bundle: Dict[str, Any]
    local_mesh_path: Optional[str] = None
    execute: bool = False
    confirm_destructive: bool = False


class UnrealExportRequest(BaseModel):
    mesh_path: str
    asset_name: Optional[str] = None
    scale_to_centimeters: bool = False


class SettingsUpdateRequest(BaseModel):
    updates: Dict[str, Any]


def create_app(core_instance=None, mount_gradio: bool = False) -> FastAPI:
    core = core_instance or get_core()
    app = FastAPI(title="RED AI CORE Studio", version=str(core.config.get("app.version", "1.0.0")))

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index():
        index = STATIC_DIR / "index.html"
        if not index.is_file():
            return HTMLResponse("<h1>RED AI Studio UI missing</h1>", status_code=404)
        return HTMLResponse(index.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def api_health():
        return {
            "status": "ok",
            "app": core.config.get("app.name"),
            "version": core.config.get("app.version"),
            "environment": core.config.environment,
            "hardware": core.hardware.snapshot(),
            "models": core.models.status(),
            "blender": core.blender_controller.status(),
            "storage": core.storage.storage_health(),
        }

    @app.get("/api/diagnostics")
    def api_diagnostics():
        return core.diagnostics()

    @app.post("/api/gpu/unload")
    def api_gpu_unload():
        count = core.models.unload_all()
        core.models.clear_cuda_cache()
        return {"unloaded_count": count, "hardware": core.hardware.snapshot()}

    @app.post("/api/understand")
    def api_understand(req: UnderstandRequest):
        return core.understanding.analyze(prompt=req.prompt, image_path=req.image_path, mesh_path=req.mesh_path)

    @app.post("/api/assistant/chat")
    def api_assistant_chat(req: AssistantChatRequest):
        def _exec_chat(task_id: Optional[str] = None):
            res = core.execute_command(
                prompt=req.prompt,
                image_path=req.image_path,
                mesh_path=req.mesh_path,
                allow_procedural_fallback=req.allow_procedural_fallback,
                execute_blender=req.execute_blender,
                confirm_destructive=req.confirm_destructive,
            )
            res["chat_history"] = core.understanding.context.gradio_chat_messages()
            res["active_mesh_path"] = core.understanding.context.active_mesh_path
            return res

        try:
            if req.async_mode:
                rec = core.tasks.submit(
                    "assistant_chat",
                    f"Assistant: {(req.prompt or 'command')[:60]}",
                    _exec_chat,
                )
                return {"queued": True, "task": rec.to_dict()}
            return _exec_chat()
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.get("/api/assistant/history")
    def api_assistant_history():
        return {
            "messages": core.understanding.context.gradio_chat_messages(),
            "active_mesh_path": core.understanding.context.active_mesh_path,
        }

    @app.post("/api/assistant/clear")
    def api_assistant_clear():
        core.understanding.context.clear_chat()
        return {"cleared": True, "messages": []}

    @app.post("/api/assets/upload-image")
    async def api_upload_reference_image(file: UploadFile = File(...)):
        assets_dir = core.config.path("assets_dir") / "uploads"
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe_name = core.files.sanitize_filename(Path(file.filename or "upload.png").stem, fallback="upload")
        ext = Path(file.filename or "upload.png").suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(status_code=400, detail="Upload PNG, JPG, JPEG, or WEBP image.")
        dest = assets_dir / f"{safe_name}{ext}"
        dest.write_bytes(await file.read())
        core.understanding.context.active_image_path = str(dest)
        return {"image_path": str(dest), "filename": dest.name}

    @app.post("/api/assets/upload-mesh")
    async def api_upload_mesh(file: UploadFile = File(...), register_in_library: bool = Form(True)):
        uploads_dir = core.config.path("assets_dir") / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = core.files.sanitize_filename(Path(file.filename or "model.glb").stem, fallback="model")
        ext = Path(file.filename or "model.glb").suffix.lower() or ".glb"
        if ext not in {".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply"}:
            raise HTTPException(status_code=400, detail="Upload a .glb, .gltf, .obj, .fbx, .stl, or .ply mesh.")
        dest = uploads_dir / f"{safe_name}{ext}"
        dest.write_bytes(await file.read())
        core.understanding.context.active_mesh_path = str(dest)

        geometry = None
        if ext != ".fbx":
            try:
                geometry = core.geometry.inspect(dest, fast=True)
            except Exception as exc:
                core.log.warning("Geometry inspect skipped for %s: %s", dest.name, exc)

        asset_id = None
        if register_in_library:
            rec = core.library.register_asset(
                name=safe_name,
                source_type="kaggle_pc_transfer",
                mesh_path=dest,
                prompt=f"Imported mesh {dest.name}",
                metadata={"geometry": geometry, "imported_from": file.filename},
            )
            asset_id = rec["asset_id"]
        return {"mesh_path": str(dest), "filename": dest.name, "geometry": geometry, "asset_id": asset_id}

    @app.post("/api/generate/text")
    def api_generate_text(req: TextTo3DRequest):
        try:
            if req.async_mode:
                rec = core.tasks.submit(
                    "text_to_3d",
                    f"Text-to-3D: {req.prompt[:60]}",
                    core.text_to_3d.generate,
                    prompt=req.prompt,
                    style=req.style,
                    steps=req.steps,
                    octree_resolution=req.octree_resolution,
                    seed=req.seed,
                    export_formats=req.export_formats,
                    allow_procedural_fallback=req.allow_procedural_fallback,
                    project_colors=req.project_colors,
                    enhance_prompt=req.enhance_prompt,
                )
                return {"queued": True, "task": rec.to_dict()}
            return core.text_to_3d.generate(
                prompt=req.prompt,
                style=req.style,
                steps=req.steps,
                octree_resolution=req.octree_resolution,
                seed=req.seed,
                export_formats=req.export_formats,
                allow_procedural_fallback=req.allow_procedural_fallback,
                project_colors=req.project_colors,
                enhance_prompt=req.enhance_prompt,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/generate/image")
    async def api_generate_image(
        file: UploadFile = File(...),
        steps: int = Form(25),
        guidance: float = Form(5.0),
        octree_resolution: int = Form(256),
        seed: int = Form(1234),
        remove_background: bool = Form(True),
        project_colors: bool = Form(True),
        async_mode: bool = Form(False),
    ):
        assets_dir = core.config.path("assets_dir") / "uploads"
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe_name = core.files.sanitize_filename(Path(file.filename or "upload.png").stem, fallback="upload")
        ext = Path(file.filename or "upload.png").suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(status_code=400, detail="Upload PNG, JPG, JPEG, or WEBP image.")
        dest = assets_dir / f"{safe_name}{ext}"
        dest.write_bytes(await file.read())
        try:
            if async_mode:
                rec = core.tasks.submit(
                    "image_to_3d",
                    f"Image-to-3D: {dest.name}",
                    core.image_to_3d.generate,
                    image_path=dest,
                    steps=steps,
                    guidance=guidance,
                    octree_resolution=octree_resolution,
                    seed=seed,
                    remove_background=remove_background,
                    project_colors=project_colors,
                )
                return {"queued": True, "task": rec.to_dict(), "uploaded_image": str(dest)}
            return core.image_to_3d.generate(
                image_path=dest,
                steps=steps,
                guidance=guidance,
                octree_resolution=octree_resolution,
                seed=seed,
                remove_background=remove_background,
                project_colors=project_colors,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code, "uploaded_image": str(dest)})

    @app.post("/api/geometry/process")
    def api_geometry_process(req: GeometryRequest):
        try:
            return core.geometry.process(
                mesh_path=req.mesh_path,
                optimize=req.optimize,
                target_faces=req.target_faces,
                generate_uvs=req.generate_uvs,
            )
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/optimization/process")
    def api_optimization_process(req: OptimizationRequest):
        def _run():
            return core.optimize_mesh(
                mesh_path=req.mesh_path,
                target_faces=req.target_faces,
                output_path=req.output_path,
            )
        try:
            if req.async_mode:
                rec = core.tasks.submit("optimization", f"Optimize: {Path(req.mesh_path).name}", _run)
                return {"queued": True, "task": rec.to_dict()}
            return _run()
        except (RedAIError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/terrain/generate")
    def api_terrain_generate(req: TerrainRequest):
        def _run():
            return core.generate_terrain(prompt=req.prompt, config=req.config, output_dir=req.output_dir)
        try:
            if req.async_mode:
                rec = core.tasks.submit("terrain_generation", "Generate terrain", _run)
                return {"queued": True, "task": rec.to_dict()}
            return _run()
        except (RedAIError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/rigging/auto")
    def api_rigging_auto(req: RigRequest):
        def _run():
            return core.rig_mesh(
                mesh_path=req.mesh_path,
                preset_name=req.preset_name,
                skinning_method=req.skinning_method,
                max_influences=req.max_influences,
                output_dir=req.output_dir,
            )
        try:
            if req.async_mode:
                rec = core.tasks.submit("auto_rig", f"Rig: {Path(req.mesh_path).name}", _run)
                return {"queued": True, "task": rec.to_dict()}
            return _run()
        except (RedAIError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/animation/generate")
    def api_animation_generate(req: AnimationGenerateRequest):
        def _run():
            return core.generate_animation(
                mesh_path=req.mesh_path,
                preset_name=req.preset_name,
                motion_type=req.motion_type,
                speed=req.speed,
                skinning_method=req.skinning_method,
                max_influences=req.max_influences,
                output_dir=req.output_dir,
            )
        try:
            if req.async_mode:
                rec = core.tasks.submit("animation_generation", f"Animate: {Path(req.mesh_path).name}", _run)
                return {"queued": True, "task": rec.to_dict()}
            return _run()
        except (RedAIError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/animation/catalog")
    def api_animation_catalog():
        return {
            "rig_presets": core.rigging.list_presets(),
            "animation_presets": core.procedural_animation.library.list_animations(),
            "execution": "Live armature creation, rigging, and animation baking are delegated to the Blender bridge.",
        }

    @app.post("/api/pipeline/run")
    def api_pipeline_run(req: AssetPipelineRequest):
        def _run():
            return core.run_asset_pipeline(
                prompt=req.prompt,
                image_path=req.image_path,
                mesh_path=req.mesh_path,
                allow_procedural_fallback=req.allow_procedural_fallback,
                apply_material=req.apply_material,
                optimize_mesh=req.optimize_mesh,
                target_faces=req.target_faces,
                prepare_unreal=req.prepare_unreal,
                texture_resolution=req.texture_resolution,
                steps=req.steps,
            )
        try:
            if req.async_mode:
                rec = core.tasks.submit("asset_pipeline", "Complete RED AI asset pipeline", _run)
                return {"queued": True, "task": rec.to_dict()}
            return _run()
        except (RedAIError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/materials/presets")
    def api_material_presets():
        return {"presets": core.texture.list_presets(), "hunyuan_paint": core.texture.hunyuan_paint_status()}

    @app.post("/api/materials/apply")
    def api_materials_apply(req: MaterialRequest):
        def _exec_material(task_id: Optional[str] = None):
            if req.use_blender_cycles:
                return core.texture.bake_textures(
                    mesh_path=req.mesh_path,
                    resolution=req.resolution,
                    preset=req.preset,
                    prompt=req.prompt,
                    use_blender_bridge=True,
                )
            return core.texture.apply_material(
                mesh_path=req.mesh_path,
                prompt=req.prompt,
                preset=req.preset,
                image_path=req.image_path,
                resolution=req.resolution,
                prefer_hunyuan_paint=req.prefer_hunyuan_paint,
                bake_mesh_maps=req.bake_mesh_maps,
            )

        try:
            if req.async_mode:
                rec = core.tasks.submit(
                    "material_texture",
                    f"Materials: {req.preset or req.prompt or Path(req.mesh_path).name}",
                    _exec_material,
                )
                return {"queued": True, "task": rec.to_dict()}
            return _exec_material()
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/library")
    def api_library_list(q: str = "", source_type: Optional[str] = None, limit: int = 100):
        return {"assets": core.library.list_assets(query=q, source_type=source_type, limit=limit)}

    @app.get("/api/library/{asset_id}")
    def api_library_get(asset_id: str):
        item = core.library.get_asset(asset_id)
        if not item:
            raise HTTPException(status_code=404, detail="Asset not found")
        return item

    @app.delete("/api/library/{asset_id}")
    def api_library_delete(asset_id: str):
        if not core.library.delete_asset(asset_id):
            raise HTTPException(status_code=404, detail="Asset not found")
        return {"deleted": asset_id}

    @app.get("/api/blender/status")
    def api_blender_status():
        return core.blender_controller.status()

    @app.post("/api/blender/plan")
    def api_blender_plan(req: BlenderRequest):
        try:
            return core.blender_intelligence.translate(
                prompt=req.prompt,
                asset_path=req.asset_path,
                confirm_destructive=req.confirm_destructive,
            )
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/blender/execute")
    def api_blender_execute(req: BlenderRequest):
        try:
            if req.operations is not None:
                ops = core.blender_controller.remap_cross_machine_operations(req.operations, local_mesh_path=req.asset_path)
                plan = {"operations": ops}
                if not req.execute:
                    bundle = core.blender_intelligence.save_instruction_bundle(plan)
                    return {"plan": plan, "bundle_path": str(bundle), "executed_live": False}
                exec_res = core.blender_controller.execute_batch(
                    ops,
                    confirm_destructive=req.confirm_destructive,
                    local_mesh_path=req.asset_path,
                )
                return {"plan": plan, "execution": exec_res}

            task_plan = core.blender_intelligence.plan(
                prompt=req.prompt,
                asset_path=req.asset_path,
                confirm_destructive=req.confirm_destructive,
            )
            plan = core.blender_intelligence._task_plan_to_response(req.prompt, task_plan)
            if task_plan.needs_clarification:
                return {
                    "plan": plan,
                    "executed_live": False,
                    "needs_clarification": True,
                    "clarification_question": task_plan.clarification_question,
                }
            if not req.execute:
                bundle = core.blender_intelligence.save_instruction_bundle(plan)
                return {"plan": plan, "bundle_path": str(bundle), "executed_live": False}
            exec_res = core.blender_controller.execute_plan(
                task_plan,
                context=core.blender_intelligence.context,
                confirm_destructive=req.confirm_destructive,
                local_mesh_path=req.asset_path,
            )
            return {"plan": plan, "execution": exec_res}
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/blender/import-bundle")
    def api_blender_import_bundle(req: BlenderBundleRequest):
        try:
            raw_ops = req.bundle.get("operations") if isinstance(req.bundle, dict) else None
            if not isinstance(raw_ops, list):
                raise HTTPException(status_code=400, detail="Bundle JSON must contain an 'operations' list.")
            remapped = core.blender_controller.remap_cross_machine_operations(
                raw_ops,
                local_mesh_path=req.local_mesh_path,
            )
            plan = {"operations": remapped, "remapped_from_transfer": True}
            if not req.execute:
                bundle_path = core.blender_intelligence.save_instruction_bundle(plan, filename="local_blender_bundle.json")
                return {"plan": plan, "bundle_path": str(bundle_path), "executed_live": False}
            exec_res = core.blender_controller.execute_batch(
                remapped,
                confirm_destructive=req.confirm_destructive,
                local_mesh_path=req.local_mesh_path,
            )
            return {"plan": plan, "execution": exec_res}
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/blender/launch")
    def api_blender_launch(req: BlenderLaunchRequest):
        try:
            return core.blender_controller.launch_blender(headless=req.headless)
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/blender/scene")
    def api_blender_scene():
        try:
            return core.blender_controller.inspect_scene()
        except RedAIError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc), "code": exc.code})

    @app.post("/api/unreal/export")
    def api_unreal_export(req: UnrealExportRequest):
        try:
            return core.unreal_exporter.prepare_asset(
                mesh_path=req.mesh_path,
                asset_name=req.asset_name,
                scale_to_centimeters=req.scale_to_centimeters,
            )
        except (RedAIError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/tasks")
    def api_tasks(limit: int = 50):
        return {"tasks": core.tasks.list_tasks(limit=limit)}

    @app.get("/api/tasks/{task_id}")
    def api_task_detail(task_id: str):
        rec = core.tasks.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Task not found")
        return rec.to_dict()

    @app.get("/api/settings")
    def api_settings_get():
        return core.config.to_dict()

    @app.post("/api/settings")
    def api_settings_update(req: SettingsUpdateRequest):
        for k, v in req.updates.items():
            core.config.set(k, v)
        saved = core.config.save_user_config()
        return {"saved_to": str(saved), "config": core.config.to_dict()}

    @app.post("/api/storage/backup")
    def api_storage_backup(include_outputs: bool = True):
        return core.storage.create_backup_archive(include_outputs=include_outputs)

    @app.get("/api/storage/recovery")
    def api_storage_recovery():
        return core.storage.latest_session_recovery()

    @app.get("/api/logs")
    def api_logs(limit: int = 150, level: Optional[str] = None):
        return {"logs": core.logs.recent_logs(limit=limit, level=level), "events": core.logs.recent_events(limit=50)}

    @app.get("/api/files/download")
    def api_file_download(path: str):
        download_roots = [
            core.config.path("output_dir"),
            core.config.path("exports_dir"),
            core.config.path("model_library_dir"),
            core.config.path("backups_dir"),
            core.config.path("assets_dir"),
        ]
        candidate = Path(path).resolve()
        if not any(_is_subpath(candidate, r) for r in download_roots):
            raise HTTPException(status_code=403, detail="Access outside downloadable artifact directories blocked.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path=str(candidate), filename=candidate.name)

    if mount_gradio:
        try:
            import gradio as gr
            from browser.app import RED_AI_CSS, build_gradio_interface

            demo = build_gradio_interface()
            if hasattr(demo, "queue"):
                demo.queue(max_size=16)
            gr.mount_gradio_app(app, demo, path="/gradio", css=RED_AI_CSS)
        except Exception as exc:
            core.log.warning("Could not mount secondary Gradio interface at /gradio: %s", exc)

    return app


def _start_gradio_tunnel_when_ready(port: int) -> None:
    """Wait briefly for uvicorn to bind the local port, then expose the Desktop Studio via Gradio's share tunnel."""
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.5):
                break
        except OSError:
            time.sleep(0.25)

    try:
        from gradio import networking

        share_url = networking.setup_tunnel(
            local_host="127.0.0.1",
            local_port=int(port),
            share_token=secrets.token_urlsafe(32),
            share_server_address=None,
            share_server_tls_certificate=None,
        )
        print("\n========================================================================", flush=True)
        print(f"* RED AI CORE Studio Local URL:  http://127.0.0.1:{port}", flush=True)
        print(f"* RED AI CORE Studio Public URL: {share_url}", flush=True)
        print(f"* Open this URL for the full Desktop UI on Kaggle!", flush=True)
        print(f"* Fallback Gradio interface:     {share_url.rstrip('/')}/gradio", flush=True)
        print("========================================================================\n", flush=True)
    except Exception as exc:
        print(f"[WARNING] Public tunnel setup failed ({exc}). Local studio remains available at http://127.0.0.1:{port}", flush=True)


def launch_studio_server(
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
    mount_gradio: bool = True,
) -> None:
    core = get_core()
    studio_app = create_app(core_instance=core, mount_gradio=mount_gradio)
    use_share = bool(share or core.config.environment == "kaggle")
    if use_share:
        threading.Thread(target=_start_gradio_tunnel_when_ready, args=(int(port),), daemon=True).start()
    uvicorn.run(studio_app, host=host, port=int(port))


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root.resolve())
        return True
    except ValueError:
        return False


app = create_app()


if __name__ == "__main__":
    cfg = get_core().config
    parser = argparse.ArgumentParser(description="Launch RED AI CORE Desktop Web Studio")
    parser.add_argument("--host", default=str(cfg.get("browser.host", "0.0.0.0")))
    parser.add_argument("--port", type=int, default=int(cfg.get("browser.port", 7860)))
    parser.add_argument("--share", action="store_true", help="Expose Studio publicly via Gradio share tunnel (recommended on Kaggle)")
    parser.add_argument("--no-gradio", action="store_true", help="Skip mounting fallback Gradio UI at /gradio")
    args = parser.parse_args()
    launch_studio_server(
        host=args.host,
        port=args.port,
        share=args.share,
        mount_gradio=not args.no_gradio,
    )
