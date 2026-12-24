"""RED AI CORE — Central orchestrator coordinating all 12 RED AI stages."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

# Reduce CUDA allocator fragmentation on 14.5 GB T4 GPUs when PyTorch loads later
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from config import ConfigManager
from core.diagnostics import run_system_diagnostics
from core.file_manager import FileManager
from core.hardware import HardwareMonitor
from core.logging_manager import LogManager
from core.model_manager import ModelManager
from core.recovery import RecoveryManager
from core.task_manager import TaskManager
from core.exceptions import SecurityError


class RedAICore:
    """Central runtime backbone for RED AI."""

    def __init__(self, config_path: Optional[Path | str] = None, overrides: Optional[Dict[str, Any]] = None):
        self.config = ConfigManager(config_path=config_path, overrides=overrides)
        self.config.ensure_directories()

        self.logs = LogManager(
            log_dir=self.config.path("logs_dir"),
            level=str(self.config.get("app.log_level", "INFO")),
        )
        self.log = self.logs.get_logger("core")

        ds = self.config.dataset_paths()
        self.files = FileManager(
            workspace=self.config.path("workspace"),
            allowed_roots=[ds["dataset_root"], self.config.path("repo_root")],
        )
        self.hardware = HardwareMonitor(
            workspace=self.config.path("workspace"),
            kaggle_limit_gb=float(self.config.get("storage.kaggle_working_limit_gb", 20.0)),
        )
        self.models = ModelManager(
            hardware_monitor=self.hardware,
            staged_execution=bool(self.config.get("gpu.staged_execution", True)),
            clear_cache_between_stages=bool(self.config.get("gpu.clear_cache_between_stages", True)),
        )
        self.tasks = TaskManager()
        self.recovery = RecoveryManager(self.models)

        # Lazily constructed subsystem handles (initialized on first property access)
        self._understanding = None
        self._image_to_3d = None
        self._text_to_3d = None
        self._geometry = None
        self._texture = None
        self._optimization = None
        self._terrain = None
        self._animation = None
        self._rigging = None
        self._procedural_animation = None
        self._animation_preview = None
        self._animation_baking = None
        self._animation_retargeting = None
        self._blender_intelligence = None
        self._blender_controller = None
        self._unreal_exporter = None
        self._library = None
        self._storage = None

        self.log.info(
            "RED AI CORE v%s initialized (env=%s, workspace=%s)",
            self.config.get("app.version"),
            self.config.environment,
            self.config.path("workspace"),
        )
        self.logs.record_event("core", "init", "ok", {"environment": self.config.environment})

    @property
    def understanding(self):
        if self._understanding is None:
            from intelligence import UnderstandingEngine

            self._understanding = UnderstandingEngine(self)
        return self._understanding

    @property
    def image_to_3d(self):
        if self._image_to_3d is None:
            from engines.image_to_3d import HunyuanImageTo3DEngine

            self._image_to_3d = HunyuanImageTo3DEngine(self)
        return self._image_to_3d

    @property
    def text_to_3d(self):
        if self._text_to_3d is None:
            from engines.text_to_3d import TextTo3DEngine

            self._text_to_3d = TextTo3DEngine(self)
        return self._text_to_3d

    @property
    def geometry(self):
        if self._geometry is None:
            from engines.geometry import MeshProcessingEngine

            self._geometry = MeshProcessingEngine(self)
        return self._geometry

    @property
    def texture(self):
        if self._texture is None:
            from engines.texture import MaterialTextureEngine

            self._texture = MaterialTextureEngine(self)
        return self._texture

    @property
    def optimization(self):
        if self._optimization is None:
            from engines.optimization import MeshOptimizationEngine
            self._optimization = MeshOptimizationEngine(self)
        return self._optimization

    @property
    def terrain(self):
        if self._terrain is None:
            from engines.terrain import TerrainEngine
            self._terrain = TerrainEngine(self)
        return self._terrain

    @property
    def animation(self):
        if self._animation is None:
            from engines.animation import AnimationEngine
            self._animation = AnimationEngine(self)
        return self._animation

    @property
    def rigging(self):
        if self._rigging is None:
            from engines.animation import RiggingEngine
            self._rigging = RiggingEngine(self)
        return self._rigging

    @property
    def procedural_animation(self):
        if self._procedural_animation is None:
            from engines.animation import ProceduralAnimation
            self._procedural_animation = ProceduralAnimation(self)
        return self._procedural_animation

    @property
    def animation_preview(self):
        if self._animation_preview is None:
            from engines.animation import AnimationPreview
            self._animation_preview = AnimationPreview(self)
        return self._animation_preview

    @property
    def animation_baking(self):
        if self._animation_baking is None:
            from engines.animation import AnimationBaking
            self._animation_baking = AnimationBaking(self)
        return self._animation_baking

    @property
    def animation_retargeting(self):
        if self._animation_retargeting is None:
            from engines.animation import RetargetingEngine
            self._animation_retargeting = RetargetingEngine(self)
        return self._animation_retargeting

    @property
    def blender_intelligence(self):
        if self._blender_intelligence is None:
            from blender.operations.intelligence import BlenderIntelligence

            self._blender_intelligence = BlenderIntelligence(self)
        return self._blender_intelligence

    @property
    def blender_controller(self):
        if self._blender_controller is None:
            from blender.controller.manager import BlenderController

            self._blender_controller = BlenderController(self)
        return self._blender_controller

    @property
    def unreal_exporter(self):
        if self._unreal_exporter is None:
            from exports.unreal_exporter import UnrealExporter

            self._unreal_exporter = UnrealExporter(self)
        return self._unreal_exporter

    @property
    def library(self):
        if self._library is None:
            from model_library.library_manager import ModelLibraryManager

            self._library = ModelLibraryManager(self)
        return self._library

    @property
    def storage(self):
        if self._storage is None:
            from storage.recovery_manager import StorageAndRecoveryManager

            self._storage = StorageAndRecoveryManager(self)
        return self._storage

    def diagnostics(self) -> Dict[str, Any]:
        report = run_system_diagnostics(self.config, self.hardware, self.models)
        report["modules"] = {
            "understanding": self._understanding is not None,
            "image_to_3d": self._image_to_3d is not None,
            "text_to_3d": self._text_to_3d is not None,
            "geometry": self._geometry is not None,
            "texture": self._texture is not None,
            "optimization": self._optimization is not None,
            "terrain": self._terrain is not None,
            "animation": self._animation is not None,
            "rigging": self._rigging is not None,
            "blender_intelligence": self._blender_intelligence is not None,
            "blender_controller": self._blender_controller is not None,
            "unreal_exporter": self._unreal_exporter is not None,
            "library": self._library is not None,
            "storage": self._storage is not None,
        }
        return report

    def _inspect_mesh_bundle(self, mesh_path: Optional[str]) -> Dict[str, Any]:
        if not mesh_path or not Path(mesh_path).is_file():
            return {"mesh_path": mesh_path, "geometry": None, "ue_readiness": "No mesh loaded"}
        stats = self.geometry.inspect(mesh_path)
        extents = stats.get("extents_m") or [0.0, 0.0, 0.0]
        max_dim = max(extents) if extents else 0.0
        ue_notes = []
        if not stats.get("has_uvs"):
            ue_notes.append("Missing UVs (run Repair & Unwrap UVs)")
        if max_dim < 0.05:
            ue_notes.append("Small scale (<5cm) — enable 100x cm scaling for UE 5.8")
        if stats.get("triangles", 0) > int(self.config.get("unreal.max_recommended_triangles", 250000)):
            ue_notes.append("Exceeds 250k budget — enable Nanite or decimate")
        if not ue_notes:
            ue_notes.append("Ready for Blender 5.1 / Unreal Engine 5.8 export (100x scale recommended)")
        return {"mesh_path": str(mesh_path), "geometry": stats, "ue_readiness": "; ".join(ue_notes)}

    def execute_command(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        mesh_path: Optional[str] = None,
        allow_procedural_fallback: bool = True,
        execute_blender: bool = False,
        confirm_destructive: bool = False,
    ) -> Dict[str, Any]:
        """High-level co-pilot entry point routing requests and chaining multi-stage 3D workflows."""
        plan = self.understanding.analyze(prompt=prompt, image_path=image_path, mesh_path=mesh_path)
        self.logs.record_event("intelligence", "plan", "ok", {"task_type": plan["task_type"], "model": plan["selected_model"]})

        task_type = plan["task_type"]
        secondary = list(plan.get("secondary_tasks") or [])
        params = plan.get("parameters") or {}
        resolved_image = plan["resolved_inputs"].get("image_path")
        resolved_mesh = plan["resolved_inputs"].get("mesh_path")
        result: Dict[str, Any] = {"plan": plan}
        current_mesh = resolved_mesh

        if task_type == "image_to_3d" and resolved_image:
            gen = self.image_to_3d.generate(
                image_path=resolved_image,
                steps=params.get("steps", 25),
                guidance=params.get("guidance", 5.0),
                octree_resolution=params.get("octree_resolution", 256),
            )
            result["generation"] = gen
            current_mesh = gen.get("glb_path") or gen.get("mesh_path")
        elif task_type == "text_to_3d":
            gen = self.text_to_3d.generate(
                prompt=prompt,
                style=params.get("style"),
                dimensions=params.get("dimensions"),
                steps=params.get("steps"),
                octree_resolution=params.get("octree_resolution"),
                allow_procedural_fallback=allow_procedural_fallback,
            )
            result["generation"] = gen
            current_mesh = gen.get("glb_path") or gen.get("mesh_path")
        elif task_type == "geometry_process" and resolved_mesh:
            wants_opt = bool(params.get("wants_optimization") or params.get("target_faces"))
            proc = self.geometry.process(
                mesh_path=resolved_mesh,
                optimize=wants_opt if wants_opt else True,
                target_faces=params.get("target_faces"),
            )
            result["geometry"] = proc
            current_mesh = proc.get("mesh_path")
        elif task_type == "material_texture" and resolved_mesh:
            tex = self.texture.apply_material(
                mesh_path=resolved_mesh,
                prompt=prompt,
                preset=params.get("material_preset"),
                image_path=resolved_image,
                resolution=params.get("texture_resolution"),
                bake_mesh_maps=True,
            )
            result["texture"] = tex
            current_mesh = tex.get("glb_path") or tex.get("mesh_path")
        elif task_type == "blender_operation":
            task_plan = self.blender_intelligence.plan(
                prompt=prompt,
                asset_path=resolved_mesh,
                confirm_destructive=confirm_destructive,
            )
            ops = self.blender_intelligence._task_plan_to_response(prompt, task_plan)
            result["blender_plan"] = ops
            if task_plan.needs_clarification:
                result["clarification_required"] = True
                result["clarification_question"] = task_plan.clarification_question
            elif execute_blender:
                result["blender_execution"] = self.blender_controller.execute_plan(
                    task_plan,
                    context=self.blender_intelligence.context,
                    confirm_destructive=confirm_destructive,
                    local_mesh_path=resolved_mesh,
                )
        elif task_type == "unreal_export" and resolved_mesh:
            result["unreal_export"] = self.unreal_exporter.prepare_asset(
                mesh_path=resolved_mesh,
                asset_name=params.get("asset_name"),
            )
        elif task_type == "inspect_asset":
            result["inspection"] = self._inspect_mesh_bundle(resolved_mesh)
        elif task_type == "assistant_advice":
            result["advisory"] = True
        else:
            result["note"] = "Analyzed request; provide a prompt description, upload an image, or generate a base mesh first."

        # Chain secondary stages requested in compound instructions (e.g. create -> apply/bake material -> rig/animate -> export Unreal)
        for sec in secondary:
            if not current_mesh or not Path(str(current_mesh)).is_file():
                break
            if sec == "geometry_process" and "geometry" not in result:
                proc = self.geometry.process(
                    mesh_path=current_mesh,
                    optimize=bool(params.get("wants_optimization") or params.get("target_faces")),
                    target_faces=params.get("target_faces"),
                )
                result["geometry"] = proc
                current_mesh = proc.get("mesh_path")
            elif sec == "material_texture" and "texture" not in result:
                tex = self.texture.apply_material(
                    mesh_path=current_mesh,
                    prompt=prompt,
                    preset=params.get("material_preset"),
                    resolution=params.get("texture_resolution"),
                    bake_mesh_maps=True,
                )
                result["texture"] = tex
                current_mesh = tex.get("glb_path") or tex.get("mesh_path")
            elif sec == "blender_operation" and "blender_plan" not in result:
                bl_prompt = f"Open Blender and import this model, {prompt}"
                bl_plan_obj = self.blender_intelligence.plan(
                    prompt=bl_prompt,
                    asset_path=current_mesh,
                    confirm_destructive=confirm_destructive,
                )
                bl_ops = self.blender_intelligence._task_plan_to_response(bl_prompt, bl_plan_obj)
                result["blender_plan"] = bl_ops
                if execute_blender and not bl_plan_obj.needs_clarification:
                    result["blender_execution"] = self.blender_controller.execute_plan(
                        bl_plan_obj,
                        context=self.blender_intelligence.context,
                        confirm_destructive=confirm_destructive,
                        local_mesh_path=current_mesh,
                    )
            elif sec == "unreal_export" and "unreal_export" not in result:
                ue = self.unreal_exporter.prepare_asset(
                    mesh_path=current_mesh,
                    asset_name=params.get("asset_name"),
                )
                result["unreal_export"] = ue

        if current_mesh and Path(str(current_mesh)).is_file():
            self.understanding.context.active_mesh_path = str(current_mesh)

        assist = self.understanding.assistant.respond(prompt=prompt, plan=plan, result=result)
        result["assistant_reply"] = assist["reply"]
        result["suggestions"] = assist["suggestions"]
        if (prompt or "").strip():
            self.understanding.context.append_chat("user", prompt.strip(), {"task_type": task_type})
            self.understanding.context.append_chat("assistant", assist["reply"], {"mesh_path": current_mesh})

        self.storage.save_checkpoint("last_command", result)
        return result

    def _stage_mesh_input(self, mesh_path: str | Path) -> Path:
        """Copy uploaded meshes into the workspace so later bridge operations can safely access them."""
        src = Path(mesh_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        try:
            return self.files.ensure_safe_path(src)
        except SecurityError:
            return self.files.copy_to_dir(src, self.config.path("assets_dir"))

    def generate_terrain(self, prompt: str = "", config: Optional[Dict[str, Any]] = None,
                         output_dir: Optional[Path | str] = None) -> Dict[str, Any]:
        """Generate and export a complete procedural terrain package."""
        from engines.terrain.engine import TerrainConfig
        out_dir = self.files.ensure_safe_path(
            Path(output_dir) if output_dir else self.config.path("output_dir") / "terrain"
        )
        terrain_config = TerrainConfig(**(config or {}))
        terrain_data = self.terrain.generate_terrain(config=terrain_config, prompt=prompt)
        exports = self.terrain.export_terrain(terrain_data, out_dir)
        result = {
            "engine": "RED_AI_Terrain",
            "output_dir": str(out_dir),
            "terrain": self.terrain.get_terrain_info(terrain_data),
            "exports": exports,
        }
        self.storage.save_checkpoint("last_terrain", result)
        return result

    def optimize_mesh(self, mesh_path: str | Path, target_faces: Optional[int] = None,
                      output_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Run standalone mesh optimization and persist the report."""
        safe_output = self.files.ensure_safe_path(output_path) if output_path is not None else None
        result = self.optimization.optimize(
            mesh_path=mesh_path,
            target_faces=(int(self.config.get("optimization.target_faces", 100000)) if target_faces is None else int(target_faces)),
            output_path=safe_output,
            generate_uvs=True,
        )
        self.understanding.context.active_mesh_path = result["output"]
        self.storage.save_checkpoint("last_optimization", result)
        return result

    def rig_mesh(
        self,
        mesh_path: str | Path,
        preset_name: str = "biped_simple",
        skinning_method: str = "heat_diffusion",
        max_influences: int = 4,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Create a CPU rig template and normalized skinning-weight bundle."""
        src = self._stage_mesh_input(mesh_path)
        safe_name = self.files.sanitize_filename(src.stem, fallback="asset")
        out_dir = self.files.ensure_safe_path(
            Path(output_dir) if output_dir else self.config.path("exports_dir") / "Rigging" / safe_name
        )
        mesh = self.geometry.load_mesh(src)
        skeleton = self.rigging.auto_rig(mesh, preset_name=preset_name)
        weights = self.rigging.compute_skinning_weights(
            mesh, skeleton, method=skinning_method, max_influences=max_influences
        )
        bundle = self.rigging.export_rig_bundle(skeleton, weights, out_dir)
        blender_plan = self.rigging.create_rig_in_blender(skeleton, str(src), armature_name=skeleton.name)
        plan_path = out_dir / "blender_rig_plan.json"
        import json
        plan_path.write_text(json.dumps(blender_plan, indent=2), encoding="utf-8")
        result = {
            "status": "rig_data_created",
            "source_mesh": str(src),
            "preset": preset_name,
            "skinning_method": skinning_method,
            "max_influences": int(max_influences),
            "bundle": bundle,
            "blender_plan": str(plan_path),
            "live_blender_executed": False,
        }
        self.storage.save_checkpoint("last_rig", result)
        return result

    def generate_animation(
        self,
        mesh_path: str | Path,
        preset_name: str = "biped_simple",
        motion_type: str = "walk",
        speed: float = 1.0,
        skinning_method: str = "heat_diffusion",
        max_influences: int = 4,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Generate rig/weights plus a procedural animation clip and Blender execution plan."""
        src = Path(mesh_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        safe_name = self.files.sanitize_filename(src.stem, fallback="asset")
        out_dir = self.files.ensure_safe_path(
            Path(output_dir) if output_dir else self.config.path("exports_dir") / "Animation" / safe_name
        )
        mesh = self.geometry.load_mesh(src)
        skeleton = self.rigging.auto_rig(mesh, preset_name=preset_name)
        weights = self.rigging.compute_skinning_weights(
            mesh, skeleton, method=skinning_method, max_influences=max_influences
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        rig_bundle = self.rigging.export_rig_bundle(skeleton, weights, out_dir / "Rig")

        from engines.animation.procedural import MotionParameters
        clip = self.procedural_animation.generate_locomotion(
            skeleton, motion_type=motion_type, params=MotionParameters(speed=float(speed))
        )
        self.animation.register_skeleton(skeleton)
        clip_id = self.animation.register_clip(clip)
        self.animation.layers = [layer for layer in self.animation.layers if layer.name != "generated_preview"]
        self.animation.create_layer("generated_preview", clip_id, weight=1.0)

        clip_path = out_dir / f"{self.files.sanitize_filename(clip.name, fallback='animation')}.json"
        clip_payload = self.animation_baking.export_for_engine(clip, format="unreal")
        import json
        clip_path.write_text(json.dumps(clip_payload, indent=2), encoding="utf-8")

        self.animation_preview.load_skeleton(skeleton)
        self.animation_preview.load_clip(clip)
        preview_path = out_dir / "animation_preview.json"
        self.animation_preview.export_preview_data(preview_path)

        rig_operations = self.rigging.create_rig_in_blender(
            skeleton, str(src), armature_name=skeleton.name
        )["operations"]
        frame_end = max(9, clip.num_frames())
        blender_motion_presets = {
            "walk": "walk_bounce",
            "run": "walk_bounce",
            "sprint": "walk_bounce",
            "sneak": "idle_breathe",
            "limp": "walk_bounce",
        }
        blender_motion_preset = blender_motion_presets.get(motion_type, "walk_bounce")
        rig_operations.extend([
            {
                "action": "animate_object",
                "params": {
                    "target": skeleton.name,
                    "preset": blender_motion_preset,
                    "frame_start": 1,
                    "frame_end": frame_end,
                    "fps": clip.fps,
                },
            },
            {
                "action": "bake_animation",
                "params": {
                    "target": skeleton.name,
                    "frame_start": 1,
                    "frame_end": frame_end,
                },
            },
        ])
        plan_path = out_dir / "blender_animation_plan.json"
        plan_path.write_text(json.dumps({"operations": rig_operations}, indent=2), encoding="utf-8")

        result = {
            "status": "animation_data_created",
            "source_mesh": str(src),
            "preset": preset_name,
            "motion_type": motion_type,
            "blender_motion_preset": blender_motion_preset,
            "speed": float(speed),
            "rig_bundle": rig_bundle,
            "animation_clip": str(clip_path),
            "preview_data": str(preview_path),
            "blender_plan": str(plan_path),
            "duration_seconds": float(clip.duration),
            "fps": int(clip.fps),
            "frames": int(clip.num_frames()),
            "live_blender_executed": False,
        }
        self.storage.save_checkpoint("last_animation", result)
        return result

    def run_asset_pipeline(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        mesh_path: Optional[str] = None,
        allow_procedural_fallback: bool = True,
        apply_material: bool = True,
        optimize_mesh: bool = True,
        target_faces: Optional[int] = None,
        prepare_unreal: bool = True,
        texture_resolution: int = 512,
        steps: int = 25,
    ) -> Dict[str, Any]:
        """Run the complete asset path: generation/import -> repair/UV -> PBR -> optimization -> UE bundle."""
        stages: Dict[str, Any] = {}
        current = Path(mesh_path).expanduser() if mesh_path else None

        if current is None:
            if image_path:
                generation = self.image_to_3d.generate(
                    image_path=image_path,
                    steps=steps,
                    process_geometry=False,
                    project_colors=False,
                )
            elif prompt.strip():
                generation = self.text_to_3d.generate(
                    prompt=prompt,
                    steps=steps,
                    allow_procedural_fallback=allow_procedural_fallback,
                    project_colors=False,
                )
            else:
                raise ValueError("Provide a prompt, image_path, or existing mesh_path.")
            stages["generation"] = generation
            current = Path(generation.get("glb_path") or generation.get("mesh_path") or "")
        if not current.is_file():
            raise FileNotFoundError(f"Pipeline source mesh was not created: {current}")

        geometry = self.geometry.process(
            mesh_path=current,
            optimize=False,
            generate_uvs=True,
            export_formats=["glb"],
        )
        stages["geometry"] = geometry
        current = Path(geometry["mesh_path"])

        if apply_material:
            texture = self.texture.apply_material(
                mesh_path=current,
                prompt=prompt,
                image_path=image_path,
                resolution=texture_resolution,
                prefer_hunyuan_paint=False,
                project_image_colors=False,
                use_blender_bridge=False,
                bake_mesh_maps=True,
            )
            stages["texture"] = texture
            current = Path(texture.get("glb_path") or texture.get("mesh_path") or current)

        if optimize_mesh:
            optimization = self.optimization.optimize(
                mesh_path=current,
                target_faces=(int(self.config.get("optimization.target_faces", 100000)) if target_faces is None else int(target_faces)),
                generate_uvs=True,
            )
            stages["optimization"] = optimization
            current = Path(optimization["output"])

        if prepare_unreal:
            ue = self.unreal_exporter.prepare_asset(
                mesh_path=current,
                asset_name=Path(current).stem,
                apply_pbr_if_untextured=not apply_material,
            )
            stages["unreal_export"] = ue

        result = {
            "status": "pipeline_artifacts_created",
            "source_mesh": str(mesh_path) if mesh_path else None,
            "final_mesh": str(current),
            "stages": stages,
        }
        self.understanding.context.active_mesh_path = str(current)
        self.storage.save_checkpoint("last_asset_pipeline", result)
        return result

    def shutdown(self) -> None:
        self.models.unload_all()
        self.tasks.shutdown()
        if self._blender_controller is not None:
            self._blender_controller.disconnect()
        self.logs.record_event("core", "shutdown", "ok")


_DEFAULT_CORE: Optional[RedAICore] = None


def get_core(config_path: Optional[Path | str] = None, reset: bool = False) -> RedAICore:
    global _DEFAULT_CORE
    if _DEFAULT_CORE is None or reset:
        _DEFAULT_CORE = RedAICore(config_path=config_path)
    return _DEFAULT_CORE
