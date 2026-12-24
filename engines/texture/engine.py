"""Stage 6: Material & Texture Engine with staged Hunyuan3D-Paint + PBR fallback + Blender bridge integration."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from core.exceptions import GenerationError, GPUConstraintError
from core.task_manager import TaskManager

from engines.texture.pbr_generator import (
    MATERIAL_PRESETS,
    bake_mesh_uv_guides,
    generate_pbr_texture_maps,
    pack_pbr_glb,
    project_image_to_glb,
    resolve_preset_name,
)

log = logging.getLogger("red_ai.texture")


class MaterialTextureEngine:
    """Applies Hunyuan3D-Paint multiview PBR (when feasible) or UV-aware procedural PBR maps.
    Also integrates with Blender 5.1 bridge for real-texturing workflow."""

    def __init__(self, core: Any):
        self.core = core
        self.task_manager = core.tasks

    def hunyuan_paint_status(self) -> Dict[str, Any]:
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_dir = repo / "hy3dpaint"
        custom_rasterizer = importlib.util.find_spec("custom_rasterizer") is not None
        mesh_inpaint = importlib.util.find_spec("mesh_inpaint_processor") is not None
        gpu = self.core.hardware.gpu_status()
        free_vram = float(gpu.get("free_vram_gb", 0.0))
        min_vram = float(self.core.config.get("gpu.min_paint_vram_gb", 15.5))

        reasons = []
        if not paint_dir.is_dir():
            reasons.append(f"Hunyuan3D-Paint source missing at {paint_dir}")
        if not ds["paint_dir"].is_dir():
            reasons.append(f"Paint weights directory missing in dataset ({ds['paint_dir']})")
        if not custom_rasterizer:
            reasons.append("Compiled CUDA extension 'custom_rasterizer' is not installed")
        if not mesh_inpaint:
            reasons.append("Compiled C++ extension 'mesh_inpaint_processor' is not installed")
        if not gpu.get("cuda_available"):
            reasons.append("CUDA GPU unavailable")
        elif free_vram < min_vram:
            reasons.append(f"Free VRAM ({free_vram:.2f} GB) below recommended {min_vram:.1f} GB for Hunyuan3D-Paint")

        return {
            "available": len(reasons) == 0,
            "paint_source_exists": paint_dir.is_dir(),
            "paint_weights_exists": ds["paint_dir"].is_dir(),
            "custom_rasterizer_installed": custom_rasterizer,
            "mesh_inpaint_processor_installed": mesh_inpaint,
            "free_vram_gb": free_vram,
            "min_vram_gb": min_vram,
            "blocking_reasons": reasons,
        }

    def _run_hunyuan_paint(self, mesh_path: Path, image_path: Path, output_glb: Path) -> Dict[str, Any]:
        # Unload all previously loaded GPU models (e.g. shape DiT) before loading Paint on limited VRAM
        self.core.models.unload_all()
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_root = repo / "hy3dpaint"
        for p in (repo, paint_root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        try:
            from torchvision_fix import apply_fix

            apply_fix()
        except Exception:
            pass

        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
        conf.multiview_pretrained_path = str(ds["dataset_root"])
        conf.multiview_cfg_path = str(paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = str(paint_root / "hunyuanpaintpbr")

        pipeline = Hunyuan3DPaintPipeline(conf)
        try:
            out_obj = output_glb.with_suffix(".obj")
            pipeline(mesh_path=str(mesh_path), image_path=str(image_path), output_mesh_path=str(out_obj), save_glb=True)
            final_glb = out_obj.with_suffix(".glb")
            if final_glb != output_glb and final_glb.is_file():
                final_glb.replace(output_glb)
        finally:
            del pipeline
            self.core.models.clear_cuda_cache()

        return {
            "engine": "Hunyuan3D-Paint",
            "mesh_path": str(output_glb),
            "paint_used": True,
        }

    def list_presets(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                "base_rgb": list(p.base_rgb),
                "roughness": p.roughness_base,
                "metallic": p.metallic_base,
                "pattern": p.pattern,
            }
            for name, p in MATERIAL_PRESETS.items()
        }

    # ── Blender bridge integration ──

    def _get_blender_controller(self):
        """Lazily get the Blender controller, initializing task manager if needed."""
        if not hasattr(self, "_blender_controller") or self._blender_controller is None:
            from core import get_core
            from blender.controller.manager import BlenderController
            self._blender_controller = BlenderController(get_core())
        return self._blender_controller

    def _validate_and_submit_texture_op(self, op: Dict[str, Any]) -> Any:
        """Validate and submit a Blender texture operation via the bridge."""
        # Input validation
        if not isinstance(op, dict):
            raise GenerationError("Texture operation must be a dictionary.", code="INVALID_TEXTURE_OP")

        action = str(op.get("action", "")).strip()
        if not action:
            raise GenerationError("Texture operation requires an 'action'.", code="MISSING_ACTION")

        params = dict(op.get("params") or {})

        # Special handling for known actions
        if action == "create_pbr_material":
            # Validate PBR material params
            if "roughness" in params:
                r = float(params["roughness"])
                if not (0.0 <= r <= 1.0):
                    raise GenerationError("Material roughness must be between 0.0 and 1.0.", code="INVALID_PARAM")
                params["roughness"] = r
            if "metallic" in params:
                m = float(params["metallic"])
                if not (0.0 <= m <= 1.0):
                    raise GenerationError("Material metallic must be between 0.0 and 1.0.", code="INVALID_PARAM")
                params["metallic"] = m
            if "emission_strength" in params:
                params["emission_strength"] = max(0.0, min(50.0, float(params["emission_strength"])))

        elif action == "unwrap_uvs":
            mode = str(params.get("mode", "smart_project")).lower()
            if mode not in ("smart_project", "cube_project", "lightmap_pack"):
                raise GenerationError(f"Unsupported UV unwrap mode '{mode}'.", code="INVALID_UV_MODE")
            params["mode"] = mode

        elif action == "bake_textures":
            raw_dir = params.get("output_dir")
            if not raw_dir:
                raise GenerationError("bake_textures requires 'output_dir'.", code="MISSING_FILEPATH")
            from pathlib import Path as _P
            out_dir = _P(str(raw_dir)).resolve()
            allowed_roots = [
                self.core.config.path("workspace"),
                self.core.config.path("exports_dir"),
                self.core.config.path("output_dir"),
            ]
            import core.validation.schema as _sv
            if not any(_sv._is_within(_P(out_dir), _P(r)) for r in allowed_roots):
                raise GenerationError(f"Bake output directory outside allowed roots: {out_dir}", code="PATH_TRAVERSAL_BLOCKED")
            raw_types = params.get("bake_types") or ["AO", "NORMAL"]
            clean_types = [str(t).upper() for t in raw_types if str(t).upper() in ("AO", "NORMAL", "ROUGHNESS", "DIFFUSE", "EMIT", "COMBINED")]
            if not clean_types:
                raise GenerationError("No valid bake types supplied (AO, NORMAL, ROUGHNESS, DIFFUSE, EMIT, COMBINED).", code="INVALID_BAKE_TYPE")
            params["output_dir"] = str(out_dir)
            params["bake_types"] = clean_types
            params["resolution"] = max(128, min(2048, int(params.get("resolution", 1024))))
            params["samples"] = max(4, min(256, int(params.get("samples", 32))))
            params["margin"] = max(1, min(64, int(params.get("margin", 8))))
            params["wire_material"] = bool(params.get("wire_material", True))

        elif action == "create_pbr_material":
            if "roughness" in params:
                r = float(params["roughness"])
                if not (0.0 <= r <= 1.0):
                    raise GenerationError("Material roughness must be between 0.0 and 1.0.", code="INVALID_PARAM")
                    params["roughness"] = r
            if "metallic" in params:
                m = float(params["metallic"])
                if not (0.0 <= m <= 1.0):
                    raise GenerationError("Material metallic must be between 0.0 and 1.0.", code="INVALID_PARAM")
                    params["metallic"] = m
            if "emission_strength" in params:
                params["emission_strength"] = max(0.0, min(50.0, float(params["emission_strength"])))

        # Submit via Blender bridge
        try:
            ctrl = self._get_blender_controller()
            return ctrl.execute_operation(op, confirm_destructive=False)
        except Exception as exc:
            log.warning("Blender bridge texture op failed (%s); falling back to procedural PBR.", exc)
            raise GenerationError(f"Blender bridge texture operation failed: {exc}", code="BLENDER_TEXTURE_FAILED") from exc

    # ── High-level texture workflow methods ──

    def apply_material(
        self,
        mesh_path: Path | str,
        prompt: str = "",
        preset: Optional[str] = None,
        image_path: Optional[Path | str] = None,
        output_path: Optional[Path | str] = None,
        resolution: Optional[int] = None,
        prefer_hunyuan_paint: Optional[bool] = None,
        project_image_colors: bool = False,
        use_blender_bridge: bool = True,
        bake_mesh_maps: bool = True,
    ) -> Dict[str, Any]:
        """Apply PBR textures using optional Hunyuan Paint, then a reliable CPU fallback."""
        src = Path(mesh_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        use_paint = (
            bool(self.core.config.get("texture.prefer_hunyuan_paint", False))
            if prefer_hunyuan_paint is None else bool(prefer_hunyuan_paint)
        )
        out_glb = Path(output_path) if output_path else (
            self.core.config.path("exports_dir") / f"{src.stem}_textured.glb"
        )
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        paint_status = self.hunyuan_paint_status()

        # Live Blender is optional. Do not block the CPU path if it is absent.
        if use_blender_bridge:
            try:
                ctrl = self._get_blender_controller()
                if ctrl.client.ping(connect_timeout=0.5) is not None:
                    result = self._validate_and_submit_texture_op({
                        "action": "create_pbr_material",
                        "params": {
                            "mesh_path": str(src),
                            "preset": preset or "brushed_steel",
                            "project_image_colors": bool(project_image_colors),
                        },
                    })
                    if isinstance(result, dict) and result.get("mesh_path") and Path(result["mesh_path"]).is_file():
                        result.update({"engine": "Blender_BRIDGE_PBR", "paint_used": False})
                        return result
            except Exception as exc:
                log.info("Blender PBR bridge unavailable; using CPU PBR: %s", exc)

        if use_paint and image_path and Path(image_path).is_file() and paint_status["available"]:
            try:
                result = self._run_hunyuan_paint(src, Path(image_path), out_glb)
                result["paint_status"] = paint_status
                self.core.understanding.context.active_mesh_path = str(out_glb)
                return result
            except Exception as exc:
                log.warning("Hunyuan3D-Paint failed; falling back to CPU PBR: %s", exc)
                paint_status["runtime_error"] = f"{type(exc).__name__}: {exc}"

        try:
            from engines.texture.pbr_generator import (
                generate_pbr_texture_maps,
                pack_pbr_glb,
                project_image_to_glb,
            )
            mesh = self.core.geometry.load_mesh(src)
            if getattr(getattr(mesh, "visual", None), "uv", None) is None:
                mesh = self.core.geometry.generate_uvs(mesh)
            preset_name = resolve_preset_name(prompt=prompt, explicit_preset=preset)
            texture_dir = out_glb.parent / f"{out_glb.stem}_textures"
            baked_guides = None
            if bake_mesh_maps:
                try:
                    baked = self.core.geometry.bake_vertex_ao_and_curvature(mesh)
                    baked_guides = bake_mesh_uv_guides(
                        mesh, baked["vertex_ao"], baked["vertex_curvature"],
                        resolution=max(128, min(2048, int(resolution or 512))),
                    )
                except Exception as exc:
                    log.info("Optional mesh AO/curvature guide bake skipped: %s", exc)
            generated = generate_pbr_texture_maps(
                preset_name=preset_name,
                output_dir=texture_dir,
                resolution=int(resolution or self.core.config.get("texture.default_texture_resolution", 512)),
                prompt=prompt,
                baked_guides=baked_guides,
            )
            if project_image_colors and image_path and Path(image_path).is_file():
                final_path = project_image_to_glb(
                    mesh=mesh,
                    image_path=image_path,
                    output_glb=out_glb,
                    material_name=f"M_{preset_name}_Projected",
                )
                color_mode = "reference_image_projection"
            else:
                final_path = pack_pbr_glb(
                    mesh=mesh,
                    maps=generated["maps"],
                    output_glb=out_glb,
                    material_name=f"M_{preset_name}",
                )
                color_mode = "procedural_pbr"
            self.core.understanding.context.active_mesh_path = str(final_path)
            return {
                "engine": "RED_AI_PBR_Engine",
                "paint_used": False,
                "paint_status": paint_status,
                "baked_ao_curvature": baked_guides is not None,
                "preset": preset_name,
                "color_mode": color_mode,
                "texture_maps": generated["maps"],
                "texture_resolution": generated["resolution"],
                "mesh_path": str(final_path),
                "glb_path": str(final_path),
                "size_bytes": final_path.stat().st_size,
            }
        except Exception as exc:
            log.exception("Procedural PBR generation failed")
            raise GenerationError(
                f"Procedural PBR generation failed: {type(exc).__name__}: {exc}",
                code="PROCEDURAL_PBR_FAILED",
            ) from exc

    def bake_textures(
        self,
        mesh_path: Path | str,
        resolution: int = 1024,
        preset: Optional[str] = None,
        prompt: str = "",
        use_blender_bridge: bool = True,
        output_dir: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Bake available PBR maps; use Blender Cycles when connected, CPU PBR otherwise."""
        src = Path(mesh_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        out_dir = Path(output_dir) if output_dir else (
            self.core.config.path("exports_dir") / f"{src.stem}_baked"
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        if use_blender_bridge:
            try:
                ctrl = self._get_blender_controller()
                if ctrl.client.ping(connect_timeout=0.5) is not None:
                    result = self._validate_and_submit_texture_op({
                        "action": "bake_textures",
                        "params": {
                            "output_dir": str(out_dir),
                            "bake_types": ["AO", "NORMAL", "ROUGHNESS", "COMBINED"],
                            "resolution": max(256, min(2048, int(resolution))),
                            "samples": 32,
                            "margin": 8,
                        },
                    })
                    if isinstance(result, dict):
                        result["engine"] = "Blender_Cycles_Baker"
                        return result
            except Exception as exc:
                log.info("Blender Cycles bake unavailable; using CPU PBR maps: %s", exc)

        result = self.apply_material(
            mesh_path=src,
            prompt=prompt,
            preset=preset,
            output_path=out_dir / f"{src.stem}_baked.glb",
            resolution=resolution,
            prefer_hunyuan_paint=False,
            bake_mesh_maps=True,
            use_blender_bridge=False,
        )
        result["engine"] = "RED_AI_CPU_PBR_Baker"
        return result

    def export_textured_glb(
        self,
        mesh_path: Path | str,
        prompt: str = "",
        preset: Optional[str] = None,
        image_path: Optional[Path | str] = None,
        output_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Full workflow: mesh → (optional bridge) → material → export textured GLB."""
        out_glb = Path(output_path) if output_path else (self.core.config.path("exports_dir") / f"{Path(mesh_path).stem}_textured.glb")

        # Try bridge-based full workflow first
        if self._blender_controller is not None:
            try:
                # 1. Create PBR material via bridge
                mat_op = {
                    "action": "create_pbr_material",
                    "params": {
                        "preset": preset or "brushed_steel",
                        "project_image_colors": image_path is not None,
                    },
                }
                # Embed mesh_path in params for the bridge
                mat_op["params"]["mesh_path"] = str(mesh_path)
                mat_result = self._validate_and_submit_texture_op(mat_op)

                # 2. Export the resulting textured mesh
                # The bridge may have already written a textured GLB; if not, use procedural fallback
                if Path(mat_result.get("mesh_path", "")).is_file():
                    # Copy/rename to output location
                    out = Path(out_glb)
                    import shutil
                    out.parent.mkdir(parents=True, exist_ok=True)
                    import shutil
                    if Path(mat_result["mesh_path"]).suffix.lower() == ".glb":
                        shutil.copy2(Path(mat_result["mesh_path"]), out)
                    else:
                        # Convert via existing pipeline
                        from core.geometry import GeometryEngine
                        geom = self.core.geometry
                        mesh = geom.load_mesh(Path(mesh_path))
                        # ... [use existing export pipeline]
                        from engines.texture.pbr_generator import pack_pbr_glb as _pack
                        # ... simplified: just return bridge result
                        return mat_result
                # Fall through to procedural if bridge didn't produce GLB
            except Exception as be:
                log.warning("Bridge GLB export failed (%s); falling back.", be)

        # Procedural fallback (existing pipeline)
        try:
            from core.geometry import GeometryEngine
            from engines.texture.pbr_generator import (
                MATERIAL_PRESETS as _MP,
                modulate_preset as _mod,
                generate_pbr_texture_maps as _gen_maps,
                pack_pbr_glb as _pack,
            )
            mesh = self.core.geometry.load_mesh(Path(mesh_path))
            chosen_preset = resolve_preset_name(prompt=prompt, explicit_preset=preset)
            preset = _mod(preset, prompt=prompt) if _mod else _MP.get("brushed_steel")
            tex_dir = Path(out_glb).parent / f"{Path(out_glb).stem}_textures"
            tex_dir.mkdir(parents=True, exist_ok=True)
            baked_guides = None
            try:
                baked = self.core.geometry.bake_vertex_ao_and_curvature(mesh)
                baked_guides = bake_mesh_uv_guides(mesh, baked["vertex_ao"], baked["vertex_curvature"], resolution=512)
            except Exception:
                log.debug("AO/curvature bake skipped in export.")
            generated_maps = _gen_maps(
                chosen_preset,
                tex_dir,
                resolution=512,
                prompt=prompt,
                baked_guides=baked_guides,
            )
            out_glb = _pack.pack_pbr_glb(
                mesh=mesh,
                maps=generated_maps["maps"],
                output_glb=out_glb,
                material_name=f"M_{chosen_preset}",
            )
            self.core.understanding.context.active_mesh_path = str(out_glb)
            return {
                "engine": "RED_AI_PBR_Engine",
                "paint_used": False,
                "baked_ao_curvature": baked_guides is not None,
                "preset": chosen_preset,
                "texture_maps": generated_maps["maps"],
                "texture_resolution": 512,
                "mesh_path": str(out_glb),
                "glb_path": str(out_glb),
                "size_bytes": out_glb.stat().st_size,
            }
        except Exception as exc:
            log.error("Full textured GLB export failed: %s", exc)
            raise GenerationError(f"Textured GLB export failed: {exc}", code="TEXTURE_GLB_FAILED") from exc