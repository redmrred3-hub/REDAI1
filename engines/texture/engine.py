"""Stage 6: Material & Texture Engine with staged Hunyuan3D-Paint + PBR fallback + Blender bridge integration."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

from core.exceptions import GenerationError, GPUConstraintError
from core.performance import performance_summary, record_performance, reset_gpu_peak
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


def _unique_asset_path(parent: Path, stem: str, suffix: str, sidecar_suffixes: tuple[str, ...] = ()) -> Path:
    """Choose a fresh output path while preserving any earlier mesh/texture bundle."""
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate_stem = stem if index == 1 else f"{stem}_{index}"
        candidate = parent / f"{candidate_stem}{suffix}"
        sidecars = [parent / f"{candidate_stem}{item}" for item in sidecar_suffixes]
        if not candidate.exists() and not any(path.exists() for path in sidecars):
            return candidate
        index += 1


def _unique_directory(parent: Path, stem: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        name = stem if index == 1 else f"{stem}_{index}"
        candidate = parent / name
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            index += 1


class MaterialTextureEngine:
    """Applies Hunyuan3D-Paint multiview PBR (when feasible) or UV-aware procedural PBR maps.
    Also integrates with Blender 5.1 bridge for real-texturing workflow."""

    def __init__(self, core: Any):
        self.core = core
        self.task_manager = core.tasks
        self._register_paint_model()

    PAINT_MODEL_NAME = "hunyuan3d_paint"

    def _register_paint_model(self) -> None:
        """Register Hunyuan3D-Paint as a managed model so it is built once and staged like the shape DiT."""
        min_vram = float(self.core.config.get("gpu.min_paint_vram_gb", 15.5))
        self.core.models.register(
            name=self.PAINT_MODEL_NAME,
            stage="texture",
            loader=self._build_paint_pipeline,
            unloader=self._drop_paint_pipeline,
            min_vram_gb=min_vram,
            metadata={"backbone": "Hunyuan3D-Paint"},
        )

    def _build_paint_pipeline(self) -> Any:
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_root = repo / "hy3dpaint"
        for p in (repo, paint_root):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        # Keep imports, configuration and construction inside the load so
        # extension imports and constructors that allocate CUDA state are
        # covered by the caller's failure cleanup.
        try:
            from torchvision_fix import apply_fix

            apply_fix()
        except Exception:
            pass

        from hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        max_views = max(2, min(16, int(self.core.config.get("texture.paint_max_num_view", 6))))
        resolution = max(128, min(1024, int(self.core.config.get("texture.paint_resolution", 512))))
        conf = Hunyuan3DPaintConfig(max_num_view=max_views, resolution=resolution)
        conf.multiview_pretrained_path = str(ds["dataset_root"])
        conf.multiview_cfg_path = str(paint_root / "cfgs" / "hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = str(paint_root / "hunyuanpaintpbr")
        return Hunyuan3DPaintPipeline(conf)

    @staticmethod
    def _drop_paint_pipeline(pipeline: Any) -> None:
        del pipeline

    def hunyuan_paint_status(self) -> Dict[str, Any]:
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        paint_dir = repo / "hy3dpaint"
        custom_rasterizer = importlib.util.find_spec("custom_rasterizer") is not None
        mesh_inpaint = importlib.util.find_spec("mesh_inpaint_processor") is not None
        gpu = self.core.hardware.gpu_status()
        free_vram = float(gpu.get("free_vram_gb", 0.0))
        total_vram = float(gpu.get("total_vram_gb", free_vram) or free_vram)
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
        elif total_vram > 0 and total_vram < min_vram:
            reasons.append(
                f"GPU total VRAM ({total_vram:.2f} GB) is below the {min_vram:.1f} GB Hunyuan3D-Paint needs "
                "(a Kaggle T4 exposes about 14.56 GB usable); procedural PBR fallback will be used"
            )
        elif free_vram < min_vram:
            reasons.append(f"Free VRAM ({free_vram:.2f} GB) below recommended {min_vram:.1f} GB for Hunyuan3D-Paint")

        return {
            "available": len(reasons) == 0,
            "paint_source_exists": paint_dir.is_dir(),
            "paint_weights_exists": ds["paint_dir"].is_dir(),
            "custom_rasterizer_installed": custom_rasterizer,
            "mesh_inpaint_processor_installed": mesh_inpaint,
            "free_vram_gb": free_vram,
            "total_vram_gb": total_vram,
            "min_vram_gb": min_vram,
            "blocking_reasons": reasons,
        }

    def _assert_paint_vram_ok(self) -> None:
        """Refuse to launch Hunyuan3D-Paint when VRAM cannot hold it (e.g. Kaggle T4 ~14.56 GB)."""
        gpu = self.core.hardware.gpu_status()
        if not gpu.get("cuda_available"):
            return
        free_vram = float(gpu.get("free_vram_gb", 0.0))
        total_vram = float(gpu.get("total_vram_gb", free_vram) or free_vram)
        min_vram = float(self.core.config.get("gpu.min_paint_vram_gb", 15.5))
        if total_vram < min_vram or free_vram < min_vram:
            raise GPUConstraintError(
                f"Hunyuan3D-Paint needs about {min_vram:.1f} GB free VRAM; this GPU reports "
                f"{total_vram:.2f} GB total / {free_vram:.2f} GB free. Use the procedural PBR fallback instead.",
                code="PAINT_INSUFFICIENT_VRAM",
                recoverable=True,
            )

    def _run_hunyuan_paint(self, mesh_path: Path, image_path: Path, output_glb: Path) -> Dict[str, Any]:
        self._assert_paint_vram_ok()
        with self.core.models.exclusive():
            # The managed model manager stages the GPU: other pipelines are
            # unloaded when VRAM needs them gone, and a warm Paint pipeline is
            # reused on repeated material requests.
            try:
                pipeline = self.core.models.acquire(self.PAINT_MODEL_NAME, require_cuda=False)
            except Exception:
                self.core.models.clear_cuda_cache()
                raise
            try:
                out_obj = output_glb.with_suffix(".obj")
                pipeline(mesh_path=str(mesh_path), image_path=str(image_path), output_mesh_path=str(out_obj), save_glb=True)
                final_glb = out_obj.with_suffix(".glb")
                if final_glb != output_glb and final_glb.is_file():
                    final_glb.replace(output_glb)
                if not output_glb.is_file() or output_glb.stat().st_size <= 0:
                    raise RuntimeError("Hunyuan3D-Paint completed without producing a non-empty GLB output.")
            finally:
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
        """Use the controller owned by this core instance."""
        return self.core.blender_controller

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

        # Submit via Blender bridge
        try:
            ctrl = self._get_blender_controller()
            return ctrl.execute_operation(op, confirm_destructive=False)
        except Exception as exc:
            log.warning("Blender bridge texture op failed (%s); falling back to procedural PBR.", exc)
            raise GenerationError(f"Blender bridge texture operation failed: {exc}", code="BLENDER_TEXTURE_FAILED") from exc

    # ── High-level texture workflow methods ──

    def _load_dataset_material_maps(
        self, preset_name: str, output_dir: Path, resolution: int
    ) -> Dict[str, Any]:
        """Reuse an attached Quixel-style PBR material dataset; never launch Mixer."""
        import os
        import re
        from PIL import Image

        roots = []
        configured = str(self.core.config.get("datasets.materials_root", "") or "").strip()
        env_root = os.environ.get("RED_AI_MATERIALS_DATASET", "").strip()
        for raw in (configured, env_root):
            if raw:
                roots.append(Path(raw).expanduser())
        roots.extend([
            Path("/kaggle/input"),
            self.core.config.path("repo_root") / "assets" / "materials",
            self.core.config.path("repo_root") / "datasets" / "materials",
        ])
        aliases = {
            "military_armor": ("armor", "painted_metal", "painted-metal"),
            "weathered_concrete": ("concrete", "cement", "stone"),
            "oak_wood": ("oak", "wood", "timber"),
            "polished_oak": ("polished_oak", "varnished_wood", "wood"),
            "dark_walnut": ("walnut", "dark_wood", "wood"),
            "brushed_steel": ("steel", "brushed_metal", "metal"),
            "dark_industrial": ("industrial", "dark_metal", "metal"),
            "titanium_scifi": ("titanium", "alloy", "metal"),
            "gold_brass": ("gold", "brass", "metal"),
            "carbon_fiber": ("carbon_fiber", "carbon", "composite"),
            "rusted_iron": ("rust", "rusted_metal", "iron"),
            "matte_plastic": ("plastic", "polymer"),
            "cyber_neon_metal": ("neon_metal", "cyber_metal", "metal"),
        }
        wanted = {re.sub(r"[^a-z0-9]+", "", value.lower()) for value in (preset_name, *aliases.get(preset_name, ()))}
        map_tokens = {
            "albedo": ("albedo", "basecolor", "base_color", "diffuse", "color"),
            "roughness": ("roughness",),
            "metallic": ("metallic", "metalness", "metal"),
            "normal": ("normal",),
            "ao": ("ambientocclusion", "ambient_occlusion", "occlusion", "_ao", "ao"),
            "height": ("displacement", "height", "bump"),
        }
        candidates = []
        for root in roots:
            try:
                if not root.is_dir():
                    continue
                for child in root.iterdir():
                    if not child.is_dir():
                        continue
                    normalized = re.sub(r"[^a-z0-9]+", "", child.name.lower())
                    if any(token in normalized or normalized in token for token in wanted if token):
                        candidates.append(child)
                    # Kaggle datasets often wrap material folders one level down.
                    try:
                        for nested in child.iterdir():
                            if nested.is_dir():
                                nested_name = re.sub(r"[^a-z0-9]+", "", nested.name.lower())
                                if any(token in nested_name or nested_name in token for token in wanted if token):
                                    candidates.append(nested)
                    except OSError:
                        continue
            except OSError:
                continue
        for pack in candidates:
            found = {}
            try:
                files = [p for p in pack.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}]
            except OSError:
                continue
            for map_name, tokens in map_tokens.items():
                matches = [p for p in files if any(token in re.sub(r"[^a-z0-9]+", "", p.stem.lower()) for token in tokens)]
                if matches:
                    found[map_name] = sorted(matches, key=lambda p: (len(p.stem), p.name.lower()))[0]
            if "albedo" not in found:
                continue
            output_dir.mkdir(parents=True, exist_ok=True)
            copied = {}
            for map_name, source in found.items():
                target = output_dir / f"{preset_name}_{map_name}.png"
                with Image.open(source) as image:
                    mode = "RGB" if map_name in {"albedo", "normal"} else "L"
                    image = image.convert(mode)
                    image = image.resize((int(resolution), int(resolution)), Image.Resampling.LANCZOS)
                    image.save(target, format="PNG")
                copied[map_name] = str(target)
            # Build glTF's ORM channel pack from dataset maps plus generated fallbacks.
            if all(name in copied for name in ("ao", "roughness", "metallic")):
                import numpy as np
                channels = []
                for name in ("ao", "roughness", "metallic"):
                    with Image.open(copied[name]) as image:
                        channels.append(np.asarray(image.convert("L"), dtype=np.uint8))
                orm_path = output_dir / f"{preset_name}_orm.png"
                Image.fromarray(np.stack(channels, axis=-1), mode="RGB").save(orm_path)
                copied["orm"] = str(orm_path)
            return {"maps": copied, "material_source": str(pack), "material_source_type": "attached_pbr_dataset"}
        return {"maps": {}, "material_source": None, "material_source_type": "procedural_fallback"}

    def _apply_pbr_maps_in_blender(
        self, source_mesh: Path, output_glb: Path, maps: Dict[str, Any], material_name: str
    ) -> Optional[Dict[str, Any]]:
        """Transfer a mesh and PBR maps to local or remote Blender and retrieve its GLB."""
        import base64
        import uuid

        controller = self._get_blender_controller()
        if controller.client.ping(connect_timeout=1.0) is None:
            if controller.core.config.environment == "kaggle" and controller.detect_blender()["detected"]:
                controller.launch_blender(headless=True, wait_sec=30.0)
            else:
                return None
        allowed_map_names = {"albedo", "roughness", "metallic", "normal", "ao"}
        map_payloads = {}
        total_map_bytes = 0
        for name, raw_path in maps.items():
            if name not in allowed_map_names or not raw_path:
                continue
            map_path = Path(raw_path)
            if map_path.is_file():
                total_map_bytes += map_path.stat().st_size
                if map_path.stat().st_size > 12 * 1024 * 1024 or total_map_bytes > 32 * 1024 * 1024:
                    raise ValueError("PBR maps exceed the remote Blender bridge transfer limit.")
                map_payloads[name] = {
                    "filename": map_path.name,
                    "data_base64": base64.b64encode(map_path.read_bytes()).decode("ascii"),
                }
        if not map_payloads or not source_mesh.is_file():
            return None
        if source_mesh.stat().st_size > 42 * 1024 * 1024:
            raise ValueError("Mesh exceeds remote Blender bridge transfer limit (42 MiB).")

        imported = controller.client.send({
            "action": "import_asset",
            "params": {
                "filename": source_mesh.name,
                "file_data_base64": base64.b64encode(source_mesh.read_bytes()).decode("ascii"),
            },
        }, connect_timeout=controller.connect_timeout)
        if not imported.get("ok"):
            raise RuntimeError(imported.get("error") or "Remote Blender mesh import failed.")
        active_mesh = imported.get("active_mesh")
        if not active_mesh:
            raise RuntimeError("Blender imported the asset but did not find a mesh object.")

        unwrapped = controller.client.send({
            "action": "unwrap_uvs",
            "params": {"object_name": active_mesh, "mode": "smart_project"},
        }, connect_timeout=controller.connect_timeout)
        if not unwrapped.get("ok"):
            raise RuntimeError(unwrapped.get("error") or "Blender UV unwrapping failed.")

        applied = controller.client.send({
            "action": "apply_pbr_textures",
            "params": {
                "object_name": active_mesh,
                "material_name": material_name,
                "maps": map_payloads,
            },
        }, connect_timeout=controller.connect_timeout)
        if not applied.get("ok"):
            raise RuntimeError(applied.get("error") or "Blender PBR material application failed.")

        remote_name = f"RED_AI_{uuid.uuid4().hex[:12]}.glb"
        exported = controller.client.send({
            "action": "export_asset",
            "params": {
                "filepath": remote_name,
                "format": "glb",
                "return_base64": True,
            },
        }, connect_timeout=controller.command_timeout)
        if not exported.get("ok") or not exported.get("file_data_base64"):
            raise RuntimeError(exported.get("error") or "Blender did not return the textured GLB.")
        output_glb.parent.mkdir(parents=True, exist_ok=True)
        output_glb.write_bytes(base64.b64decode(exported["file_data_base64"], validate=True))
        if output_glb.stat().st_size <= 0:
            raise RuntimeError("Blender returned an empty GLB.")
        return {
            "engine": "Blender_5_1_Remote_PBR",
            "mesh_path": str(output_glb),
            "glb_path": str(output_glb),
            "material_name": material_name,
            "texture_maps": {name: str(path) for name, path in maps.items() if name in allowed_map_names},
            "blender_object": active_mesh,
            "blender_executed": True,
            "blender_transfer": "base64_tcp",
            "size_bytes": output_glb.stat().st_size,
        }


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
        out_glb = (
            Path(output_path)
            if output_path
            else _unique_asset_path(
                self.core.config.path("exports_dir"),
                f"{src.stem}_textured",
                ".glb",
                sidecar_suffixes=("_textures",),
            )
        )
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        paint_status = self.hunyuan_paint_status()
        started = time.perf_counter()
        reset_gpu_peak()

        def _with_performance(result: Dict[str, Any]) -> Dict[str, Any]:
            duration = round(time.perf_counter() - started, 2)
            result["duration_sec"] = duration
            result["performance"] = performance_summary(
                duration,
                output={
                    "file": Path(result.get("glb_path") or result.get("mesh_path") or out_glb).name,
                    "texture_resolution": result.get("texture_resolution"),
                    "maps": sorted((result.get("texture_maps") or {}).keys()),
                },
            )
            try:
                record_performance(
                    self.core,
                    "texture",
                    {"duration_sec": duration, "engine": result.get("engine"),
                     "gpu_memory": result["performance"].get("gpu_memory"), "output": result["performance"].get("output")},
                )
            except Exception:
                pass
            return result

        # Blender's current material action creates a material datablock but
        # does not export a textured mesh. Use the complete CPU PBR packer here.
        if use_paint and image_path and Path(image_path).is_file() and paint_status["available"]:
            try:
                result = self._run_hunyuan_paint(src, Path(image_path), out_glb)
                result["paint_status"] = paint_status
                self.core.understanding.context.active_mesh_path = str(out_glb)
                return _with_performance(result)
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
            texture_resolution = max(128, min(2048, int(resolution or self.core.config.get("texture.default_texture_resolution", 512))))
            generated = generate_pbr_texture_maps(
                preset_name=preset_name,
                output_dir=texture_dir,
                resolution=texture_resolution,
                prompt=prompt,
                baked_guides=baked_guides,
            )
            dataset_maps = self._load_dataset_material_maps(preset_name, texture_dir, texture_resolution)
            if dataset_maps["maps"]:
                generated["maps"].update(dataset_maps["maps"])
                # Rebuild the glTF ORM packing from the selected dataset maps
                # and generated fallback channels for any missing map type.
                import numpy as np
                from PIL import Image
                orm_channels = []
                for map_name in ("ao", "roughness", "metallic"):
                    with Image.open(generated["maps"][map_name]) as image:
                        orm_channels.append(np.asarray(image.convert("L"), dtype=np.uint8))
                orm_path = texture_dir / f"{preset_name}_orm.png"
                Image.fromarray(np.stack(orm_channels, axis=-1), mode="RGB").save(orm_path)
                generated["maps"]["orm"] = str(orm_path)
            if project_image_colors and image_path and Path(image_path).is_file():
                final_path = project_image_to_glb(
                    mesh=mesh,
                    image_path=image_path,
                    output_glb=out_glb,
                    material_name=f"M_{preset_name}_Projected",
                )
                color_mode = "reference_image_projection"
                engine_name = "RED_AI_Image_Projection"
                blender_result = None
            else:
                # Preferred local path: Blender 5.1 unwraps the mesh and wires
                # generated albedo/roughness/metallic/normal/AO maps into its
                # Principled BSDF. Kaggle uses the portable GLB packer because
                # its filesystem is not the user's Windows Blender filesystem.
                blender_result = None
                if use_blender_bridge:
                    try:
                        blender_result = self._apply_pbr_maps_in_blender(
                            src, out_glb, generated["maps"], f"M_{preset_name}"
                        )
                    except Exception as exc:
                        log.info("Live Blender PBR path unavailable; using portable GLB packer: %s", exc)
                if blender_result:
                    self.core.understanding.context.active_mesh_path = str(out_glb)
                    blender_result.update({
                        "paint_used": False,
                        "paint_status": paint_status,
                        "baked_ao_curvature": baked_guides is not None,
                        "preset": preset_name,
                        "color_mode": "blender_pbr",
                        "texture_resolution": generated["resolution"],
                        "material_source": dataset_maps["material_source"],
                        "material_source_type": dataset_maps["material_source_type"],
                    })
                    return _with_performance(blender_result)
                final_path = pack_pbr_glb(
                    mesh=mesh,
                    maps=generated["maps"],
                    output_glb=out_glb,
                    material_name=f"M_{preset_name}",
                )
                color_mode = "procedural_pbr_fallback"
                engine_name = "RED_AI_PBR_Engine"
            self.core.understanding.context.active_mesh_path = str(final_path)
            return _with_performance({
                "engine": engine_name,
                "paint_used": False,
                "paint_status": paint_status,
                "baked_ao_curvature": baked_guides is not None,
                "preset": preset_name,
                "color_mode": color_mode,
                "texture_maps": generated["maps"],
                "texture_resolution": generated["resolution"],
                "material_source": dataset_maps["material_source"],
                "material_source_type": dataset_maps["material_source_type"],
                "mesh_path": str(final_path),
                "glb_path": str(final_path),
                "size_bytes": final_path.stat().st_size,
                "blender_executed": bool(blender_result),
            })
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
        """Bake PBR maps in Blender Cycles when connected; otherwise build a CPU PBR GLB."""
        src = self.core._stage_mesh_input(mesh_path) if hasattr(self.core, "_stage_mesh_input") else Path(mesh_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        if output_dir is not None:
            out_dir = self.core.files.ensure_safe_path(Path(output_dir))
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = _unique_directory(self.core.config.path("exports_dir"), f"{src.stem}_baked")

        if use_blender_bridge:
            try:
                ctrl = self._get_blender_controller()
                if ctrl.client.ping(connect_timeout=0.5) is not None:
                    batch = ctrl.execute_batch(
                        [
                            {"action": "import_asset", "params": {"filepath": str(src)}},
                            {
                                "action": "bake_textures",
                                "params": {
                                    "output_dir": str(out_dir),
                                    "bake_types": ["AO", "NORMAL", "ROUGHNESS", "COMBINED"],
                                    "resolution": max(256, min(2048, int(resolution))),
                                    "samples": 32,
                                    "margin": 8,
                                },
                            },
                        ],
                        save_bundle_if_offline=False,
                    )
                    results = batch.get("results") or []
                    if (
                        batch.get("executed_live")
                        and batch.get("operation_count") == 2
                        and len(results) == 2
                    ):
                        baked = results[-1] if isinstance(results[-1], dict) else {}
                        saved = baked.get("saved_files", {})
                        valid_saved = {
                            str(name): str(path)
                            for name, path in saved.items()
                            if path
                            and Path(str(path)).is_file()
                            and Path(str(path)).stat().st_size > 0
                        } if isinstance(saved, dict) else {}
                        if valid_saved and len(valid_saved) == len(saved):
                            return {
                                "engine": "Blender_Cycles_Baker",
                                "mesh_path": str(src),
                                "output_dir": str(out_dir),
                                "baked_maps": valid_saved,
                                "object_name": baked.get("object_name"),
                            }
                    log.info("Blender Cycles bridge did not complete both operations or produce valid bake files; using CPU PBR.")
            except Exception as exc:
                log.info("Blender Cycles bake unavailable; using CPU PBR: %s", exc)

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
        """Export a textured GLB through the canonical material pipeline.

        apply_material owns preset selection, UV generation, optional reference
        image projection, PBR map generation, and the optional Hunyuan Paint
        path. Keeping one implementation prevents the export API from drifting
        from the main material workflow.
        """
        source = Path(mesh_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Mesh not found: {source}")

        destination = (
            Path(output_path).expanduser()
            if output_path is not None
            else _unique_asset_path(
                self.core.config.path("exports_dir"),
                f"{source.stem}_textured",
                ".glb",
                sidecar_suffixes=("_textures",),
            )
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        result = self.apply_material(
            mesh_path=source,
            prompt=prompt,
            preset=preset,
            image_path=image_path,
            output_path=destination,
            project_image_colors=bool(image_path),
            use_blender_bridge=False,
        )
        final_path = Path(result.get("glb_path") or result.get("mesh_path") or destination)
        if not final_path.is_file() or final_path.stat().st_size < 256:
            raise GenerationError(
                f"Material pipeline did not produce a valid GLB at {final_path}",
                code="TEXTURE_GLB_MISSING",
            )
        if final_path.resolve() != destination.resolve():
            import shutil
            shutil.copy2(final_path, destination)
            final_path = destination

        result.update({
            "glb_path": str(final_path),
            "mesh_path": str(final_path),
            "size_bytes": final_path.stat().st_size,
        })
        self.core.understanding.context.active_mesh_path = str(final_path)
        return result
