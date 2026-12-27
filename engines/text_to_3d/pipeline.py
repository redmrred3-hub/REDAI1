"""Stage 3: Honest Text-to-3D Engine (Staged T2I -> Hunyuan3D-2.1 + Multi-Part Parametric Fallback)."""
from __future__ import annotations

import contextlib
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import trimesh

from core.exceptions import GenerationError, GPUConstraintError
from intelligence.extractor import extract_parameters
from intelligence.prompt_enhancer import enhance_3d_prompt

log = logging.getLogger("red_ai.text_to_3d")

def _unique_output_stem(output_dir: Path, requested_stem: str) -> str:
    """Avoid overwriting earlier text-to-3D assets or their export sidecars."""
    candidate = requested_stem
    suffix = 2
    while any(output_dir.glob(f"{candidate}.*")) or any(output_dir.glob(f"{candidate}_*")):
        candidate = f"{requested_stem}_{suffix}"
        suffix += 1
    return candidate



def _make_box(
    extents: tuple[float, float, float],
    translate: tuple[float, float, float],
    rotate_x: float = 0.0,
    rotate_y: float = 0.0,
    rotate_z: float = 0.0,
    bevel: float = 0.035,
) -> trimesh.Trimesh:
    """Build a watertight 45-degree chamfered box so edges catch baked highlights cleanly."""
    hx, hy, hz = extents[0] * 0.5, extents[1] * 0.5, extents[2] * 0.5
    b = min(bevel, hx * 0.35, hy * 0.35, hz * 0.35)
    if b > 1e-4:
        # 24 chamfer vertices arranged as inset rectangles on all 6 faces -> convex hull produces clean 45-deg bevels
        pts = np.array([
            # Top/Bottom faces inset in X/Y
            [-hx + b, -hy + b, hz], [hx - b, -hy + b, hz], [hx - b, hy - b, hz], [-hx + b, hy - b, hz],
            [-hx + b, -hy + b, -hz], [hx - b, -hy + b, -hz], [hx - b, hy - b, -hz], [-hx + b, hy - b, -hz],
            # Left/Right faces inset in Y/Z
            [hx, -hy + b, -hz + b], [hx, hy - b, -hz + b], [hx, hy - b, hz - b], [hx, -hy + b, hz - b],
            [-hx, -hy + b, -hz + b], [-hx, hy - b, -hz + b], [-hx, hy - b, hz - b], [-hx, -hy + b, hz - b],
            # Front/Back faces inset in X/Z
            [-hx + b, hy, -hz + b], [hx - b, hy, -hz + b], [hx - b, hy, hz - b], [-hx + b, hy, hz - b],
            [-hx + b, -hy, -hz + b], [hx - b, -hy, -hz + b], [hx - b, -hy, hz - b], [-hx + b, -hy, hz - b],
        ], dtype=np.float64)
        box = trimesh.convex.convex_hull(pts)
    else:
        box = trimesh.creation.box(extents=extents)
    if rotate_x:
        box.apply_transform(trimesh.transformations.rotation_matrix(rotate_x, [1, 0, 0]))
    if rotate_y:
        box.apply_transform(trimesh.transformations.rotation_matrix(rotate_y, [0, 1, 0]))
    if rotate_z:
        box.apply_transform(trimesh.transformations.rotation_matrix(rotate_z, [0, 0, 1]))
    box.apply_translation(translate)
    return box


def _make_cylinder(
    radius: float,
    height: float,
    translate: tuple[float, float, float],
    rotate_x: float = 0.0,
    rotate_y: float = 0.0,
    sections: int = 32,
) -> trimesh.Trimesh:
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    if rotate_x:
        cyl.apply_transform(trimesh.transformations.rotation_matrix(rotate_x, [1, 0, 0]))
    if rotate_y:
        cyl.apply_transform(trimesh.transformations.rotation_matrix(rotate_y, [0, 1, 0]))
    cyl.apply_translation(translate)
    return cyl


def _make_cone(
    radius: float,
    height: float,
    translate: tuple[float, float, float],
    rotate_x: float = 0.0,
    sections: int = 28,
) -> trimesh.Trimesh:
    cone = trimesh.creation.cone(radius=radius, height=height, sections=sections)
    if rotate_x:
        cone.apply_transform(trimesh.transformations.rotation_matrix(rotate_x, [1, 0, 0]))
    cone.apply_translation(translate)
    return cone


def build_procedural_mesh(
    prompt: str,
    archetype: str,
    dimensions: Optional[Dict[str, float]] = None,
) -> trimesh.Trimesh:
    """Create a richly detailed multi-part parametric mesh on CPU when GPU/neural weights are unavailable."""
    lower = (prompt or "").lower()
    parts: List[trimesh.Trimesh] = []

    if archetype == "vehicle" and any(k in lower for k in ("ship", "spaceship", "starfighter", "shuttle", "aircraft")):
        # Swept sci-fi starfighter / spaceship hull + split cockpit canopy + dual wing pylons + twin thrusters
        parts.append(_make_box((1.15, 3.8, 0.58), (0.0, 0.0, 0.72), bevel=0.14))
        parts.append(_make_cone(0.55, 1.55, (0.0, 2.55, 0.68), rotate_x=-np.pi / 2, sections=24))
        parts.append(_make_box((0.68, 1.45, 0.34), (0.0, 0.45, 1.06), rotate_x=-0.12, bevel=0.10))
        parts.append(_make_box((0.76, 1.15, 0.24), (0.0, -0.75, 1.04), bevel=0.06))
        for sx in (-1.0, 1.0):
            parts.append(_make_box((1.95, 1.10, 0.12), (sx * 1.38, -0.25, 0.68), rotate_y=sx * 0.10, rotate_z=sx * 0.24, bevel=0.04))
            parts.append(_make_box((0.18, 1.40, 0.38), (sx * 2.25, -0.45, 0.74), bevel=0.04))
            parts.append(_make_cylinder(0.24, 1.45, (sx * 0.85, -1.05, 0.72), rotate_x=np.pi / 2))
            parts.append(_make_cylinder(0.17, 0.22, (sx * 0.85, -1.82, 0.72), rotate_x=np.pi / 2))

    elif archetype == "vehicle" or any(k in lower for k in ("vehicle", "tank", "rover", "apc", "car", "drone")):
        # Armored chassis + sloped glacis + treads/skirts + turret cupola + coax gun + reactive armor + 8 wheels
        parts.append(_make_box((2.3, 4.4, 0.72), (0.0, 0.0, 0.78), bevel=0.08))
        parts.append(_make_box((2.15, 1.1, 0.48), (0.0, 2.05, 0.68), rotate_x=-0.38, bevel=0.08))
        parts.append(_make_box((2.10, 0.95, 0.44), (0.0, -2.05, 0.75), rotate_x=0.25, bevel=0.07))
        parts.append(_make_box((1.72, 2.15, 0.52), (0.0, -0.15, 1.38), bevel=0.10))
        parts.append(_make_cylinder(0.42, 0.20, (0.35, -0.35, 1.68)))
        parts.append(_make_box((1.15, 1.25, 0.36), (0.0, -0.2, 1.62), bevel=0.07))
        parts.append(_make_box((0.42, 0.42, 0.26), (-0.42, -0.35, 1.88), bevel=0.04))
        parts.append(_make_cylinder(0.11, 2.45, (0.0, 1.35, 1.56), rotate_x=np.pi / 2))
        parts.append(_make_cylinder(0.16, 0.38, (0.0, 2.58, 1.56), rotate_x=np.pi / 2))
        for sx in (-1.28, 1.28):
            parts.append(_make_box((0.28, 4.25, 0.24), (sx * 0.92, 0.0, 1.04), bevel=0.04))
            parts.append(_make_box((0.36, 4.30, 0.14), (sx * 0.98, 0.0, 0.12), bevel=0.03))
            for sy in (-1.55, -0.52, 0.52, 1.55):
                parts.append(_make_cylinder(0.40, 0.42, (sx, sy, 0.44), rotate_y=np.pi / 2))
                parts.append(_make_cylinder(0.19, 0.48, (sx, sy, 0.44), rotate_y=np.pi / 2))

    elif archetype == "building" or any(k in lower for k in ("building", "house", "bunker", "tower", "warehouse", "ruin")):
        parts.append(_make_box((6.8, 5.8, 0.38), (0.0, 0.0, 0.19)))
        parts.append(_make_box((5.8, 4.8, 4.2), (0.0, 0.0, 2.48)))
        parts.append(_make_box((6.2, 5.2, 0.32), (0.0, 0.0, 4.74)))
        parts.append(_make_box((6.3, 5.3, 0.36), (0.0, 0.0, 5.05)))
        # Rooftop condenser / stairwell penthouse + antenna mast
        parts.append(_make_box((1.9, 1.6, 0.95), (-1.2, -0.7, 5.55)))
        parts.append(_make_cylinder(0.05, 1.6, (1.8, 1.2, 5.95)))
        parts.append(_make_box((2.1, 0.50, 2.65), (0.0, 2.48, 1.68)))
        for sx in (-2.55, 2.55):
            for sy in (-2.05, 2.05):
                parts.append(_make_box((0.52, 0.52, 4.5), (sx, sy, 2.60)))
        for wy in (-1.2, 1.2):
            for wz in (1.75, 3.35):
                parts.append(_make_box((6.05, 0.95, 0.85), (0.0, wy, wz)))

    elif archetype == "furniture" or any(k in lower for k in ("table", "chair", "desk", "bench")):
        if "chair" in lower:
            parts.append(_make_box((0.52, 0.50, 0.06), (0.0, 0.0, 0.46)))
            parts.append(_make_box((0.48, 0.06, 0.54), (0.0, -0.22, 0.74)))
            for sx in (-0.21, 0.21):
                for sy in (-0.20, 0.20):
                    parts.append(_make_cylinder(0.024, 0.45, (sx, sy, 0.225)))
            for sx in (-0.21, 0.21):
                parts.append(_make_cylinder(0.022, 0.50, (sx, -0.22, 0.72)))
        else:
            parts.append(_make_box((1.8, 0.95, 0.07), (0.0, 0.0, 0.76)))
            parts.append(_make_box((1.65, 0.80, 0.08), (0.0, 0.0, 0.69)))
            parts.append(_make_box((1.52, 0.05, 0.05), (0.0, 0.0, 0.22)))
            for sx in (-0.78, 0.78):
                parts.append(_make_box((0.05, 0.70, 0.05), (sx, 0.0, 0.22)))
                for sy in (-0.36, 0.36):
                    parts.append(_make_cylinder(0.042, 0.72, (sx, sy, 0.36)))

    elif archetype == "weapon" or any(k in lower for k in ("sword", "rifle", "cannon", "blade", "gun", "weapon")):
        if any(k in lower for k in ("sword", "blade", "axe")):
            parts.append(_make_cylinder(0.035, 0.28, (0.0, 0.0, 0.14)))
            parts.append(_make_box((0.36, 0.07, 0.045), (0.0, 0.0, 0.30)))
            parts.append(_make_box((0.09, 0.025, 1.05), (0.0, 0.0, 0.84)))
            parts.append(_make_cone(0.055, 0.22, (0.0, 0.0, 1.47)))
            parts.append(trimesh.creation.icosphere(subdivisions=2, radius=0.055).apply_translation((0.0, 0.0, -0.02)))
        else:
            # Sci-fi rifle / carbine silhouette
            parts.append(_make_box((0.10, 0.68, 0.16), (0.0, 0.0, 0.42)))
            parts.append(_make_box((0.08, 0.32, 0.13), (0.0, -0.44, 0.38)))
            parts.append(_make_box((0.06, 0.12, 0.26), (0.0, 0.08, 0.22), rotate_x=0.2))
            parts.append(_make_box((0.05, 0.09, 0.18), (0.0, -0.18, 0.25), rotate_x=-0.3))
            parts.append(_make_box((0.06, 0.24, 0.07), (0.0, 0.04, 0.54)))
            parts.append(_make_cylinder(0.028, 0.52, (0.0, 0.56, 0.44), rotate_x=np.pi / 2))

    elif archetype == "character_mech" or any(k in lower for k in ("mech", "robot", "android", "cyborg", "bot")):
        # Articulated bipedal mech: torso, chest core, visor head, shoulder pauldrons, arms, pelvis, dual legs/feet
        parts.append(_make_box((0.78, 0.52, 0.68), (0.0, 0.0, 1.45)))
        parts.append(_make_box((0.44, 0.56, 0.26), (0.0, 0.04, 1.48)))
        parts.append(_make_box((0.36, 0.34, 0.30), (0.0, 0.02, 1.98)))
        parts.append(_make_box((0.30, 0.22, 0.24), (0.0, 0.0, 1.00)))
        for sx in (-0.54, 0.54):
            parts.append(_make_box((0.34, 0.40, 0.26), (sx, 0.0, 1.68)))
            parts.append(_make_cylinder(0.11, 0.56, (sx * 1.06, 0.0, 1.28)))
            parts.append(_make_box((0.18, 0.20, 0.24), (sx * 1.06, 0.08, 0.92)))
        for sx in (-0.24, 0.24):
            parts.append(_make_cylinder(0.14, 0.48, (sx, 0.0, 0.72)))
            parts.append(_make_cylinder(0.12, 0.48, (sx, 0.0, 0.28)))
            parts.append(_make_box((0.24, 0.42, 0.12), (sx, 0.08, 0.06)))

    elif archetype == "nature" or any(k in lower for k in ("tree", "rock", "boulder", "crystal", "pine")):
        if "tree" in lower or "pine" in lower:
            parts.append(_make_cylinder(0.18, 1.4, (0.0, 0.0, 0.70), sections=20))
            parts.append(_make_cone(1.05, 1.4, (0.0, 0.0, 1.65), sections=18))
            parts.append(_make_cone(0.82, 1.25, (0.0, 0.0, 2.35), sections=18))
            parts.append(_make_cone(0.55, 1.05, (0.0, 0.0, 2.95), sections=16))
        else:
            for i in range(5):
                ang = i * (2 * np.pi / 5)
                parts.append(_make_cone(0.32 + 0.06 * (i % 2), 1.1 + 0.35 * (i % 3), (np.cos(ang) * 0.25, np.sin(ang) * 0.25, 0.6), rotate_x=0.18 * (i % 2 - 0.5), sections=6))
            parts.append(_make_cylinder(0.75, 0.28, (0.0, 0.0, 0.14), sections=10))

    elif archetype == "prop" or any(k in lower for k in ("barrel", "crate", "container", "generator", "console")):
        if "barrel" in lower:
            parts.append(_make_cylinder(0.45, 1.12, (0.0, 0.0, 0.56), sections=36))
            for rz in (0.12, 0.42, 0.72, 1.04):
                parts.append(_make_cylinder(0.475, 0.055, (0.0, 0.0, rz), sections=36))
        else:
            parts.append(_make_box((1.2, 0.9, 0.85), (0.0, 0.0, 0.44)))
            parts.append(_make_box((1.28, 0.98, 0.12), (0.0, 0.0, 0.88)))
            parts.append(_make_box((1.28, 0.98, 0.10), (0.0, 0.0, 0.05)))
            for sx in (-0.42, 0.0, 0.42):
                parts.append(_make_box((0.12, 0.96, 0.68), (sx, 0.0, 0.46)))

    elif "sphere" in lower:
        parts.append(trimesh.creation.icosphere(subdivisions=4, radius=0.85))
    elif "cylinder" in lower:
        parts.append(_make_cylinder(0.6, 1.6, (0.0, 0.0, 0.8), sections=48))
    else:
        # Articulated industrial hero prop fallback
        parts.append(_make_box((1.4, 1.4, 1.05), (0.0, 0.0, 0.56)))
        parts.append(_make_box((1.54, 1.54, 0.14), (0.0, 0.0, 1.12)))
        parts.append(_make_box((1.54, 1.54, 0.14), (0.0, 0.0, 0.07)))
        parts.append(_make_cylinder(0.32, 1.62, (0.0, 0.0, 0.60), rotate_x=np.pi / 2))
        parts.append(_make_cylinder(0.32, 1.62, (0.0, 0.0, 0.60), rotate_y=np.pi / 2))

    combined = trimesh.util.concatenate(parts)
    # Center horizontally and ground bottom on Z=0 for clean Blender & Unreal pivot placement
    if combined.bounds is not None:
        bx = 0.5 * (combined.bounds[0][0] + combined.bounds[1][0])
        by = 0.5 * (combined.bounds[0][1] + combined.bounds[1][1])
        bz = combined.bounds[0][2]
        combined.apply_translation((-bx, -by, -bz))

    if dimensions:
        ext = np.maximum(combined.extents, 1e-6)
        sx = float(dimensions.get("width_m", ext[0])) / ext[0]
        sy = float(dimensions.get("depth_m", ext[1])) / ext[1]
        sz = float(dimensions.get("height_m", ext[2])) / ext[2]
        combined.apply_scale([sx, sy, sz])

    return combined


class TextTo3DEngine:
    """Two-stage Text -> Image -> Hunyuan3D-2.1 pipeline with explicit CPU parametric fallback."""

    T2I_MODEL_NAME = "text_to_image"

    def __init__(self, core: Any):
        self.core = core
        self._t2i_is_turbo = True
        self._t2i_loaded_model_id: Optional[str] = None
        self._register_t2i()

    def _register_t2i(self) -> None:
        min_vram = float(self.core.config.get("gpu.min_t2i_vram_gb", 5.5))
        self.core.models.register(
            name=self.T2I_MODEL_NAME,
            stage="text_to_image",
            loader=self._load_t2i_pipeline,
            unloader=self._unload_t2i_pipeline,
            min_vram_gb=min_vram,
            metadata={"model_id": self.core.config.get("generation.text_to_image.model_id", self.core.config.get("text_to_3d.default_model_id", "stabilityai/sd-turbo"))},
        )

    def _load_t2i_pipeline(self):
        import torch
        from diffusers import AutoPipelineForText2Image

        low_vram = self.core.config.get("gpu.low_vram_mode", True)
        if not isinstance(low_vram, bool):
            raise ValueError("gpu.low_vram_mode must be true or false.")

        self.core.models.clear_cuda_cache()
        model_id = str(self.core.config.get("generation.text_to_image.model_id", self.core.config.get("text_to_3d.default_model_id", "stabilityai/sd-turbo")))
        fallback_id = str(
            self.core.config.get("generation.text_to_image.fallback_model_id", self.core.config.get("text_to_3d.fallback_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5"))
        )

        try:
            load_kw: Dict[str, Any] = {"torch_dtype": torch.float16, "low_cpu_mem_usage": True}
            if "sdxl" in model_id.lower():
                load_kw["variant"] = "fp16"
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kw)
            self._t2i_is_turbo = "turbo" in model_id.lower()
            self._t2i_loaded_model_id = model_id
        except Exception as exc:
            log.warning("Primary T2I '%s' unavailable (%s); trying fallback '%s'", model_id, exc, fallback_id)
            self.core.models.clear_cuda_cache()
            fallback_load_kw: Dict[str, Any] = {"torch_dtype": torch.float16, "low_cpu_mem_usage": True}
            if "sdxl" in fallback_id.lower():
                fallback_load_kw["variant"] = "fp16"
            pipe = AutoPipelineForText2Image.from_pretrained(fallback_id, **fallback_load_kw)
            self._t2i_is_turbo = "turbo" in fallback_id.lower()
            self._t2i_loaded_model_id = fallback_id

        if hasattr(pipe, "enable_attention_slicing"):
            try:
                pipe.enable_attention_slicing("max")
            except TypeError:
                pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if hasattr(pipe, "safety_checker"):
            pipe.safety_checker = None

        if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe = pipe.to("cuda")
        else:
            pipe = pipe.to("cuda")
        return pipe

    @staticmethod
    def _unload_t2i_pipeline(pipe: Any) -> None:
        try:
            if hasattr(pipe, "maybe_free_model_hooks"):
                pipe.maybe_free_model_hooks()
            if hasattr(pipe, "to"):
                pipe.to("cpu")
        except Exception:
            pass

    def _generate_reference_image(
        self,
        prompt: str,
        style: Optional[str],
        seed: int,
        archetype: str = "generic_object",
        material_preset: Optional[str] = None,
        enhance_prompt: bool = True,
    ) -> tuple[Path, str]:
        # Validate T2I settings before acquiring the diffusion model (which may
        # consume several gigabytes of VRAM on the Kaggle T4).
        def _config_int(name: str, default: int, minimum: int, maximum: int) -> int:
            value = self.core.config.get(name, default)
            if isinstance(value, bool):
                raise GenerationError(f"{name} must be an integer from {minimum} to {maximum}.", code="INVALID_T2I_CONFIGURATION")
            try:
                parsed_value = int(value)
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError("fractional value")
                if isinstance(value, str) and str(parsed_value) != value.strip():
                    raise ValueError("non-integer string")
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be an integer from {minimum} to {maximum}.", code="INVALID_T2I_CONFIGURATION") from exc
            if not minimum <= parsed_value <= maximum:
                raise GenerationError(f"{name} must be from {minimum} to {maximum}.", code="INVALID_T2I_CONFIGURATION")
            return parsed_value

        width = _config_int("generation.text_to_image.width", 512, 256, 1024)
        height = _config_int("generation.text_to_image.height", 512, 256, 1024)
        if width % 8 or height % 8:
            raise GenerationError("Text-to-image width and height must be multiples of 8.", code="INVALID_T2I_CONFIGURATION")
        primary_model_id = str(
            self.core.config.get("generation.text_to_image.model_id", self.core.config.get("text_to_3d.default_model_id", "stabilityai/sd-turbo"))
        )
        fallback_model_id = str(
            self.core.config.get("generation.text_to_image.fallback_model_id", self.core.config.get("text_to_3d.fallback_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5"))
        )
        primary_turbo = "turbo" in primary_model_id.lower()
        fallback_turbo = "turbo" in fallback_model_id.lower()

        steps = _config_int(
            "generation.text_to_image.steps",
            int(self.core.config.get("text_to_3d.default_steps", 4)) if primary_turbo else 22,
            1,
            50,
        )
        fallback_steps = _config_int(
            "generation.text_to_image.fallback_steps",
            4 if fallback_turbo else 22,
            1,
            50,
        )

        def _config_float(name: str, default: float) -> float:
            value = self.core.config.get(name, default)
            try:
                parsed_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be between 0 and 20.", code="INVALID_T2I_CONFIGURATION") from exc
            if not np.isfinite(parsed_value) or not 0.0 <= parsed_value <= 20.0:
                raise GenerationError(f"{name} must be between 0 and 20.", code="INVALID_T2I_CONFIGURATION")
            return parsed_value

        guidance = _config_float(
            "generation.text_to_image.guidance_scale",
            self.core.config.get("text_to_3d.default_guidance_scale", 0.0) if primary_turbo else 7.0,
        )
        fallback_guidance = _config_float(
            "generation.text_to_image.fallback_guidance_scale",
            0.0 if fallback_turbo else 7.0,
        )
        if primary_turbo and steps > 12:
            raise GenerationError("A Turbo primary text-to-image model supports at most 12 inference steps.", code="INVALID_T2I_CONFIGURATION")
        if fallback_turbo and fallback_steps > 12:
            raise GenerationError("A Turbo fallback text-to-image model supports at most 12 inference steps.", code="INVALID_T2I_CONFIGURATION")

        import torch

        with self.core.models.lease(self.T2I_MODEL_NAME, require_cuda=True) as pipe:
            try:
                loaded_model_id = self._t2i_loaded_model_id or primary_model_id
                using_fallback = loaded_model_id != primary_model_id
                turbo = self._t2i_is_turbo
                selected_steps = fallback_steps if using_fallback else steps
                selected_guidance = fallback_guidance if using_fallback else guidance
                if turbo and selected_steps > 12:
                    raise GenerationError(
                        "A Turbo text-to-image model supports at most 12 inference steps.",
                        code="INVALID_T2I_CONFIGURATION",
                    )
                if enhance_prompt:
                    styled_prompt = enhance_3d_prompt(
                        prompt=prompt,
                        style=style,
                        archetype=archetype,
                        material_preset=material_preset,
                    )
                else:
                    styled_prompt = prompt

                if turbo:
                    neg_prompt = None
                else:
                    neg_prompt = "cropped, cut off, multiple objects, cluttered background, ground shadow, text, blurry, low quality"

                gen = torch.Generator(device="cuda").manual_seed(seed)

                inf_ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else contextlib.nullcontext()
                call_kw: Dict[str, Any] = {
                    "prompt": styled_prompt,
                    "num_inference_steps": selected_steps,
                    "guidance_scale": selected_guidance,
                    "width": width,
                    "height": height,
                    "generator": gen,
                }
                if neg_prompt is not None:
                    call_kw["negative_prompt"] = neg_prompt
                with inf_ctx:
                    generated = pipe(**call_kw)
                images = getattr(generated, "images", None)
                if not images or not isinstance(images[0], Image.Image):
                    raise GenerationError("Text-to-image model returned no valid PIL image.", code="INVALID_T2I_OUTPUT")
                image = images[0].convert("RGB")
            finally:
                # Release the large T2I model before Hunyuan shape inference, even
                # when prompt enhancement, generator setup, or inference fails.
                self.core.models.unload(self.T2I_MODEL_NAME)
                self.core.models.clear_cuda_cache()

        assets_dir = self.core.config.path("assets_dir")
        assets_dir.mkdir(parents=True, exist_ok=True)
        safe = self.core.files.sanitize_filename(prompt[:40], fallback="t2i")
        reference_stem = _unique_output_stem(assets_dir, f"t2i_{safe}_{seed}")
        img_path = assets_dir / f"{reference_stem}.png"
        pending_path = assets_dir / f".{reference_stem}.pending.png"
        try:
            image.save(str(pending_path), format="PNG")
            pending_path.replace(img_path)
        finally:
            pending_path.unlink(missing_ok=True)
        return img_path, styled_prompt

    def generate(
        self,
        prompt: str,
        style: Optional[str] = None,
        dimensions: Optional[Dict[str, float]] = None,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        octree_resolution: Optional[int] = None,
        seed: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
        allow_procedural_fallback: Optional[bool] = None,
        project_colors: bool = True,
        enhance_prompt: bool = True,
        task_id: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not prompt or not prompt.strip():
            raise GenerationError("Text prompt cannot be empty.", code="EMPTY_PROMPT")

        profile_name: Optional[str] = None
        profile_values: Dict[str, Any] = {}
        if profile is not None:
            if not isinstance(profile, str) or not profile.strip():
                raise GenerationError("profile must be a non-empty string.", code="INVALID_GENERATION_PROFILE")
            try:
                from core.presets import normalize_profile_name, resolve_profile
                profile_name = normalize_profile_name(profile)
                profile_values = resolve_profile(self.core, profile)
            except KeyError as exc:
                raise GenerationError(str(exc), code="INVALID_GENERATION_PROFILE") from exc

        t0 = time.perf_counter()
        parsed = extract_parameters(prompt)
        seed_candidate = seed if seed is not None else self.core.config.get("generation.default_seed", self.core.config.get("text_to_3d.default_seed", 1234))
        try:
            if isinstance(seed_candidate, bool):
                raise ValueError("boolean is not a valid seed")
            seed_val = int(seed_candidate)
            if isinstance(seed_candidate, float) and not seed_candidate.is_integer():
                raise ValueError("fractional seed")
            if isinstance(seed_candidate, str) and str(seed_val) != seed_candidate.strip():
                raise ValueError("seed is not an integer")
        except (TypeError, ValueError, OverflowError) as exc:
            raise GenerationError("seed must be an integer between 0 and 4294967295.", code="INVALID_GENERATION_PARAMETER") from exc
        if seed_val < 0 or seed_val > 4294967295:
            raise GenerationError("seed must be between 0 and 4294967295.", code="INVALID_GENERATION_PARAMETER")
        # Validate all user-controlled numeric options before availability checks or model loading.
        def _bounded_int(name: str, value: Any, default: int, minimum: int, maximum: int) -> int:
            candidate = default if value is None else value
            if isinstance(candidate, bool):
                raise GenerationError(f"{name} must be an integer from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER")
            try:
                parsed_value = int(candidate)
                if isinstance(candidate, float) and not candidate.is_integer():
                    raise ValueError("fractional value")
                if isinstance(candidate, str) and str(parsed_value) != candidate.strip():
                    raise ValueError("non-integer string")
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be an integer from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER") from exc
            if not minimum <= parsed_value <= maximum:
                raise GenerationError(f"{name} must be from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER")
            return parsed_value

        def _bounded_float(name: str, value: Any, default: float, minimum: float, maximum: float) -> float:
            candidate = default if value is None else value
            if isinstance(candidate, bool):
                raise GenerationError(f"{name} must be a finite number from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER")
            try:
                parsed_value = float(candidate)
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be a finite number from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER") from exc
            if not np.isfinite(parsed_value) or not minimum <= parsed_value <= maximum:
                raise GenerationError(f"{name} must be a finite number from {minimum} to {maximum}.", code="INVALID_GENERATION_PARAMETER")
            return parsed_value

        steps_default = int(profile_values["steps"]) if "steps" in profile_values else int(parsed.get("steps", 30))
        octree_default = int(profile_values["octree_resolution"]) if "octree_resolution" in profile_values else int(parsed.get("octree_resolution", 256))
        steps_val = _bounded_int("steps", steps, steps_default, 1, 100)
        octree_val = _bounded_int("octree_resolution", octree_resolution, octree_default, 64, 512)
        if guidance is None and "guidance" in profile_values:
            guidance = float(profile_values["guidance"])
        guidance_val = None if guidance is None else _bounded_float("guidance", guidance, 7.5, 0.0, 20.0)
        if allow_procedural_fallback is not None and not isinstance(allow_procedural_fallback, bool):
            raise GenerationError("allow_procedural_fallback must be a boolean.", code="INVALID_GENERATION_PARAMETER")
        if not isinstance(project_colors, bool) or not isinstance(enhance_prompt, bool):
            raise GenerationError("project_colors and enhance_prompt must be booleans.", code="INVALID_GENERATION_PARAMETER")

        dims = dimensions if dimensions is not None else parsed.get("dimensions")
        if dims is not None:
            if not isinstance(dims, dict):
                raise GenerationError("dimensions must be a mapping of width_m, depth_m, and height_m.", code="INVALID_DIMENSIONS")
            allowed_dimensions = {"width_m", "depth_m", "height_m"}
            unknown_dimensions = set(dims) - allowed_dimensions
            if unknown_dimensions:
                raise GenerationError(
                    f"Unsupported dimension key(s): {', '.join(sorted(map(str, unknown_dimensions)))}.",
                    code="INVALID_DIMENSIONS",
                )
            normalized_dims: Dict[str, float] = {}
            for key, value in dims.items():
                if isinstance(value, bool):
                    raise GenerationError(f"{key} must be a finite number from 0.01 to 1000 metres.", code="INVALID_DIMENSIONS")
                try:
                    parsed_dimension = float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise GenerationError(f"{key} must be a finite number from 0.01 to 1000 metres.", code="INVALID_DIMENSIONS") from exc
                if not np.isfinite(parsed_dimension) or not 0.01 <= parsed_dimension <= 1000.0:
                    raise GenerationError(f"{key} must be a finite number from 0.01 to 1000 metres.", code="INVALID_DIMENSIONS")
                normalized_dims[key] = parsed_dimension
            dims = normalized_dims

        configured_fallback = self.core.config.get(
            "generation.text_to_image.allow_procedural_fallback",
            self.core.config.get("text_to_3d.allow_procedural_fallback", True),
        )
        if not isinstance(configured_fallback, bool):
            raise GenerationError(
                "Procedural fallback configuration must be true or false.",
                code="INVALID_GENERATION_CONFIGURATION",
            )
        allow_fallback = configured_fallback if allow_procedural_fallback is None else allow_procedural_fallback

        if export_formats is None:
            formats = ["glb"]
        else:
            if not isinstance(export_formats, (list, tuple)) or not export_formats:
                raise GenerationError("export_formats must be a non-empty list.", code="INVALID_EXPORT_FORMAT")
            if any(not isinstance(item, str) or not item.strip() for item in export_formats):
                raise GenerationError("Every export format must be a non-empty string.", code="INVALID_EXPORT_FORMAT")
            formats = [item.strip().lower() for item in export_formats]
            if len(formats) != len(set(formats)):
                raise GenerationError("export_formats must not contain duplicate formats.", code="INVALID_EXPORT_FORMAT")
            supported_formats = set(self.core.geometry.SUPPORTED_FORMATS) | {"fbx"}
            unsupported = sorted(set(formats) - supported_formats)
            if unsupported:
                raise GenerationError(
                    f"Unsupported export format(s): {', '.join(unsupported)}.",
                    code="INVALID_EXPORT_FORMAT",
                )

        t2i_enabled = self.core.config.get("generation.text_to_image.enabled", True)
        if not isinstance(t2i_enabled, bool):
            raise GenerationError(
                "Text-to-image enabled configuration must be true or false.",
                code="INVALID_GENERATION_CONFIGURATION",
            )
        low_vram_mode = self.core.config.get("gpu.low_vram_mode", True)
        if not isinstance(low_vram_mode, bool):
            raise GenerationError(
                "gpu.low_vram_mode must be true or false.",
                code="INVALID_GENERATION_CONFIGURATION",
            )
        i23d_avail = self.core.image_to_3d.availability()
        can_run_neural = (
            t2i_enabled
            and i23d_avail["cuda_available"]
            and i23d_avail["shape_checkpoint"]
            and i23d_avail["shape_config"]
            and i23d_avail["source_repo"]
        )

        neural_error = None
        if can_run_neural:
            try:
                if task_id:
                    self.core.tasks.update_progress(task_id, 20.0, "text_to_image_stage")
                ref_img, final_t2i_prompt = self._generate_reference_image(
                    prompt=prompt,
                    style=style or parsed["style"],
                    seed=seed_val,
                    archetype=parsed["archetype"],
                    material_preset=parsed.get("material_preset"),
                    enhance_prompt=enhance_prompt,
                )
                if task_id:
                    self.core.tasks.update_progress(task_id, 55.0, "image_to_3d_stage")
                i23d_res = self.core.image_to_3d.generate(
                    image_path=ref_img,
                    steps=steps_val,
                    guidance=guidance_val,
                    octree_resolution=octree_val,
                    seed=seed_val,
                    remove_background=True,
                    project_colors=project_colors,
                    export_formats=formats,
                    profile=profile_name,
                )
                i23d_res["pipeline"] = "text_to_image_to_3d"
                i23d_res["profile"] = profile_name
                i23d_res["reference_image"] = str(ref_img)
                i23d_res["enhanced_prompt"] = final_t2i_prompt
                i23d_res["text_to_image_model"] = self._t2i_loaded_model_id
                i23d_res["neural_generation"] = True
                i23d_res["prompt"] = prompt
                i23d_res["duration_sec"] = round(time.perf_counter() - t0, 2)
                if isinstance(i23d_res.get("performance"), dict):
                    i23d_res["performance"]["text_to_3d_total_seconds"] = i23d_res["duration_sec"]
                return i23d_res
            except Exception as exc:
                neural_error = f"{type(exc).__name__}: {exc}"
                log.warning("Neural Text->Image->3D pipeline failed (%s).", neural_error)
                fatal_configuration_codes = {
                    "INVALID_T2I_CONFIGURATION",
                    "INVALID_GENERATION_CONFIGURATION",
                    "INVALID_GENERATION_PARAMETER",
                    "INVALID_EXPORT_FORMAT",
                    "INVALID_EXPORT_CONFIGURATION",
                    "INVALID_DIMENSIONS",
                }
                if getattr(exc, "code", None) in fatal_configuration_codes:
                    raise
                if not allow_fallback:
                    raise GenerationError(f"Neural Text-to-3D failed: {neural_error}", code="NEURAL_T23D_FAILED") from exc

        if not allow_fallback:
            raise GPUConstraintError(
                "Neural Text-to-Image-to-3D requires CUDA GPU, Diffusers T2I weights, and Hunyuan3D-2.1 dataset.",
                code="NEURAL_T23D_UNAVAILABLE",
            )

        if task_id:
            self.core.tasks.update_progress(task_id, 50.0, "procedural_mesh_fallback")

        mesh = build_procedural_mesh(prompt=prompt, archetype=parsed["archetype"], dimensions=dims)

        out_dir = self.core.config.path("output_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = self.core.files.sanitize_filename(parsed["asset_name"], fallback="prompt_mesh")
        requested_stem = f"RED_AI_{safe_name}_{seed_val}"
        asset_stem = _unique_output_stem(out_dir, requested_stem)
        raw_glb = out_dir / f"{asset_stem}.glb"
        mesh.export(str(raw_glb))

        geom_res = self.core.geometry.process(
            mesh_path=raw_glb,
            output_path=raw_glb,
            optimize=False,
            generate_uvs=True,
            export_formats=[f for f in formats if f.lower() in self.core.geometry.SUPPORTED_FORMATS and f.lower() != "fbx"],
        )
        final_path = Path(geom_res["mesh_path"])
        baked_maps: Optional[Dict[str, str]] = None
        if project_colors and final_path.suffix.lower() == ".glb":
            try:
                tex_res = self.core.texture.apply_material(
                    mesh_path=final_path,
                    prompt=prompt,
                    preset=parsed["material_preset"],
                    output_path=final_path,
                    resolution=512,
                    prefer_hunyuan_paint=False,
                    bake_mesh_maps=True,
                )
                baked_maps = tex_res.get("texture_maps")
                geom_res["exports"].setdefault("glb", {})["size_bytes"] = final_path.stat().st_size
            except Exception as exc:
                log.debug("Auto PBR baking skipped on fallback mesh: %s", exc)
        elapsed = round(time.perf_counter() - t0, 2)

        from core.performance import performance_summary
        performance = performance_summary(
            elapsed,
            {"total_seconds": elapsed},
            output={
                "file": final_path.name,
                "formats": sorted(geom_res["exports"]),
                "faces": geom_res["after_stats"].get("faces"),
                "profile": profile_name,
            },
        )

        fbx_status = None
        if "fbx" in [f.lower() for f in formats]:
            try:
                fbx_res = self.core.geometry.export_mesh(final_path, final_path.with_suffix(".fbx"), fmt="fbx")
                geom_res["exports"]["fbx"] = fbx_res
                fbx_status = "exported"
            except Exception as exc:
                fbx_status = f"FBX export unavailable: {exc}"

        self.core.understanding.context.active_mesh_path = str(final_path)
        asset_record = self.core.library.register_asset(
            name=f"RED_AI_{safe_name}",
            source_type="text_to_3d_procedural_fallback",
            mesh_path=final_path,
            prompt=prompt,
            metadata={
                "engine": "procedural_offline_synthesizer",
                "neural_generation": False,
                "neural_unavailable_reason": neural_error or "CUDA GPU or Hunyuan3D dataset not present locally",
                "archetype": parsed["archetype"],
                "style": style or parsed["style"],
                "enhanced_prompt": parsed["enhanced_prompt"],
                "dimensions": dims,
                "geometry": geom_res["after_stats"],
                "exports": geom_res["exports"],
                "fbx_status": fbx_status,
                "profile": profile_name,
                "duration_sec": elapsed,
                "performance": performance,
            },
        )
        self.core.logs.record_event("text_to_3d", "generate_fallback", "ok", {"asset_id": asset_record["asset_id"]})

        return {
            "asset_id": asset_record["asset_id"],
            "pipeline": "procedural_offline_fallback",
            "engine": "procedural_offline_synthesizer",
            "neural_generation": False,
            "neural_unavailable_reason": neural_error or "CUDA GPU / Hunyuan3D dataset not available in current runtime",
            "prompt": prompt,
            "enhanced_prompt": parsed["enhanced_prompt"],
            "archetype": parsed["archetype"],
            "baked_textures": baked_maps,
            "reference_image": None,
            "mesh_path": str(final_path),
            "glb_path": str(geom_res["exports"].get("glb", {}).get("path", final_path)),
            "exports": geom_res["exports"],
            "fbx_status": fbx_status,
            "geometry": geom_res["after_stats"],
            "profile": profile_name,
            "duration_sec": elapsed,
            "performance": performance,
            "message": (
                f"Generated parametric {parsed['archetype']} {final_path.name} ({geom_res['after_stats']['faces']} faces). "
                + (f"Neural reason: {neural_error}" if neural_error else "Requires Kaggle CUDA GPU + Hunyuan3D-2.1 for neural mode.")
            ),
        }
