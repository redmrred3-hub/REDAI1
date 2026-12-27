"""Stage 4: Tencent Hunyuan3D-2.1 Image-to-3D Generation Engine."""
from __future__ import annotations

import contextlib
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

from PIL import Image, ImageFilter

from core.performance import performance_summary, record_performance, reset_gpu_peak
from core.presets import normalize_profile_name, resolve_profile

from core.exceptions import DatasetMissingError, DependencyError, GenerationError, GPUConstraintError, ModelLoadError

log = logging.getLogger("red_ai.image_to_3d")


def _extract_studio_matte(img: Image.Image) -> Image.Image:
    """Fallback foreground segmentation for studio/white-backdrop renders when rembg is absent."""
    import numpy as np
    from scipy import ndimage

    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3].astype(np.float32)
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return img.convert("RGBA")

    patch = max(4, min(14, min(h, w) // 16))
    corners = [
        rgb[:patch, :patch].reshape(-1, 3),
        rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3),
        rgb[-patch:, -patch:].reshape(-1, 3),
    ]
    corner_means = np.array([c.mean(axis=0) for c in corners])
    corner_stds = np.array([c.std(axis=0).mean() for c in corners])

    # Only strip backdrop if perimeter corners look like a studio backdrop
    if float(corner_stds.mean()) > 28.0 or float(np.max(np.ptp(corner_means, axis=0))) > 55.0:
        return img.convert("RGBA")

    bg_color = np.median(np.vstack(corners), axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    # Pixels close to border color + border-connected flood fill preserve bright interior parts
    tol = max(24.0, min(52.0, 22.0 + float(corner_stds.mean()) * 1.4))
    bg_candidate = dist < tol
    labeled, _ = ndimage.label(bg_candidate)
    border_labels = np.unique(
        np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])
    )
    border_labels = border_labels[border_labels > 0]
    if len(border_labels) == 0:
        return img.convert("RGBA")

    bg_connected = np.isin(labeled, border_labels)
    fg_mask = ~bg_connected
    fg_mask = ndimage.binary_fill_holes(fg_mask)
    fg_mask = ndimage.binary_opening(fg_mask, iterations=1)
    fg_ratio = float(fg_mask.mean())
    if fg_ratio < 0.06 or fg_ratio > 0.94:
        return img.convert("RGBA")

    # Soft feather near edges
    alpha = (fg_mask.astype(np.float32) * 255.0).clip(0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=1.0))
    rgba[..., 3] = np.array(alpha_img, dtype=np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _load_validated_input_image(image_path: Path) -> Image.Image:
    """Decode a bounded image fully before loading the multi-gigabyte Hunyuan model."""
    try:
        with Image.open(image_path) as probe:
            image_format = str(probe.format or "").upper()
            width, height = probe.size
            if image_format not in {"PNG", "JPEG", "WEBP"}:
                raise GenerationError(
                    f"Unsupported image content format '{image_format or 'unknown'}'.",
                    code="UNSUPPORTED_IMAGE",
                )
            if width < 16 or height < 16 or width > 8192 or height > 8192 or width * height > 40_000_000:
                raise GenerationError(
                    "Input image dimensions must be between 16 and 8192 pixels per side and no more than 40 megapixels.",
                    code="IMAGE_DIMENSIONS_EXCEEDED",
                )
            probe.verify()
        with Image.open(image_path) as source:
            source.load()
            return source.copy()
    except GenerationError:
        raise
    except Exception as exc:
        raise GenerationError(
            f"Input image could not be decoded safely: {type(exc).__name__}: {exc}",
            code="INVALID_IMAGE_CONTENT",
        ) from exc


def _unique_asset_stem(output_dir: Path, requested_stem: str) -> str:
    """Choose a non-overwriting basename for a new generated asset and its sidecars."""
    candidate = requested_stem
    suffix = 2
    while any(output_dir.glob(f"{candidate}.*")) or any(output_dir.glob(f"{candidate}_*")):
        candidate = f"{requested_stem}_{suffix}"
        suffix += 1
    return candidate


def _move_pipeline_device(pipeline: Any, device: str) -> None:
    """Safely move Hunyuan3D pipeline and all nested nn.Module submodules between GPU and CPU RAM."""
    if getattr(pipeline, "_redai_cpu_offload", False):
        return
    try:
        if hasattr(pipeline, "to"):
            pipeline.to(device)
    except Exception:
        pass
    candidates = []
    try:
        candidates.extend(vars(pipeline).values())
    except TypeError:
        pass
    comps = getattr(pipeline, "components", None)
    if isinstance(comps, dict):
        candidates.extend(comps.values())
    for sub in candidates:
        if sub is not None and hasattr(sub, "to"):
            try:
                sub.to(device)
            except Exception:
                pass


def _center_and_pad_square(img: Image.Image, margin_ratio: float = 0.12) -> Image.Image:
    """Tightly crop to non-transparent subject and center-pad on a square transparent canvas."""
    import numpy as np

    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    mask = arr[..., 3] > 24
    if not mask.any() or mask.all():
        return rgba

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = rgba.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    side = max(cw, ch)
    canvas_side = max(side + 4, int(round(side / max(0.4, 1.0 - 2.0 * margin_ratio))))
    canvas = Image.new("RGBA", (canvas_side, canvas_side), (0, 0, 0, 0))
    canvas.paste(cropped, ((canvas_side - cw) // 2, (canvas_side - ch) // 2), cropped)
    return canvas


class HunyuanImageTo3DEngine:
    """Lazy, memory-aware Hunyuan3D-2.1 image-to-shape engine reusing existing Kaggle checkpoints."""

    MODEL_NAME = "hunyuan3d_shape"
    ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

    def __init__(self, core: Any):
        self.core = core
        self._rembg_worker = None
        self._register_model()

    def _register_model(self) -> None:
        min_vram = float(self.core.config.get("gpu.min_shape_vram_gb", 9.5))
        self.core.models.register(
            name=self.MODEL_NAME,
            stage="image_to_3d",
            loader=self._load_pipeline,
            unloader=self._unload_pipeline,
            min_vram_gb=min_vram,
            metadata={"backbone": "Hunyuan3D-2.1", "conditioned_on": "image"},
        )

    def availability(self) -> Dict[str, Any]:
        ds = self.core.config.dataset_paths()
        gpu = self.core.hardware.gpu_status()
        model_info = self.core.models.status().get(self.MODEL_NAME, {})
        pipeline_file = ds["hunyuan_repo"] / "hy3dshape" / "hy3dshape" / "pipelines.py"
        return {
            "source_repo": pipeline_file.is_file(),
            "dataset": ds["dataset_root"].is_dir(),
            "shape_checkpoint": ds["shape_checkpoint"].is_file(),
            "shape_config": ds["shape_config"].is_file(),
            "weights_loaded": bool(model_info.get("loaded", False)),
            "cuda_available": bool(gpu.get("cuda_available", False)),
            "free_vram_gb": gpu.get("free_vram_gb", 0.0),
            "mode": "image-to-3D shape (untextured)",
            "dataset_root": str(ds["dataset_root"]),
            "repo_path": str(ds["hunyuan_repo"]),
        }

    def _import_pipeline_classes(self):
        ds = self.core.config.dataset_paths()
        repo = ds["hunyuan_repo"]
        shape_pkg_root = repo / "hy3dshape"
        pipeline_file = shape_pkg_root / "hy3dshape" / "pipelines.py"
        if not pipeline_file.is_file():
            raise DatasetMissingError(
                f"Hunyuan3D-2.1 source code is missing or incomplete at {repo} "
                "(missing hy3dshape/hy3dshape/pipelines.py). Run: python scripts/kaggle_setup.py",
                code="HUNYUAN_REPO_MISSING",
            )
        # Ensure inner package root sits at sys.path[0] ahead of repo root (which has a top-level hy3dshape/ folder)
        if str(repo) not in sys.path:
            sys.path.append(str(repo))
        if str(shape_pkg_root) in sys.path:
            sys.path.remove(str(shape_pkg_root))
        sys.path.insert(0, str(shape_pkg_root))
        try:
            from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

            return Hunyuan3DDiTFlowMatchingPipeline
        except Exception as first:
            raise DependencyError(
                f"Hunyuan3D-2.1 pipeline import failed ({first}). "
                "Verify pymeshlab, opencv-python-headless, scikit-image, transformers, diffusers, and einops.",
                code="HUNYUAN_IMPORT_FAILED",
            ) from first

    def _load_pipeline(self):
        avail = self.availability()
        missing = [k for k in ("dataset", "shape_checkpoint", "shape_config") if not avail[k]]
        if missing:
            raise DatasetMissingError(
                f"Missing Hunyuan3D-2.1 dataset files: {', '.join(missing)}. Expected under {avail['dataset_root']}.",
                code="HUNYUAN_DATASET_MISSING",
            )

        import torch

        self.core.models.clear_cuda_cache()
        ds = self.core.config.dataset_paths()
        subfolder = str(self.core.config.get("datasets.shape_subfolder", "hunyuan3d-dit-v2-1"))
        pipeline_cls = self._import_pipeline_classes()

        # Use the upstream-supported loader. It resolves the local checkpoint/config
        # through Hunyuan's smart_load_model and avoids custom from_single_file kwargs.
        # Because model_path is the mounted dataset directory, no Hub download is needed.
        pipeline = pipeline_cls.from_pretrained(
            str(ds["dataset_root"]),
            subfolder=subfolder,
            use_safetensors=False,
            variant="fp16",
            # Load checkpoint tensors into system RAM first. Moving the complete
            # DiT to a 14 GB T4 before offload hooks are installed can create a
            # needless peak-VRAM allocation during model construction.
            device="cpu",
            dtype=torch.float16,
        )

        # Keep the stock VAE decoder for the first verified shape-generation path.
        # FlashVDM remains disabled until it is tested against this exact local checkpoint.

        free_vram = float(avail.get("free_vram_gb", 0.0))
        offload_threshold_value = self.core.config.get("gpu.enable_cpu_offload_below_vram_gb", 16.0)
        try:
            offload_threshold = float(offload_threshold_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("gpu.enable_cpu_offload_below_vram_gb must be a finite positive number.") from exc
        if not math.isfinite(offload_threshold) or offload_threshold <= 0:
            raise ValueError("gpu.enable_cpu_offload_below_vram_gb must be a finite positive number.")
        low_vram = self.core.config.get("gpu.low_vram_mode", True)
        if not isinstance(low_vram, bool):
            raise ValueError("gpu.low_vram_mode must be true or false.")
        if (low_vram or free_vram < offload_threshold) and hasattr(pipeline, "enable_model_cpu_offload"):
            try:
                pipeline.enable_model_cpu_offload()
                pipeline._redai_cpu_offload = True
                log.info("Enabled Hunyuan3D model CPU offload (free_vram=%.2f GB).", free_vram)
            except Exception as exc:
                log.warning("Could not enable model CPU offload (%s); using stage-level CPU offload.", exc)

        if low_vram and not getattr(pipeline, "_redai_cpu_offload", False):
            # Park weights in System RAM until active inference begins
            _move_pipeline_device(pipeline, "cpu")
        self.core.models.clear_cuda_cache()

        return pipeline

    @staticmethod
    def _unload_pipeline(pipeline: Any) -> None:
        try:
            if hasattr(pipeline, "maybe_free_model_hooks"):
                pipeline.maybe_free_model_hooks()
            _move_pipeline_device(pipeline, "cpu")
        except Exception:
            pass

    def _prepare_image(self, image_path: Path, remove_background: bool) -> Image.Image:
        img = _load_validated_input_image(image_path)
        has_transparency = False
        has_alpha = "A" in img.getbands() or "transparency" in img.info
        if has_alpha:
            img = img.convert("RGBA")
            alpha_min, _ = img.getextrema()[3]
            has_transparency = alpha_min < 250

        if remove_background and not has_transparency:
            try:
                if self._rembg_worker is None:
                    from hy3dshape.rembg import BackgroundRemover

                    self._rembg_worker = BackgroundRemover()
                img = self._rembg_worker(img.convert("RGB"))
            except Exception as exc:
                log.info("BackgroundRemover unavailable (%s); running studio corner-flood matte extractor.", exc)
                img = _extract_studio_matte(img)
        else:
            img = img.convert("RGBA")

        return _center_and_pad_square(img, margin_ratio=0.12)

    def generate(
        self,
        image_path: Path | str,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        octree_resolution: Optional[int] = None,
        num_chunks: Optional[int] = None,
        seed: Optional[int] = None,
        remove_background: Optional[bool] = None,
        process_geometry: bool = True,
        project_colors: bool = False,
        export_formats: Optional[list[str]] = None,
        task_id: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = Path(image_path)
        if not src.is_file():
            raise GenerationError(f"Input image does not exist: {src}", code="MISSING_IMAGE")
        if src.suffix.lower() not in self.ALLOWED_EXTENSIONS:
            raise GenerationError(
                f"Unsupported image extension '{src.suffix}'. Use PNG, JPG, JPEG, or WEBP.",
                code="UNSUPPORTED_IMAGE",
            )

        def _validated_int(name: str, value: Any, default: Any, minimum: int, maximum: int) -> int:
            candidate = default if value is None else value
            try:
                if isinstance(candidate, bool):
                    raise ValueError("boolean is not an integer parameter")
                parsed = int(candidate)
                if isinstance(candidate, float) and not candidate.is_integer():
                    raise ValueError("fractional value")
                if isinstance(candidate, str) and str(parsed) != candidate.strip():
                    raise ValueError("not an integer")
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be an integer.", code="INVALID_GENERATION_PARAMETER") from exc
            if parsed < minimum or parsed > maximum:
                raise GenerationError(
                    f"{name} must be between {minimum} and {maximum}.",
                    code="INVALID_GENERATION_PARAMETER",
                )
            return parsed

        def _validated_float(name: str, value: Any, default: Any, minimum: float, maximum: float) -> float:
            candidate = default if value is None else value
            try:
                import math
                parsed = float(candidate)
            except (TypeError, ValueError, OverflowError) as exc:
                raise GenerationError(f"{name} must be a finite number.", code="INVALID_GENERATION_PARAMETER") from exc
            if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
                raise GenerationError(
                    f"{name} must be between {minimum:g} and {maximum:g}.",
                    code="INVALID_GENERATION_PARAMETER",
                )
            return parsed

        profile_name: Optional[str] = None
        profile_values: Dict[str, Any] = {}
        if profile is not None:
            if not isinstance(profile, str) or not profile.strip():
                raise GenerationError("profile must be a non-empty string.", code="INVALID_GENERATION_PROFILE")
            try:
                profile_name = normalize_profile_name(profile)
                profile_values = resolve_profile(self.core, profile)
            except KeyError as exc:
                raise GenerationError(str(exc), code="INVALID_GENERATION_PROFILE") from exc

        steps_default = profile_values.get("steps", self.core.config.get("image_to_3d.default_steps", 25))
        guidance_default = profile_values.get("guidance", self.core.config.get("image_to_3d.default_guidance", 5.0))
        octree_default = profile_values.get("octree_resolution", self.core.config.get("image_to_3d.default_octree_resolution", 256))
        steps_val = _validated_int("steps", steps, steps_default, 1, 100)
        guidance_val = _validated_float("guidance", guidance, guidance_default, 0.0, 20.0)
        octree_val = _validated_int("octree_resolution", octree_resolution, octree_default, 64, 512)
        chunks_val = _validated_int("num_chunks", num_chunks, self.core.config.get("image_to_3d.default_num_chunks", 8000), 1, 100000)
        seed_val = _validated_int("seed", seed, self.core.config.get("image_to_3d.default_seed", 1234), 0, 4294967295)
        if not isinstance(process_geometry, bool) or not isinstance(project_colors, bool):
            raise GenerationError("process_geometry and project_colors must be booleans.", code="INVALID_GENERATION_PARAMETER")

        if export_formats is None:
            if process_geometry:
                configured_formats = self.core.config.get("geometry.default_export_formats", ["glb", "obj"])
                if not isinstance(configured_formats, (list, tuple)) or not configured_formats:
                    raise GenerationError(
                        "geometry.default_export_formats must be a non-empty list.",
                        code="INVALID_EXPORT_CONFIGURATION",
                    )
                requested_formats = list(configured_formats)
            else:
                requested_formats = ["glb"]
        else:
            if not isinstance(export_formats, (list, tuple)) or not export_formats:
                raise GenerationError("export_formats must be a non-empty list.", code="INVALID_EXPORT_FORMAT")
            requested_formats = list(export_formats)

        if any(not isinstance(item, str) or not item.strip() for item in requested_formats):
            raise GenerationError("Every export format must be a non-empty string.", code="INVALID_EXPORT_FORMAT")
        normalized_formats = [item.strip().lower() for item in requested_formats]
        if len(normalized_formats) != len(set(normalized_formats)):
            raise GenerationError("export_formats must not contain duplicate formats.", code="INVALID_EXPORT_FORMAT")
        supported_formats = {str(item).lower() for item in self.core.geometry.SUPPORTED_FORMATS}
        unsupported = sorted(set(normalized_formats) - supported_formats)
        if unsupported:
            raise GenerationError(
                f"Unsupported export format(s): {', '.join(unsupported)}.",
                code="INVALID_EXPORT_FORMAT",
            )
        if not process_geometry and any(fmt != "glb" for fmt in normalized_formats):
            raise GenerationError(
                "Additional export formats require process_geometry=True.",
                code="INVALID_EXPORT_FORMAT",
            )

        configured_remove_background = self.core.config.get("image_to_3d.enable_background_removal", True)
        if not isinstance(configured_remove_background, bool):
            raise GenerationError(
                "image_to_3d.enable_background_removal must be true or false.",
                code="INVALID_GENERATION_CONFIGURATION",
            )
        if remove_background is not None and not isinstance(remove_background, bool):
            raise GenerationError("remove_background must be a boolean.", code="INVALID_GENERATION_PARAMETER")
        rembg_flag = configured_remove_background if remove_background is None else remove_background

        if task_id:
            self.core.tasks.update_progress(task_id, 15.0, "preparing_image")

        # Decode and validate user input before acquiring the large neural model.
        prep_started = time.perf_counter()
        prepared_image = self._prepare_image(src, rembg_flag)
        prepare_seconds = round(time.perf_counter() - prep_started, 3)

        if task_id:
            self.core.tasks.update_progress(task_id, 30.0, "loading_hunyuan3d")

        t0 = time.perf_counter()
        load_started = t0
        low_vram = self.core.config.get("gpu.low_vram_mode", True)
        unload_after = self.core.config.get(
            "gpu.unload_to_cpu_after_inference",
            self.core.config.get("image_to_3d.unload_to_cpu_after_inference", True),
        )
        if not isinstance(low_vram, bool) or not isinstance(unload_after, bool):
            raise GenerationError(
                "gpu.low_vram_mode and gpu.unload_to_cpu_after_inference must be true or false.",
                code="INVALID_GENERATION_CONFIGURATION",
            )

        with self.core.models.lease(self.MODEL_NAME, require_cuda=True) as pipeline:
            load_seconds = round(time.perf_counter() - load_started, 3)
            reset_gpu_peak()

            def _infer(steps: int, guidance: float, octree_resolution: int, num_chunks: int):
                import torch

                if not getattr(pipeline, "_redai_cpu_offload", False):
                    # The checkpoint is deliberately loaded on CPU. Move it to
                    # CUDA for inference whenever accelerate offload hooks are
                    # not managing device placement, regardless of low-VRAM mode.
                    _move_pipeline_device(pipeline, "cuda")

                gen = torch.Generator(device="cuda").manual_seed(seed_val)
                inf_ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else contextlib.nullcontext()
                with inf_ctx:
                    result = pipeline(
                        image=prepared_image,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        generator=gen,
                        octree_resolution=octree_resolution,
                        num_chunks=num_chunks,
                        output_type="trimesh",
                        enable_pbar=True,
                    )
                mesh = result[0]
                del result
                if isinstance(mesh, (list, tuple)):
                    mesh = mesh[0]
                if not hasattr(mesh, "export"):
                    raise GenerationError(f"Unexpected mesh output type from Hunyuan3D-2.1: {type(mesh).__name__}")
                return mesh

            if task_id:
                self.core.tasks.update_progress(task_id, 55.0, "generating_shape")

            infer_started = time.perf_counter()
            try:
                mesh, recovery_info = self.core.recovery.run_with_gpu_recovery(
                    _infer,
                    {
                        "steps": steps_val,
                        "guidance": guidance_val,
                        "octree_resolution": octree_val,
                        "num_chunks": chunks_val,
                    },
                )
            finally:
                inference_seconds = round(time.perf_counter() - infer_started, 3)
                if (low_vram or unload_after) and not getattr(pipeline, "_redai_cpu_offload", False):
                    # Keep weights warm in CPU RAM while immediately freeing CUDA VRAM after inference
                    _move_pipeline_device(pipeline, "cpu")
                self.core.models.clear_cuda_cache()

        out_dir = self.core.config.path("output_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = self.core.files.sanitize_filename(src.stem, fallback="image")
        requested_stem = f"RED_AI_{safe_stem}_{seed_val}"
        asset_stem = _unique_asset_stem(out_dir, requested_stem)
        raw_glb = out_dir / f"{asset_stem}.glb"

        # Strip tiny isolated Marching Cubes floaters before UVs/export while preserving speed on high-poly meshes
        if len(mesh.faces) <= 80000:
            mesh = self.core.geometry._remove_floaters(mesh, min_face_ratio=0.002)

        # Always generate fast box UV coordinates (~0.16s) so Blender & Material engines receive UVMap immediately
        log.info("Generating fast box UVs for generated mesh (%d faces)...", len(mesh.faces))
        mesh = self.core.geometry.generate_uvs(mesh, allow_xatlas=False)

        log.info("Exporting generated mesh (%d verts, %d faces) to %s", len(mesh.vertices), len(mesh.faces), raw_glb.name)
        mesh.export(str(raw_glb))
        if not raw_glb.is_file() or raw_glb.stat().st_size < 256:
            raise GenerationError("GLB export did not produce a valid file.", code="GLB_EXPORT_FAILED")

        if task_id:
            self.core.tasks.update_progress(task_id, 85.0, "validating_geometry")

        geometry_report = None
        final_path = raw_glb
        exports: Dict[str, Any] = {"glb": {"path": str(raw_glb), "format": "glb", "size_bytes": raw_glb.stat().st_size}}
        if process_geometry:
            log.info("Running fast geometry validation & export (%s)...", ", ".join(normalized_formats))
            geometry_report = self.core.geometry.inspect(mesh, fast=True)
            for ext in normalized_formats:
                if ext == "glb":
                    continue
                target = raw_glb.with_suffix(f".{ext}")
                exports[ext] = self.core.geometry.export_mesh(mesh, target, fmt=ext)

        color_mode = "shape_only_with_uvs"
        if project_colors:
            # Save the background-removed RGBA cutout temporarily so projection uses the clean foreground
            cutout_path = out_dir / f"{asset_stem}_cutout.png"
            prepared_image.save(str(cutout_path))
            proj_glb = out_dir / f"{asset_stem}_colored.glb"
            tex_res = self.core.texture.apply_material(
                mesh_path=raw_glb,
                image_path=cutout_path,
                output_path=proj_glb,
                prefer_hunyuan_paint=False,
                project_image_colors=True,
            )
            final_path = Path(tex_res["glb_path"])
            exports["glb"] = {"path": str(final_path), "format": "glb", "size_bytes": final_path.stat().st_size}
            color_mode = "image_projection_preview"

        elapsed = round(time.perf_counter() - t0, 2)
        timings = {
            "prepare_seconds": prepare_seconds,
            "load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "export_seconds": round(max(0.0, elapsed - load_seconds - inference_seconds), 2),
            "total_seconds": round(prepare_seconds + elapsed, 2),
        }
        performance = performance_summary(
            timings["total_seconds"],
            timings,
            output={
                "file": final_path.name,
                "formats": sorted(exports),
                "size_bytes": final_path.stat().st_size if final_path.is_file() else 0,
                "faces": int(geometry_report.get("faces", len(mesh.faces))) if isinstance(geometry_report, dict) else int(len(mesh.faces)),
                "profile": profile_name,
            },
        )
        log.info(
            "Image-to-3D generation finished in %.2fs (prepare %.2fs, load %.2fs, inference %.2fs, export %.2fs) -> %s",
            timings["total_seconds"], timings["prepare_seconds"], timings["load_seconds"],
            timings["inference_seconds"], timings["export_seconds"], final_path.name,
        )
        self.core.understanding.context.active_image_path = str(src)
        self.core.understanding.context.active_mesh_path = str(final_path)

        asset_record = self.core.library.register_asset(
            name=f"RED_AI_{safe_stem}",
            source_type="image_to_3d",
            mesh_path=final_path,
            input_path=src,
            prompt=f"Image-to-3D from {src.name}",
            metadata={
                "engine": "Hunyuan3D-2.1",
                "color_mode": color_mode,
                "steps": steps_val,
                "guidance": guidance_val,
                "octree_resolution": octree_val,
                "seed": seed_val,
                "profile": profile_name,
                "duration_sec": elapsed,
                "timings": timings,
                "performance": performance,
                "recovery": recovery_info,
                "geometry": geometry_report,
                "exports": exports,
            },
        )
        self.core.logs.record_event("image_to_3d", "generate", "ok", {"asset_id": asset_record["asset_id"], "mesh": str(final_path)})
        record_performance(self.core, "image_to_3d", performance)

        return {
            "asset_id": asset_record["asset_id"],
            "engine": "Hunyuan3D-2.1",
            "color_mode": color_mode,
            "mesh_path": str(final_path),
            "glb_path": str(exports.get("glb", {}).get("path", final_path)),
            "exports": exports,
            "profile": profile_name,
            "duration_sec": elapsed,
            "timings": timings,
            "performance": performance,
            "recovery": recovery_info,
            "geometry": geometry_report,
            "message": (
                f"Generated {final_path.name} in {elapsed}s via Hunyuan3D-2.1 "
                f"(UVMap included; color_mode={color_mode})."
            ),
        }
