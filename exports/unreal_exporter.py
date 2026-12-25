"""Stage 10: Unreal Engine 5.8 Asset Preparation and Export Validation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlsplit

from core.exceptions import ValidationError


def _copy_gltf_dependencies(source_file: Path, destination_dir: Path, resources: list) -> List[str]:
    """Copy local glTF URI resources safely, preserving URI paths in the copied scene."""
    warnings: List[str] = []
    source_root = source_file.parent.resolve()
    destination_root = destination_dir.resolve()
    for resource in resources:
        for item in (resource or []):
            uri = getattr(item, "uri", None)
            if not uri or uri.startswith("data:"):
                continue
            parsed = urlsplit(uri)
            if parsed.scheme or parsed.netloc:
                warnings.append(f"External glTF dependency was not bundled: {uri}")
                continue
            if parsed.query or parsed.fragment:
                raise ValidationError(
                    f"glTF dependency URI query/fragment is unsupported for local bundling: {uri}",
                    code="UE_GLTF_DEPENDENCY",
                )
            decoded_path = unquote(parsed.path)
            uri_path = PurePosixPath(decoded_path)
            relative_path = Path(*uri_path.parts)
            if (
                decoded_path.startswith("/")
                or "\\" in decoded_path
                or relative_path.is_absolute()
                or bool(relative_path.drive)
                or not uri_path.parts
                or ".." in uri_path.parts
            ):
                raise ValidationError(
                    f"Animated glTF dependency path is unsafe: {uri}",
                    code="UE_GLTF_DEPENDENCY",
                )
            source_resource = (source_root / relative_path).resolve()
            destination_resource = (destination_root / relative_path).resolve()
            if (
                not source_resource.is_relative_to(source_root)
                or not destination_resource.is_relative_to(destination_root)
                or not source_resource.is_file()
            ):
                raise ValidationError(
                    f"Animated glTF dependency is missing or outside the source folder: {uri}",
                    code="UE_GLTF_DEPENDENCY",
                )
            destination_resource.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(source_resource, destination_resource)
    return warnings


def _reserve_export_directory(parent: Path, requested_name: str) -> Path:
    """Atomically reserve a unique export folder without overwriting an earlier bundle."""
    parent.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while True:
        name = requested_name if suffix == 1 else f"{requested_name}_{suffix}"
        candidate = parent / name
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


class UnrealExporter:
    """Validates scale, naming, UVs, materials, and exports structured UE 5.8 asset bundles."""

    def __init__(self, core: Any):
        self.core = core

    def normalize_asset_name(self, raw_name: str, asset_type: str = "static_mesh") -> str:
        clean = self.core.files.sanitize_filename(raw_name, fallback="Asset")
        prefix_map = {
            "static_mesh": str(self.core.config.get("unreal.static_mesh_prefix", "SM_")),
            "material": str(self.core.config.get("unreal.material_prefix", "M_")),
            "texture": str(self.core.config.get("unreal.texture_prefix", "T_")),
        }
        prefix = prefix_map.get(asset_type, "SM_")
        if clean.startswith(prefix):
            return clean
        return f"{prefix}{clean}"

    def prepare_asset(
        self,
        mesh_path: Path | str,
        asset_name: Optional[str] = None,
        scale_to_centimeters: bool = False,
        apply_pbr_if_untextured: bool = True,
    ) -> Dict[str, Any]:
        src = Path(mesh_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source mesh not found for Unreal export: {src}")

        geom = self.core.geometry
        mesh = geom.load_mesh(src)
        stats = geom.inspect(mesh)

        if not stats["valid_geometry"]:
            raise ValidationError(
                f"Mesh failed geometry validation before Unreal export: {'; '.join(stats['issues'])}",
                code="UE_INVALID_GEOMETRY",
            )

        # Ensure UV coordinates exist (required by Unreal Engine materials & lightmaps)
        if not stats["has_uvs"]:
            mesh = geom.generate_uvs(mesh)
            stats = geom.inspect(mesh)

        requested_ue_name = self.normalize_asset_name(asset_name or src.stem, "static_mesh")
        unreal_root = self.core.config.path("exports_dir") / "Unreal"
        export_root = _reserve_export_directory(unreal_root, requested_ue_name)
        # The reserved folder name is authoritative for every file and report in this bundle.
        ue_name = export_root.name
        meshes_dir = export_root / "Meshes"
        materials_dir = export_root / "Materials"
        meshes_dir.mkdir(parents=True, exist_ok=False)
        materials_dir.mkdir(parents=True, exist_ok=False)

        warnings: List[str] = list(stats.get("warnings", []))
        extents = stats["extents_m"]
        max_dim = max(extents) if extents else 0.0
        if max_dim < 0.05:
            warnings.append(
                f"Asset extent is very small ({max_dim:.4f} m). Unreal Engine uses centimeters (1 unit = 1 cm); enable 100x scale."
            )
        elif max_dim > 500.0:
            warnings.append(f"Asset extent is very large ({max_dim:.2f} m); verify units before importing into UE 5.8.")

        max_tris = int(self.core.config.get("unreal.max_recommended_triangles", 250000))
        if stats["triangles"] > max_tris:
            warnings.append(
                f"Triangle count ({stats['triangles']}) exceeds recommended budget ({max_tris}); consider Nanite or decimation."
            )

        # Optional UE centimeter scaling for direct GLB meter->cm workflows
        export_mesh_obj = mesh.copy()
        if scale_to_centimeters:
            export_mesh_obj.apply_scale(float(self.core.config.get("unreal.unit_scale_cm", 100.0)))

        glb_path = meshes_dir / f"{ue_name}.glb"
        obj_path = meshes_dir / f"{ue_name}.obj"

        import shutil

        # Detect animations / skins in GLB for UE 5.8 Skeletal vs Static Mesh guidance
        has_animation = False
        has_skin = False
        anim_count = 0
        g_probe = None
        if src.suffix.lower() in {".glb", ".gltf"}:
            try:
                import pygltflib
                g_probe = pygltflib.GLTF2().load(str(src))
                if g_probe is None:
                    raise ValueError("glTF parser returned no document")
                anim_count = len(g_probe.animations or [])
                has_animation = anim_count > 0
                has_skin = len(g_probe.skins or []) > 0
            except Exception as exc:
                # Fail closed: if scene metadata cannot be inspected, a mesh-only
                # re-export could silently discard animation or skin information.
                raise ValidationError(
                    f"Could not inspect glTF animation/skin metadata; refusing a potentially destructive Unreal export: {type(exc).__name__}: {exc}",
                    code="UE_GLTF_INSPECTION_FAILED",
                ) from exc

        # Preserve source glTF scene data whenever it contains a skeleton or animation.
        # Trimesh mesh re-export is intentionally bypassed because it would flatten these tracks.
        preserve_source_scene = bool(has_animation or has_skin)
        scale_applied = bool(scale_to_centimeters and not preserve_source_scene)
        source_scene_path = src
        if preserve_source_scene:
            export_mesh_obj = mesh.copy()
            if scale_to_centimeters:
                warnings.append("Animated/skinned source scene was preserved without mesh re-scaling; use Unreal import scale 100 or Blender FBX preparation.")
            if src.suffix.lower() == ".glb":
                shutil.copy2(src, glb_path)
                source_scene_path = glb_path
            else:
                source_scene_dir = meshes_dir / f"{ue_name}_SourceScene"
                source_scene_dir.mkdir(parents=True, exist_ok=True)
                source_scene_path = source_scene_dir / src.name
                shutil.copy2(src, source_scene_path)
                # Copy local URI dependencies while retaining their encoded URI
                # strings in the scene. Decode only for filesystem access.
                dependency_warnings = _copy_gltf_dependencies(
                    src,
                    source_scene_dir,
                    (getattr(g_probe, "buffers", []) or [], getattr(g_probe, "images", []) or []),
                )
                warnings.extend(dependency_warnings)

        # Detect an existing base-color texture so the optional PBR pass does
        # not overwrite a material that is already textured.
        visual = getattr(mesh, "visual", None)
        material = getattr(visual, "material", None)
        has_albedo_texture = (
            getattr(material, "baseColorTexture", None) is not None
            or getattr(material, "image", None) is not None
            or getattr(visual, "image", None) is not None
        )

        # Copy any generated/baked textures cleanly into Materials/ for UE 5.8 bundle completeness
        copied_textures: Dict[str, str] = {}
        if preserve_source_scene:
            material_info = {
                "material_name": self.normalize_asset_name("SourceScene", "material"),
                "textures": {},
                "source_scene_preserved": True,
                "textures_not_reprocessed": True,
            }
        elif apply_pbr_if_untextured and not has_albedo_texture:
            material_input = src
            scaled_source = None
            if scale_to_centimeters:
                scaled_source = meshes_dir / f".{ue_name}_scaled_source.glb"
                geom.export_mesh(export_mesh_obj, scaled_source, fmt="glb")
                material_input = scaled_source
            try:
                tex_res = self.core.texture.apply_material(
                    mesh_path=material_input,
                    output_path=glb_path,
                    prefer_hunyuan_paint=False,
                    bake_mesh_maps=True,
                    use_blender_bridge=False,
                )
            finally:
                if scaled_source is not None:
                    scaled_source.unlink(missing_ok=True)
            for tkey, tpath in (tex_res.get("texture_maps") or {}).items():
                tp = Path(str(tpath))
                if tp.is_file():
                    dest_tex = materials_dir / f"{self.normalize_asset_name(ue_name + '_' + tkey, 'texture')}{tp.suffix}"
                    shutil.copy2(tp, dest_tex)
                    copied_textures[tkey] = str(dest_tex)
            material_info = {
                "material_name": self.normalize_asset_name(tex_res["preset"], "material"),
                "preset": tex_res["preset"],
                "baked_ao_curvature": bool(tex_res.get("baked_ao_curvature", False)),
                "textures": copied_textures or tex_res["texture_maps"],
            }
        else:
            geom.export_mesh(export_mesh_obj, glb_path, fmt="glb")
            material_info = {
                "material_name": self.normalize_asset_name("Existing" if has_albedo_texture else "Default", "material"),
                "textures": {},
                "existing_albedo_texture_preserved": bool(has_albedo_texture),
            }

        geom.export_mesh(export_mesh_obj, obj_path, fmt="obj")

        # Attempt real FBX export via Blender 5.1 if connected or installed
        fbx_path = meshes_dir / f"{ue_name}.fbx"
        fbx_status: Dict[str, Any] = {"exported": False, "path": None, "reason": None, "animations_included": has_animation}
        try:
            blender_ctrl = self.core.blender_controller
            bridge_connected = blender_ctrl.client.ping(connect_timeout=1.0) is not None
        except Exception as exc:
            blender_ctrl = None
            bridge_connected = False
            fbx_status["reason"] = f"Blender bridge unavailable: {type(exc).__name__}: {exc}"

        if bridge_connected and blender_ctrl is not None:
            # Export to a fresh temporary path so an old FBX cannot be mistaken
            # for the result of this run when Blender reports a partial failure.
            pending_fbx = fbx_path.with_name(f".{fbx_path.stem}.pending.fbx")
            pending_fbx.unlink(missing_ok=True)
            try:
                batch = blender_ctrl.execute_batch(
                    [
                        {"action": "import_asset", "params": {"filepath": str(source_scene_path if preserve_source_scene else glb_path)}},
                        {"action": "prepare_unreal_export", "params": {"asset_name": ue_name}},
                        {"action": "export_asset", "params": {"filepath": str(pending_fbx), "format": "fbx"}},
                    ],
                    save_bundle_if_offline=False,
                )
                results = batch.get("results") or []
                if (
                    not batch.get("executed_live")
                    or batch.get("operation_count") != 3
                    or len(results) != 3
                ):
                    raise RuntimeError("Blender bridge did not execute all three FBX preparation operations live.")
                if not pending_fbx.is_file() or pending_fbx.stat().st_size <= 0:
                    raise RuntimeError("Blender bridge completed its operations but produced no FBX file.")
                pending_fbx.replace(fbx_path)
                fbx_status = {
                    "exported": True,
                    "path": str(fbx_path),
                    "reason": "Exported via Blender FBX bridge; all preparation operations completed live.",
                    "animations_included": has_animation,
                }
            except Exception as exc:
                pending_fbx.unlink(missing_ok=True)
                fbx_status["reason"] = f"Blender FBX export failed: {type(exc).__name__}: {exc}"
        elif not fbx_status["reason"]:
            fbx_status["reason"] = (
                "Blender bridge not connected in this session; GLB & OBJ exported. "
                "Use GLB directly in UE 5.8 Interchange or connect Blender for FBX."
            )

        report = {
            "target_engine": f"Unreal Engine {self.core.config.get('unreal.target_version', '5.8')}",
            "live_unreal_connection": False,
            "live_control_note": "Offline Unreal Engine 5.8 asset validation & export bundle (no live UE Editor RPC).",
            "asset_name": ue_name,
            "recommended_ue_class": "SkeletalMesh + AnimSequence" if (has_skin or has_animation) else "StaticMesh",
            "animation_summary": {"has_animation": has_animation, "animation_tracks": anim_count, "has_skin": has_skin},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_mesh": str(src),
            "export_root": str(export_root),
            "exports": {
                "glb": str(glb_path) if glb_path.is_file() else None,
                "source_scene": str(source_scene_path) if preserve_source_scene else None,
                "obj": str(obj_path),
                "fbx": fbx_status,
            },
            "scale_recommendation": {
                "blender_unit": "meters",
                "unreal_unit": "centimeters",
                "applied_scale_multiplier": 100.0 if scale_applied else 1.0,
                "ue_import_uniform_scale": 1.0 if scale_applied else 100.0,
            },
            "mesh_stats": stats,
            "material_compatibility": material_info,
            "warnings": warnings,
            "import_checklist": [
                f"Import {(source_scene_path if preserve_source_scene else glb_path).name} (or .fbx via Blender) into Content/{ue_name}/.",
                "Enable Import Materials & Textures (ORM/Normal/Albedo included in Materials/).",
                "Enable Import Animations / Skeletal Mesh in UE 5.8 FBX/Interchange if animated." if (has_animation or has_skin) else "Use Static Mesh Interchange pipeline in UE 5.8.",
                "Keep Import Uniform Scale = 100.0 unless exported with scale_to_centimeters=True.",
                "Verify Nanite or LOD0 settings in UE 5.8 Static Mesh Editor.",
            ],
        }

        report_path = export_root / f"{ue_name}_UE58_Report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)
        self.core.logs.record_event("unreal_export", "prepare_asset", "ok", {"asset": ue_name, "glb": str(glb_path)})
        return report
