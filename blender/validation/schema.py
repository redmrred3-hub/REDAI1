"""Stage 8/9: Allowlist validation, parameter checks, and safety gates for Blender 5.1."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, Set

from core.exceptions import SecurityError, ValidationError


ALLOWED_PRIMITIVES: Set[str] = {"cube", "sphere", "cylinder", "cone", "plane", "torus", "monkey"}
ALLOWED_PROP_TYPES: Set[str] = {"barrel", "crate", "pillar", "pedestal", "archway"}
ALLOWED_MODIFIERS: Set[str] = {"subdivide", "bevel", "decimate", "smooth", "solidify", "remesh", "shade_smooth"}
ALLOWED_UV_MODES: Set[str] = {"smart_project", "cube_project", "lightmap_pack"}
ALLOWED_LIGHT_MODES: Set[str] = {"studio_3point", "sun_sky", "cyber_neon", "area", "low_key", "high_key", "cinematic"}
ALLOWED_BAKE_TYPES: Set[str] = {"AO", "NORMAL", "ROUGHNESS", "DIFFUSE", "EMIT", "COMBINED"}
ALLOWED_HOPS_OPS: Set[str] = {"sharpen", "bevel_finish", "weighted_normals", "mirror", "array", "solidify", "clean_mesh", "smart_apply"}
ALLOWED_BC_OPS: Set[str] = {"box_cut", "circle_cut", "ngon_cut", "slice_cut", "inset_cut"}
ALLOWED_IMPORT_EXTS: Set[str] = {".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply"}
ALLOWED_EXPORT_EXTS: Set[str] = {"glb", "fbx", "obj", "stl"}
ALLOWED_RENDER_EXTS: Set[str] = {".png", ".jpg", ".jpeg"}

ACTION_SPECS: Dict[str, Dict[str, Any]] = {
    "ping": {"destructive": False, "description": "Check Blender bridge liveness and version."},
    "inspect_addons": {"destructive": False, "description": "List installed Blender add-ons (Hard Ops, Boxcutter, Rigify)."},
    "inspect_scene": {"destructive": False, "description": "Return objects, poly counts, materials, lights, and cameras."},
    "undo_step": {"destructive": False, "description": "Undo 1..10 recent Blender steps."},
    "create_primitive": {"destructive": False, "description": "Create a Blender primitive mesh."},
    "build_wooden_table": {"destructive": False, "description": "Build a multi-part procedural wooden table in Blender."},
    "build_procedural_prop": {"destructive": False, "description": "Build a multi-part barrel, crate, pillar, pedestal, or archway in Blender."},
    "import_asset": {"destructive": False, "description": "Import a validated 3D asset file into the Blender scene."},
    "animate_object": {"destructive": False, "description": "Create general non-character object transform keyframes."},
    "transform_object": {"destructive": False, "description": "Translate, rotate, or scale a named or active object."},
    "modify_geometry": {"destructive": False, "description": "Apply safe geometry modifiers (subdivide, bevel, decimate, etc.)."},
    "cleanup_mesh": {"destructive": False, "description": "Merge duplicate vertices, remove loose/degenerate geometry, fix normals, and shade smooth."},
    "hardops_workflow": {"destructive": False, "description": "Hard Ops bevel finish, sharpen, weighted normals, mirror, array, solidify, clean, or apply."},
    "boxcutter_workflow": {"destructive": False, "description": "Boxcutter boolean box/circle/ngon/slice/inset cuts with optional array & bevel."},
    "create_pbr_material": {"destructive": False, "description": "Create a Principled BSDF material compatible with Blender 5.1."},
    "apply_pbr_textures": {"destructive": False, "description": "Wire generated PBR image maps into a Principled BSDF material."},
    "apply_image_texture": {"destructive": False, "description": "Create a Principled BSDF image-texture material from a reference image and assign it."},
    "assign_material": {"destructive": False, "description": "Assign an existing material to an object."},
    "unwrap_uvs": {"destructive": False, "description": "Unwrap mesh UVs using Smart UV Project, Cube Project, or Lightmap Pack."},
    "bake_textures": {"destructive": False, "description": "Bake Cycles AO, Normal, Roughness, Diffuse, or Combined PNG maps."},
    "setup_camera": {"destructive": False, "description": "Add or configure a scene camera."},
    "setup_lighting": {"destructive": False, "description": "Create studio, sun/sky, or cyber-neon lighting rigs."},
    "render_preview": {"destructive": False, "description": "Render an EEVEE/Cycles PNG preview of the scene."},
    "organize_scene": {"destructive": False, "description": "Organize collections, apply transforms, and rename objects."},
    "export_asset": {"destructive": False, "description": "Export selected or active assets to FBX, GLB, OBJ, or STL."},
    "delete_object": {"destructive": True, "description": "Delete a specific object (requires explicit confirmation)."},
    "clear_scene": {"destructive": True, "description": "Remove all objects in the scene (requires explicit confirmation)."},
}


def validate_blender_operation(
    op: Dict[str, Any],
    allowed_roots: Iterable[Path] | None = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Validate a single Blender operation against the strict allowlist and safety rules."""
    if not isinstance(op, dict):
        raise ValidationError("Blender operation must be a dictionary.", code="INVALID_BLENDER_OP")

    action = str(op.get("action", "")).strip()
    if action not in ACTION_SPECS:
        raise SecurityError(
            f"Blender action '{action}' is not in the RED AI allowlist.",
            code="DISALLOWED_BLENDER_ACTION",
        )

    spec = ACTION_SPECS[action]
    params = dict(op.get("params") or {})

    # Block any attempt to smuggle executable code or shell payloads
    for forbidden_key in ("code", "script", "python", "eval", "exec", "command", "shell"):
        if forbidden_key in params or forbidden_key in op:
            raise SecurityError(
                f"Arbitrary code/command field '{forbidden_key}' is forbidden in Blender operations.",
                code="UNSAFE_BLENDER_PAYLOAD",
            )

    if spec["destructive"] and not (confirm_destructive or bool(op.get("confirmed", False))):
        raise SecurityError(
            f"Destructive Blender action '{action}' requires explicit user confirmation.",
            code="CONFIRMATION_REQUIRED",
        )

    if action == "create_primitive":
        prim = str(params.get("primitive", "cube")).lower()
        if prim not in ALLOWED_PRIMITIVES:
            raise ValidationError(f"Unsupported primitive '{prim}'.", code="INVALID_PRIMITIVE")
        params["primitive"] = prim
        size = float(params.get("size", 2.0))
        if not (0.001 <= size <= 1000.0):
            raise ValidationError("Primitive size must be between 0.001 and 1000.0 meters.", code="INVALID_PARAM")
        params["size"] = size
        if "scale" in params:
            sc = [float(v) for v in params["scale"]]
            if len(sc) != 3 or any(not (0.001 <= v <= 1000.0) for v in sc):
                raise ValidationError("Primitive scale must be 3 positive finite numbers [0.001..1000].", code="INVALID_PARAM")
            params["scale"] = sc

    elif action == "build_wooden_table":
        for dim_key, dflt in (("width_m", 1.8), ("depth_m", 0.95), ("height_m", 0.76)):
            val = float(params.get(dim_key, dflt))
            if not (0.15 <= val <= 20.0):
                raise ValidationError(f"Table '{dim_key}' must be between 0.15 and 20.0 meters.", code="INVALID_PARAM")
            params[dim_key] = val
        legs = int(params.get("legs", 4))
        if legs not in (1, 2, 3, 4, 6):
            raise ValidationError("Table leg count must be 1, 2, 3, 4, or 6.", code="INVALID_PARAM")
        params["legs"] = legs

    elif action == "build_procedural_prop":
        prop_type = str(params.get("prop_type", "crate")).lower()
        if prop_type not in ALLOWED_PROP_TYPES:
            raise ValidationError(f"Unsupported procedural prop '{prop_type}'.", code="INVALID_PROP")
        params["prop_type"] = prop_type
        scale = float(params.get("scale", 1.0))
        if not (0.05 <= scale <= 100.0):
            raise ValidationError("Prop scale must be between 0.05 and 100.0.", code="INVALID_PARAM")
        params["scale"] = scale

    elif action == "animate_object":
        object_name = str(params.get("object_name", "")).strip()
        if not object_name:
            raise ValidationError("animate_object requires object_name.", code="MISSING_OBJECT")
        keyframes = params.get("keyframes")
        if not isinstance(keyframes, list) or not keyframes or len(keyframes) > 1000:
            raise ValidationError("animate_object requires 1..1000 keyframes.", code="INVALID_KEYFRAMES")
        normalized = []
        previous_frame = -1
        for item in keyframes:
            if not isinstance(item, dict):
                raise ValidationError("Each animation keyframe must be an object.", code="INVALID_KEYFRAMES")
            frame = item.get("frame")
            if isinstance(frame, bool) or not isinstance(frame, int) or not (0 <= frame <= 100000):
                raise ValidationError("Animation frame must be an integer between 0 and 100000.", code="INVALID_KEYFRAMES")
            if frame <= previous_frame:
                raise ValidationError("Animation keyframes must be ordered by strictly increasing frame.", code="INVALID_KEYFRAMES")
            previous_frame = frame
            key = {"frame": frame}
            for field, limit in (("location", 100000.0), ("rotation_deg", 360000.0), ("scale", 200.0)):
                if field not in item:
                    continue
                values = item[field]
                if not isinstance(values, (list, tuple)) or len(values) != 3:
                    raise ValidationError(f"Animation {field} must contain exactly three numbers.", code="INVALID_KEYFRAMES")
                try:
                    values = [float(v) for v in values]
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValidationError(f"Animation {field} must contain finite numbers.", code="INVALID_KEYFRAMES") from exc
                if any(not math.isfinite(v) or abs(v) > limit for v in values):
                    raise ValidationError(f"Animation {field} contains an out-of-range value.", code="INVALID_KEYFRAMES")
                if field == "scale" and any(abs(v) < 0.005 for v in values):
                    raise ValidationError("Animation scale components must have magnitude >= 0.005.", code="INVALID_KEYFRAMES")
                key[field] = values
            if len(key) == 1:
                raise ValidationError("Each keyframe must contain location, rotation_deg, or scale.", code="INVALID_KEYFRAMES")
            normalized.append(key)
        params["object_name"] = object_name
        params["keyframes"] = normalized

    elif action == "transform_object":
        vector_limits = {
            "location": (100000.0, "Transform location components must be finite and within +/-100000 meters."),
            "rotation_deg": (360000.0, "Transform rotation_deg components must be finite and within +/-360000 degrees."),
        }
        for key, (limit, message) in vector_limits.items():
            if key not in params:
                continue
            raw_values = params[key]
            if not isinstance(raw_values, (list, tuple)) or len(raw_values) != 3:
                raise ValidationError(f"Transform {key} must contain exactly 3 numeric components.", code="INVALID_PARAM")
            if any(isinstance(value, bool) for value in raw_values):
                raise ValidationError(message, code="INVALID_PARAM")
            try:
                values = [float(value) for value in raw_values]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError(message, code="INVALID_PARAM") from exc
            if any(not math.isfinite(value) or abs(value) > limit for value in values):
                raise ValidationError(message, code="INVALID_PARAM")
            params[key] = values
        if "scale" in params:
            raw_scale = params["scale"]
            if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != 3 or any(isinstance(value, bool) for value in raw_scale):
                raise ValidationError("Transform scale must contain 3 finite components within [0.005..200.0].", code="INVALID_PARAM")
            try:
                sc = [float(v) for v in raw_scale]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError("Transform scale must contain 3 finite components within [0.005..200.0].", code="INVALID_PARAM") from exc
            if any(not math.isfinite(v) or not (0.005 <= abs(v) <= 200.0) for v in sc):
                raise ValidationError("Transform scale components must be finite and within [0.005..200.0].", code="INVALID_PARAM")
            params["scale"] = sc
        relative = params.get("relative", False)
        if not isinstance(relative, bool):
            raise ValidationError("Transform relative must be a boolean.", code="INVALID_PARAM")
        params["relative"] = relative

    elif action == "modify_geometry":
        mod = str(params.get("operation", "subdivide")).lower()
        if mod not in ALLOWED_MODIFIERS:
            raise ValidationError(f"Unsupported geometry operation '{mod}'.", code="INVALID_MODIFIER")
        params["operation"] = mod
        if "width" in params:
            w = float(params["width"])
            if not (0.0005 <= w <= 0.5):
                raise ValidationError("Bevel width must be between 0.0005 and 0.5 meters.", code="INVALID_PARAM")
            params["width"] = w
        if "segments" in params:
            params["segments"] = max(1, min(12, int(params["segments"])))
        if "levels" in params:
            params["levels"] = max(1, min(4, int(params["levels"])))
        if "ratio" in params:
            r = float(params["ratio"])
            if not (0.05 <= r <= 1.0):
                raise ValidationError("Decimate ratio must be between 0.05 and 1.0.", code="INVALID_PARAM")
            params["ratio"] = r

    elif action == "cleanup_mesh":
        merge_distance = float(params.get("merge_distance", 0.0005))
        if not math.isfinite(merge_distance) or not (0.0 <= merge_distance <= 0.1):
            raise ValidationError("cleanup_mesh merge_distance must be between 0.0 and 0.1 meters.", code="INVALID_PARAM")
        params["merge_distance"] = merge_distance
        for key in ("fix_normals", "remove_loose", "remove_degenerate", "shade_smooth"):
            value = params.get(key, True)
            if not isinstance(value, bool):
                raise ValidationError(f"cleanup_mesh {key} must be a boolean.", code="INVALID_PARAM")
            params[key] = value
        auto_smooth = float(params.get("auto_smooth_deg", 35.0))
        if not math.isfinite(auto_smooth) or not (0.0 <= auto_smooth <= 180.0):
            raise ValidationError("cleanup_mesh auto_smooth_deg must be between 0 and 180.", code="INVALID_PARAM")
        params["auto_smooth_deg"] = auto_smooth

    elif action == "create_pbr_material":
        presets = {"custom", "metal", "plastic", "rubber", "wood", "ceramic", "glass", "emissive"}
        preset = str(params.get("preset", "custom")).lower()
        if preset not in presets:
            raise ValidationError(f"Unsupported PBR material preset '{preset}'.", code="INVALID_MATERIAL_PRESET")
        params["preset"] = preset
        if "base_color" in params:
            color = [float(v) for v in params["base_color"]]
            if len(color) != 4 or any(not math.isfinite(v) or not (0.0 <= v <= 1.0) for v in color):
                raise ValidationError("Material base_color must contain four RGBA values in [0, 1].", code="INVALID_PARAM")
            params["base_color"] = color
        if "emission_color" in params:
            color = [float(v) for v in params["emission_color"]]
            if len(color) != 4 or any(not math.isfinite(v) or not (0.0 <= v <= 1.0) for v in color):
                raise ValidationError("Material emission_color must contain four RGBA values in [0, 1].", code="INVALID_PARAM")
            params["emission_color"] = color
        for key in ("roughness", "metallic", "specular", "transmission"):
            if key in params:
                value = float(params[key])
                if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                    raise ValidationError(f"Material {key} must be between 0.0 and 1.0.", code="INVALID_PARAM")
                params[key] = value
        if "emission_strength" in params:
            strength = float(params["emission_strength"])
            if not math.isfinite(strength) or strength < 0:
                raise ValidationError("Material emission strength must be finite and non-negative.", code="INVALID_PARAM")
            params["emission_strength"] = min(50.0, strength)

    elif action == "apply_pbr_textures":
        object_name = str(params.get("object_name", "")).strip()
        maps = params.get("maps")
        if not object_name:
            raise ValidationError("apply_pbr_textures requires object_name.", code="MISSING_OBJECT")
        if not isinstance(maps, dict) or not maps:
            raise ValidationError("apply_pbr_textures requires a maps dictionary.", code="MISSING_TEXTURE_MAPS")
        allowed_maps = {"albedo", "roughness", "metallic", "normal", "ao"}
        unknown = set(maps) - allowed_maps
        if unknown:
            raise ValidationError(f"Unsupported PBR map(s): {', '.join(sorted(unknown))}.", code="INVALID_TEXTURE_MAP")
        if "albedo" not in maps and "normal" not in maps and "roughness" not in maps and "metallic" not in maps:
            raise ValidationError("At least one shader map (albedo, roughness, metallic, normal) is required.", code="MISSING_TEXTURE_MAPS")
        clean_maps = {}
        for map_name, raw_path in maps.items():
            path = Path(str(raw_path)).resolve()
            if path.suffix.lower() != ".png" or not path.is_file():
                raise ValidationError(f"PBR {map_name} map must be an existing PNG file.", code="INVALID_TEXTURE_PATH")
            if allowed_roots:
                roots = [Path(root).resolve() for root in allowed_roots]
                if not any(_is_within(path, root) for root in roots):
                    raise SecurityError(f"PBR texture outside allowed roots: {path}", code="PATH_TRAVERSAL_BLOCKED")
            clean_maps[map_name] = str(path)
        params["object_name"] = object_name
        params["maps"] = clean_maps
        params["material_name"] = str(params.get("material_name", "")).strip()

    elif action == "apply_image_texture":
        object_name = str(params.get("object_name", "")).strip()
        if not object_name:
            raise ValidationError("apply_image_texture requires object_name.", code="MISSING_OBJECT")
        image = params.get("image")
        allowed_exts = {".png", ".jpg", ".jpeg", ".webp"}
        if isinstance(image, dict):
            if not image.get("data_base64"):
                raise ValidationError("apply_image_texture image transfer requires data_base64.", code="MISSING_TEXTURE_IMAGE")
            filename = Path(str(image.get("filename") or "reference.png")).name
            if Path(filename).suffix.lower() not in allowed_exts:
                raise ValidationError("Reference texture image must be PNG, JPG, JPEG, or WEBP.", code="INVALID_TEXTURE_IMAGE")
            params["image"] = {"filename": filename, "data_base64": str(image["data_base64"])}
        elif image:
            image_path = Path(str(image)).resolve()
            if image_path.suffix.lower() not in allowed_exts or not image_path.is_file():
                raise ValidationError("Reference texture image must be an existing PNG, JPG, JPEG, or WEBP file.", code="INVALID_TEXTURE_IMAGE")
            if allowed_roots:
                roots = [Path(root).resolve() for root in allowed_roots]
                if not any(_is_within(image_path, root) for root in roots):
                    raise SecurityError(f"Reference texture image outside allowed roots: {image_path}", code="PATH_TRAVERSAL_BLOCKED")
            params["image"] = str(image_path)
        else:
            raise ValidationError("apply_image_texture requires an image path or transfer payload.", code="MISSING_TEXTURE_IMAGE")
        params["object_name"] = object_name
        params["material_name"] = str(params.get("material_name", "")).strip()
        projection = str(params.get("projection", "uv")).lower()
        params["projection"] = projection if projection in {"uv", "box"} else "uv"
        if "roughness" in params:
            value = float(params["roughness"])
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValidationError("apply_image_texture roughness must be between 0.0 and 1.0.", code="INVALID_PARAM")
            params["roughness"] = value

    elif action == "unwrap_uvs":
        mode = str(params.get("mode", "smart_project")).lower()
        if mode not in ALLOWED_UV_MODES:
            raise ValidationError(f"Unsupported UV unwrap mode '{mode}'.", code="INVALID_UV_MODE")
        params["mode"] = mode

    elif action == "setup_camera":
        if "lens_mm" in params:
            lens = float(params["lens_mm"])
            if not (10.0 <= lens <= 250.0):
                raise ValidationError("Camera focal length must be between 10mm and 250mm.", code="INVALID_PARAM")
            params["lens_mm"] = lens
        if "lens_type" in params:
            lt = str(params["lens_type"]).upper()
            params["lens_type"] = lt if lt in {"PERSP", "ORTHO"} else "PERSP"

    elif action == "setup_lighting":
        rig = str(params.get("rig", "studio_3point")).lower()
        if rig not in ALLOWED_LIGHT_MODES:
            raise ValidationError(f"Unsupported lighting rig '{rig}'.", code="INVALID_LIGHT_RIG")
        params["rig"] = rig
        if "energy" in params:
            en = float(params["energy"])
            if not (0.1 <= en <= 100000.0):
                raise ValidationError("Lighting energy must be between 0.1 and 100000.0.", code="INVALID_PARAM")
            params["energy"] = en

    elif action == "import_asset":
        raw_path = params.get("filepath")
        if not raw_path:
            raise ValidationError("import_asset requires 'filepath'.", code="MISSING_FILEPATH")
        p = Path(str(raw_path)).resolve()
        if p.suffix.lower() not in ALLOWED_IMPORT_EXTS:
            raise ValidationError(f"Unsupported import format '{p.suffix}'.", code="INVALID_IMPORT_FORMAT")
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(p, root) for root in roots):
                raise SecurityError(f"Import path outside allowed roots: {p}", code="PATH_TRAVERSAL_BLOCKED")
        params["filepath"] = str(p)

    elif action == "export_asset":
        fmt = str(params.get("format", "glb")).lower().lstrip(".")
        if fmt not in ALLOWED_EXPORT_EXTS:
            raise ValidationError(f"Unsupported Blender export format '{fmt}'.", code="INVALID_EXPORT_FORMAT")
        raw_out = params.get("filepath")
        if not raw_out:
            raise ValidationError("export_asset requires 'filepath'.", code="MISSING_FILEPATH")
        out_p = Path(str(raw_out)).resolve()
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(out_p, root) for root in roots):
                raise SecurityError(f"Export path outside allowed roots: {out_p}", code="PATH_TRAVERSAL_BLOCKED")
        params["format"] = fmt
        params["filepath"] = str(out_p)
        if "selected_only" in params and not isinstance(params["selected_only"], bool):
            raise ValidationError("export_asset selected_only must be a boolean.", code="INVALID_PARAM")
        if params.get("object_name") is not None:
            object_name = str(params["object_name"]).strip()
            if not object_name or len(object_name) > 128:
                raise ValidationError("export_asset object_name must be 1..128 characters.", code="INVALID_PARAM")
            params["object_name"] = object_name

    elif action == "bake_textures":
        raw_dir = params.get("output_dir")
        if not raw_dir:
            raise ValidationError("bake_textures requires 'output_dir'.", code="MISSING_FILEPATH")
        out_dir = Path(str(raw_dir)).resolve()
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(out_dir, root) for root in roots):
                raise SecurityError(f"Bake output directory outside allowed roots: {out_dir}", code="PATH_TRAVERSAL_BLOCKED")
        raw_types = params.get("bake_types", ["AO", "NORMAL"])
        if raw_types is None:
            raw_types = ["AO", "NORMAL"]
        if not isinstance(raw_types, (list, tuple)) or not raw_types:
            raise ValidationError("bake_types must be a non-empty list.", code="INVALID_BAKE_TYPE")
        clean_types = [str(t).upper() for t in raw_types]
        invalid_types = sorted(set(clean_types) - ALLOWED_BAKE_TYPES)
        if invalid_types:
            raise ValidationError(
                f"Unsupported bake type(s): {', '.join(invalid_types)}. Allowed: {', '.join(sorted(ALLOWED_BAKE_TYPES))}.",
                code="INVALID_BAKE_TYPE",
            )
        clean_types = list(dict.fromkeys(clean_types))
        params["output_dir"] = str(out_dir)
        params["bake_types"] = clean_types
        params["resolution"] = max(128, min(2048, int(params.get("resolution", 1024))))
        params["samples"] = max(4, min(256, int(params.get("samples", 32))))
        params["margin"] = max(1, min(64, int(params.get("margin", 8))))
        params["wire_material"] = bool(params.get("wire_material", True))

    elif action == "hardops_workflow":
        wf = str(params.get("operation", "sharpen")).lower()
        if wf not in ALLOWED_HOPS_OPS:
            raise ValidationError(f"Unsupported Hard Ops workflow '{wf}'.", code="INVALID_HOPS_OP")
        params["operation"] = wf
        params["width"] = max(0.0005, min(0.5, float(params.get("width", 0.02))))
        params["segments"] = max(1, min(8, int(params.get("segments", 3))))
        params["prefer_addon"] = bool(params.get("prefer_addon", True))

    elif action == "boxcutter_workflow":
        wf = str(params.get("operation", "box_cut")).lower()
        if wf not in ALLOWED_BC_OPS:
            raise ValidationError(f"Unsupported Boxcutter workflow '{wf}'.", code="INVALID_BC_OP")
        params["operation"] = wf
        params["count"] = max(1, min(16, int(params.get("count", 1))))
        params["segments"] = max(3, min(64, int(params.get("segments", 24))))
        params["bevel_after"] = bool(params.get("bevel_after", True))
        params["apply_cut"] = bool(params.get("apply_cut", False))
        params["prefer_addon"] = bool(params.get("prefer_addon", True))

    elif action == "render_preview":
        raw_fp = params.get("filepath")
        if not raw_fp:
            raise ValidationError("render_preview requires 'filepath'.", code="MISSING_FILEPATH")
        rp = Path(str(raw_fp)).resolve()
        if rp.suffix.lower() not in ALLOWED_RENDER_EXTS:
            raise ValidationError("render_preview filepath must end in .png, .jpg, or .jpeg.", code="INVALID_EXPORT_FORMAT")
        if allowed_roots:
            roots = [Path(r).resolve() for r in allowed_roots]
            if not any(_is_within(rp, root) for root in roots):
                raise SecurityError(f"Render output outside allowed roots: {rp}", code="PATH_TRAVERSAL_BLOCKED")
        params["filepath"] = str(rp)
        params["resolution"] = max(128, min(2048, int(params.get("resolution", 768))))
        params["samples"] = max(1, min(128, int(params.get("samples", 16))))

    elif action == "undo_step":
        params["steps"] = max(1, min(10, int(params.get("steps", 1))))

    return {"action": action, "params": params, "destructive": spec["destructive"]}


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False
