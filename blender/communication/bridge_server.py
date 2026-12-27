"""Blender 5.1 Safe Socket Bridge Server (runs inside Blender's Python 3.13+ runtime).

Launch headless or GUI inside Blender 5.1+:
    blender --background --python blender/communication/bridge_server.py
    blender --python blender/communication/bridge_server.py
"""
from __future__ import annotations

import base64
import hmac
import json
import math
import os
from pathlib import Path
import queue
import socket
import threading
import tempfile
import traceback
from typing import Any, Dict, List, Optional

ALLOWED_ACTIONS = {
    "ping",
    "inspect_addons",
    "inspect_scene",
    "undo_step",
    "create_primitive",
    "build_wooden_table",
    "build_procedural_prop",
    "import_asset",
    "transform_object",
    "modify_geometry",
    "cleanup_mesh",
    "hardops_workflow",
    "boxcutter_workflow",
    "create_pbr_material",
    "apply_pbr_textures",
    "assign_material",
    "unwrap_uvs",
    "bake_textures",
    "create_armature",
    "animate_object",
    "apply_animation_clip",
    "bake_animation",
    "bake_export_character_animation",
    "setup_camera",
    "setup_lighting",
    "render_preview",
    "organize_scene",
    "prepare_unreal_export",
    "export_asset",
    "delete_object",
    "clear_scene",
}

_MODIFIER_RANK = {
    "ARRAY": 10,
    "SOLIDIFY": 15,
    "MIRROR": 20,
    "SUBSURF": 25,
    "BOOLEAN": 40,
    "BEVEL": 70,
    "EDGE_SPLIT": 80,
    "WEIGHTED_NORMAL": 90,
}


def _view3d_override(bpy):
    import contextlib

    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return contextlib.nullcontext()
    for win in wm.windows:
        screen = win.screen
        for area in screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                kwargs: Dict[str, Any] = {"window": win, "screen": screen, "area": area}
                if region is not None:
                    kwargs["region"] = region
                if bpy.context.active_object is not None:
                    kwargs["active_object"] = bpy.context.active_object
                return bpy.context.temp_override(**kwargs)
    return contextlib.nullcontext()


def _push_undo(bpy, label: str) -> None:
    if not getattr(bpy.app, "background", True):
        try:
            bpy.ops.ed.undo_push(message=label[:60])
        except Exception:
            pass


def _ensure_object_mode(bpy) -> None:
    obj = bpy.context.active_object
    if obj is not None and getattr(obj, "mode", "OBJECT") != "OBJECT":
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode="OBJECT")


def _ensure_modifier_order(obj) -> List[str]:
    if obj is None or not getattr(obj, "modifiers", None):
        return []
    order = [m.name for m in sorted(obj.modifiers, key=lambda m: _MODIFIER_RANK.get(m.type, 50))]
    for dst_idx, name in enumerate(order):
        src_idx = next((i for i, m in enumerate(obj.modifiers) if m.name == name), dst_idx)
        if src_idx != dst_idx and hasattr(obj.modifiers, "move"):
            obj.modifiers.move(src_idx, dst_idx)
    return [m.name for m in obj.modifiers]


def _apply_auto_smooth(bpy, obj, auto_smooth_deg: float = 35.0) -> None:
    if obj is None or obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(auto_smooth_deg)
    elif hasattr(bpy.ops.object, "shade_smooth_by_angle"):
        try:
            bpy.context.view_layer.objects.active = obj
            with _view3d_override(bpy):
                bpy.ops.object.shade_smooth_by_angle(angle=math.radians(auto_smooth_deg))
        except Exception:
            pass


def _try_addon_operator(bpy, namespace: str, candidates: List[str]) -> Optional[str]:
    ns = getattr(bpy.ops, namespace, None)
    if ns is None:
        return None
    for op_name in candidates:
        op = getattr(ns, op_name, None)
        if op is None:
            continue
        try:
            with _view3d_override(bpy):
                res = op("EXEC_DEFAULT")
            if isinstance(res, set) and ("FINISHED" in res or "RUNNING_MODAL" not in res):
                return f"{namespace}.{op_name}"
        except Exception:
            continue
    return None


def _set_principled_input(bsdf, names: List[str], value: Any) -> bool:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def _action_fcurves(action) -> list:
    """F-curves of an action. Blender 5 removed Action.fcurves in favour of slotted channelbags."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [curve for layer in action.layers for strip in layer.strips
            for bag in strip.channelbags for curve in bag.fcurves]


def _resolve_object(bpy, name: Optional[str]):
    """Resolve an explicitly named object exactly; never silently retarget edits.

    Contextual fallback is allowed only when the caller omitted a target name.
    A misspelled or stale explicit name returns None so the action can fail
    safely instead of modifying whichever object happens to be active.
    """
    if name is not None and str(name).strip():
        exact_name = str(name).strip()
        return bpy.data.objects.get(exact_name)
    if bpy.context.active_object is not None:
        return bpy.context.active_object
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    return meshes[-1] if meshes else None

def _associated_armature(obj):
    """Return only an armature explicitly associated with a mesh object."""
    if obj is None:
        return None
    parent = getattr(obj, "parent", None)
    if parent is not None and getattr(parent, "type", None) == "ARMATURE":
        return parent
    for modifier in getattr(obj, "modifiers", ()):
        if getattr(modifier, "type", None) == "ARMATURE":
            armature = getattr(modifier, "object", None)
            if armature is not None and getattr(armature, "type", None) == "ARMATURE":
                return armature
    return None


def _select_only(bpy, obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    if obj is not None:
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj


def execute_bpy_action(action: str, params: Dict[str, Any], confirmed: bool = False) -> Dict[str, Any]:
    import bpy
    try:
        import mathutils
    except ImportError:
        mathutils = None

    if action not in ALLOWED_ACTIONS:
        return {"ok": False, "error": f"Disallowed action: {action}"}

    for bad in ("code", "script", "python", "eval", "exec", "command", "shell"):
        if bad in params:
            return {"ok": False, "error": f"Forbidden parameter '{bad}'"}

    if action == "ping":
        return {
            "ok": True,
            "blender_version": ".".join(map(str, bpy.app.version)),
            "scene": bpy.context.scene.name,
            "object_count": len(bpy.data.objects),
            "actions_count": len(bpy.data.actions),
        }

    if action == "inspect_addons":
        import addon_utils

        addons = []
        hops_ok = False
        bc_ok = False
        rigify_ok = False
        for mod in addon_utils.modules():
            mname = getattr(mod, "__name__", "")
            info = getattr(mod, "bl_info", {}) or {}
            loaded, enabled = addon_utils.check(mname)
            low_m = (mname + " " + str(info.get("name", ""))).lower()
            if enabled:
                if "hardops" in low_m or "hops" in low_m or "hard ops" in low_m:
                    hops_ok = True
                if "boxcutter" in low_m:
                    bc_ok = True
                if "rigify" in low_m:
                    rigify_ok = True
            addons.append({"module": mname, "name": info.get("name", mname), "enabled": bool(enabled), "loaded": bool(loaded)})
        return {
            "ok": True,
            "blender_version": ".".join(map(str, bpy.app.version)),
            "hops_available": hops_ok or hasattr(bpy.ops, "hops") or hasattr(bpy.ops, "hardops"),
            "boxcutter_available": bc_ok or hasattr(bpy.ops, "bc"),
            "rigify_available": rigify_ok,
            "enabled_addons": [a["name"] for a in addons if a["enabled"]],
        }

    if action == "undo_step":
        steps = max(1, min(10, int(params.get("steps", 1))))
        done = 0
        for _ in range(steps):
            try:
                if "FINISHED" in bpy.ops.ed.undo():
                    done += 1
            except Exception:
                break
        return {"ok": True, "undone": done}

    _push_undo(bpy, f"RED AI: {action}")

    if action == "inspect_scene":
        active_obj = bpy.context.active_object
        scene = bpy.context.scene
        objects = []
        cameras = []
        lights = []
        for obj in bpy.data.objects:
            info = {
                "name": obj.name,
                "type": obj.type,
                "location": [round(float(v), 4) for v in obj.location],
                "rotation_deg": [round(float(math.degrees(v)), 2) for v in obj.rotation_euler],
                "scale": [round(float(v), 4) for v in obj.scale],
                "dimensions": [round(float(v), 4) for v in obj.dimensions],
                "collections": [c.name for c in getattr(obj, "users_collection", [])],
            }
            if obj.type == "MESH" and obj.data:
                info["vertices"] = len(obj.data.vertices)
                info["polygons"] = len(obj.data.polygons)
                info["uv_layers"] = [uv.name for uv in obj.data.uv_layers]
                info["materials"] = [m.name for m in obj.data.materials if m]
                info["modifiers"] = [{"name": m.name, "type": m.type} for m in getattr(obj, "modifiers", [])]
            elif obj.type == "CAMERA" and obj.data:
                cam_info = {"name": obj.name, "lens_mm": round(float(obj.data.lens), 2), "lens_type": getattr(obj.data, "type", "PERSP")}
                cameras.append(cam_info)
                info.update(cam_info)
            elif obj.type == "LIGHT" and obj.data:
                lt_info = {"name": obj.name, "light_type": obj.data.type, "energy": round(float(obj.data.energy), 2)}
                lights.append(lt_info)
                info.update(lt_info)
            objects.append(info)
        return {
            "ok": True,
            "blender_version": ".".join(map(str, bpy.app.version)),
            "unit_scale": scene.unit_settings.scale_length,
            "render_engine": scene.render.engine,
            "render_settings": {
                "engine": scene.render.engine,
                "resolution_x": int(scene.render.resolution_x),
                "resolution_y": int(scene.render.resolution_y),
                "active_camera": scene.camera.name if scene.camera else None,
            },
            "active_object": active_obj.name if active_obj else None,
            "selected_objects": [o.name for o in bpy.context.selected_objects],
            "collections": [c.name for c in bpy.data.collections],
            "materials": [m.name for m in bpy.data.materials],
            "cameras": cameras,
            "lights": lights,
            "actions_count": len(bpy.data.actions),
            "objects": objects,
        }

    if action == "create_primitive":
        prim = str(params.get("primitive", "cube")).lower()
        size = float(params.get("size", 2.0))
        loc = tuple(float(v) for v in params.get("location", [0.0, 0.0, 0.0]))
        creators = {
            "cube": lambda: bpy.ops.mesh.primitive_cube_add(size=size, location=loc),
            "sphere": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=size * 0.5, location=loc),
            "cylinder": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=size * 0.5, depth=size, location=loc),
            "cone": lambda: bpy.ops.mesh.primitive_cone_add(radius1=size * 0.5, depth=size, location=loc),
            "plane": lambda: bpy.ops.mesh.primitive_plane_add(size=size, location=loc),
            "torus": lambda: bpy.ops.mesh.primitive_torus_add(major_radius=size * 0.5, minor_radius=size * 0.15, location=loc),
            "monkey": lambda: bpy.ops.mesh.primitive_monkey_add(size=size, location=loc),
        }
        if prim not in creators:
            return {"ok": False, "error": f"Unknown primitive: {prim}"}
        with _view3d_override(bpy):
            creators[prim]()
        obj = bpy.context.active_object
        if params.get("name"):
            obj.name = str(params["name"])
        if "scale" in params:
            obj.scale = tuple(float(v) for v in params["scale"])
            if params.get("apply_scale"):
                with _view3d_override(bpy):
                    bpy.ops.object.transform_apply(scale=True)
        if "rotation_deg" in params:
            obj.rotation_euler = tuple(math.radians(float(v)) for v in params["rotation_deg"])
        return {"ok": True, "object_name": obj.name, "polygons": len(obj.data.polygons)}

    if action == "build_wooden_table":
        name = str(params.get("name", "Wooden_Table"))
        width = float(params.get("width_m", 1.8))
        depth = float(params.get("depth_m", 0.95))
        height = float(params.get("height_m", 0.76))
        legs = int(params.get("legs", 4))
        top_t = 0.06
        leg_w = 0.07
        leg_h = max(0.2, height - top_t)

        created = []
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, height - top_t * 0.5))
        top = bpy.context.active_object
        top.scale = (width, depth, top_t)
        bpy.ops.object.transform_apply(scale=True)
        created.append(top)

        dx = max(0.1, width * 0.5 - leg_w * 1.1)
        dy = max(0.1, depth * 0.5 - leg_w * 1.1)
        if legs == 1:
            leg_positions = [(0.0, 0.0)]
        elif legs == 2:
            leg_positions = [(-dx, 0.0), (dx, 0.0)]
        elif legs == 3:
            leg_positions = [(-dx, -dy), (dx, -dy), (0.0, dy)]
        elif legs == 6:
            leg_positions = [(sx * dx, sy * dy) for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 1.0)]
        else:
            leg_positions = [(sx * dx, sy * dy) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]

        for lx, ly in leg_positions:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lx, ly, leg_h * 0.5))
            leg = bpy.context.active_object
            leg.scale = (leg_w, leg_w, leg_h)
            bpy.ops.object.transform_apply(scale=True)
            created.append(leg)

        bpy.ops.object.select_all(action="DESELECT")
        for o in created:
            o.select_set(True)
        bpy.context.view_layer.objects.active = top
        bpy.ops.object.join()
        table = bpy.context.active_object
        table.name = name
        if params.get("bevel_edges"):
            mod = table.modifiers.new(name="Table_Bevel", type="BEVEL")
            mod.width = float(params.get("bevel_width", 0.008))
            mod.segments = 2
            mod.limit_method = "ANGLE"
            mod.angle_limit = math.radians(30.0)
            bpy.ops.object.modifier_apply(modifier=mod.name)
        return {
            "ok": True,
            "object_name": table.name,
            "legs": legs,
            "dimensions": [width, depth, height],
            "polygons": len(table.data.polygons),
        }

    if action == "build_procedural_prop":
        prop_type = str(params.get("prop_type", "crate")).lower()
        name = str(params.get("name", f"RED_AI_{prop_type.capitalize()}"))
        sc = float(params.get("scale", 1.0))
        created = []
        if prop_type == "barrel":
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.45 * sc, depth=1.1 * sc, location=(0.0, 0.0, 0.55 * sc))
            created.append(bpy.context.active_object)
            for zoff in (0.14, 0.55, 0.96):
                bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.475 * sc, depth=0.055 * sc, location=(0.0, 0.0, zoff * sc))
                created.append(bpy.context.active_object)
        elif prop_type == "pillar":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.2 * sc))
            base = bpy.context.active_object
            base.scale = (0.95 * sc, 0.95 * sc, 0.4 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(base)
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.34 * sc, depth=3.0 * sc, location=(0.0, 0.0, 1.9 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 3.55 * sc))
            cap = bpy.context.active_object
            cap.scale = (1.0 * sc, 1.0 * sc, 0.3 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(cap)
        elif prop_type == "pedestal":
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.65 * sc, depth=0.18 * sc, location=(0.0, 0.0, 0.09 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.42 * sc, depth=0.85 * sc, location=(0.0, 0.0, 0.60 * sc))
            created.append(bpy.context.active_object)
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.58 * sc, depth=0.14 * sc, location=(0.0, 0.0, 1.09 * sc))
            created.append(bpy.context.active_object)
        elif prop_type == "archway":
            for sx in (-1.05 * sc, 1.05 * sc):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, 0.0, 1.35 * sc))
                post = bpy.context.active_object
                post.scale = (0.45 * sc, 0.55 * sc, 2.7 * sc)
                bpy.ops.object.transform_apply(scale=True)
                created.append(post)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 2.9 * sc))
            lintel = bpy.context.active_object
            lintel.scale = (2.8 * sc, 0.65 * sc, 0.42 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(lintel)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5 * sc))
            box = bpy.context.active_object
            box.scale = (1.0 * sc, 1.0 * sc, 1.0 * sc)
            bpy.ops.object.transform_apply(scale=True)
            created.append(box)
            for rim_z in (0.12 * sc, 0.88 * sc):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, rim_z))
                rim = bpy.context.active_object
                rim.scale = (1.06 * sc, 1.06 * sc, 0.10 * sc)
                bpy.ops.object.transform_apply(scale=True)
                created.append(rim)

        bpy.ops.object.select_all(action="DESELECT")
        for o in created:
            o.select_set(True)
        bpy.context.view_layer.objects.active = created[0]
        if len(created) > 1:
            bpy.ops.object.join()
        prop_obj = bpy.context.active_object
        prop_obj.name = name
        return {"ok": True, "object_name": prop_obj.name, "prop_type": prop_type, "polygons": len(prop_obj.data.polygons)}

    if action == "import_asset":
        if params.get("file_data_base64"):
            filename = Path(str(params.get("filename") or "RED_AI_Asset.glb")).name
            transfer_dir = Path(tempfile.gettempdir()) / "redai_blender_bridge"
            transfer_dir.mkdir(parents=True, exist_ok=True)
            filepath = transfer_dir / filename
            try:
                raw_asset = base64.b64decode(str(params["file_data_base64"]), validate=True)
            except Exception:
                return {"ok": False, "error": "Invalid transferred asset payload."}
            if len(raw_asset) > 42 * 1024 * 1024:
                return {"ok": False, "error": "Transferred asset exceeds 42 MiB limit."}
            filepath.write_bytes(raw_asset)
        else:
            filepath = Path(str(params["filepath"]))
        if not filepath.is_file():
            return {"ok": False, "error": f"Asset not found: {filepath}"}
        ext = filepath.suffix.lower()
        before = set(bpy.data.objects.keys())
        if ext in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(filepath))
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(filepath))
        elif ext == ".obj":
            if hasattr(bpy.ops.wm, "obj_import"):
                bpy.ops.wm.obj_import(filepath=str(filepath))
            else:
                bpy.ops.import_scene.obj(filepath=str(filepath))
        elif ext == ".stl":
            if hasattr(bpy.ops.wm, "stl_import"):
                bpy.ops.wm.stl_import(filepath=str(filepath))
            else:
                bpy.ops.import_mesh.stl(filepath=str(filepath))
        elif ext == ".ply":
            if hasattr(bpy.ops.wm, "ply_import"):
                bpy.ops.wm.ply_import(filepath=str(filepath))
            else:
                bpy.ops.import_mesh.ply(filepath=str(filepath))
        else:
            return {"ok": False, "error": f"Unsupported extension: {ext}"}
        added = [n for n in bpy.data.objects.keys() if n not in before]
        imported_meshes = [bpy.data.objects[name] for name in added if bpy.data.objects[name].type == "MESH"]
        if imported_meshes:
            _select_only(bpy, imported_meshes[0])
            bpy.context.view_layer.objects.active = imported_meshes[0]
        return {
            "ok": True,
            "imported_objects": added,
            "active_mesh": imported_meshes[0].name if imported_meshes else None,
        }

    if action == "transform_object":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "No target object found in scene."}
        is_relative = bool(params.get("relative", False))
        if "location" in params:
            delta_loc = tuple(float(v) for v in params["location"])
            obj.location = tuple(a + b for a, b in zip(obj.location, delta_loc)) if is_relative else delta_loc
        if "rotation_deg" in params:
            rads = tuple(math.radians(float(v)) for v in params["rotation_deg"])
            obj.rotation_euler = tuple(a + b for a, b in zip(obj.rotation_euler, rads)) if is_relative else rads
        if "scale" in params:
            s_vec = tuple(float(v) for v in params["scale"])
            obj.scale = tuple(a * b for a, b in zip(obj.scale, s_vec)) if is_relative else s_vec
        bpy.context.view_layer.update()
        return {
            "ok": True,
            "object_name": obj.name,
            "location": [round(float(v), 4) for v in obj.location],
            "scale": [round(float(v), 4) for v in obj.scale],
            "dimensions": [round(float(v), 4) for v in obj.dimensions],
        }

    if action == "modify_geometry":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh object found."}
        _select_only(bpy, obj)
        op = str(params.get("operation", "subdivide")).lower()
        if op == "shade_smooth":
            _apply_auto_smooth(bpy, obj, float(params.get("auto_smooth_deg", 35.0)))
        elif op == "subdivide":
            mod = obj.modifiers.new(name="RED_AI_Subsurf", type="SUBSURF")
            levels = max(1, min(4, int(params.get("levels", 2))))
            mod.levels = levels
            mod.render_levels = levels
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "bevel":
            mod = obj.modifiers.new(name="RED_AI_Bevel", type="BEVEL")
            mod.width = max(0.0005, float(params.get("width", 0.02)))
            mod.segments = max(1, min(8, int(params.get("segments", 3))))
            limit_m = str(params.get("limit_method", "ANGLE")).upper()
            if limit_m in {"NONE", "ANGLE", "WEIGHT", "VGROUP"}:
                mod.limit_method = limit_m
            if mod.limit_method == "ANGLE":
                mod.angle_limit = math.radians(float(params.get("angle_limit_deg", 30.0)))
            if hasattr(mod, "harden_normals") and params.get("harden_normals"):
                mod.harden_normals = True
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "decimate":
            mod = obj.modifiers.new(name="RED_AI_Decimate", type="DECIMATE")
            mod.ratio = max(0.05, min(1.0, float(params.get("ratio", 0.5))))
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "smooth":
            mod = obj.modifiers.new(name="RED_AI_Smooth", type="SMOOTH")
            mod.iterations = max(1, min(20, int(params.get("iterations", 4))))
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "solidify":
            mod = obj.modifiers.new(name="RED_AI_Solidify", type="SOLIDIFY")
            mod.thickness = float(params.get("thickness", 0.03))
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        elif op == "remesh":
            mod = obj.modifiers.new(name="RED_AI_Remesh", type="REMESH")
            mod.mode = "VOXEL"
            mod.voxel_size = max(0.005, float(params.get("voxel_size", 0.03)))
            if params.get("apply_modifier", True):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        return {"ok": True, "object_name": obj.name, "polygons": len(obj.data.polygons), "vertices": len(obj.data.vertices)}

    if action == "cleanup_mesh":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "Mesh cleanup requires a target MESH object."}
        _ensure_object_mode(bpy)
        _select_only(bpy, obj)
        before = {"vertices": len(obj.data.vertices), "polygons": len(obj.data.polygons)}
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        merge_distance = float(params.get("merge_distance", 0.0005))
        if merge_distance > 0:
            bpy.ops.mesh.remove_doubles(threshold=merge_distance)
        if params.get("remove_loose", True):
            bpy.ops.mesh.delete_loose()
        if params.get("remove_degenerate", True):
            bpy.ops.mesh.dissolve_degenerate(threshold=0.0001)
        if params.get("fix_normals", True):
            bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        if params.get("shade_smooth", True):
            _apply_auto_smooth(bpy, obj, float(params.get("auto_smooth_deg", 35.0)))
        return {
            "ok": True,
            "object_name": obj.name,
            "before": before,
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
        }

    if action == "create_pbr_material":
        name = str(params.get("name", "RED_AI_Material"))
        preset = str(params.get("preset", "custom")).lower()
        profiles = {
            "metal": {"base_color": [0.42, 0.46, 0.50, 1.0], "roughness": 0.28, "metallic": 1.0},
            "plastic": {"base_color": [0.12, 0.24, 0.42, 1.0], "roughness": 0.32, "metallic": 0.0},
            "rubber": {"base_color": [0.035, 0.035, 0.035, 1.0], "roughness": 0.88, "metallic": 0.0},
            "wood": {"base_color": [0.30, 0.16, 0.075, 1.0], "roughness": 0.72, "metallic": 0.0},
            "ceramic": {"base_color": [0.78, 0.76, 0.70, 1.0], "roughness": 0.22, "metallic": 0.0},
            "glass": {"base_color": [0.82, 0.92, 1.0, 1.0], "roughness": 0.08, "metallic": 0.0, "transmission": 1.0},
            "emissive": {"base_color": [0.08, 0.35, 0.9, 1.0], "roughness": 0.3, "metallic": 0.0, "emission_strength": 2.0},
            "custom": {},
        }
        profile = dict(profiles[preset])
        profile.update(params)
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nodes.clear()
            bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
            out = nodes.new(type="ShaderNodeOutputMaterial")
            mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        _set_principled_input(bsdf, ["Base Color"], tuple(float(v) for v in profile.get("base_color", [0.8, 0.8, 0.8, 1.0])))
        _set_principled_input(bsdf, ["Roughness"], float(profile.get("roughness", 0.5)))
        _set_principled_input(bsdf, ["Metallic"], float(profile.get("metallic", 0.0)))
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], float(profile.get("specular", 0.5)))
        if "transmission" in profile:
            _set_principled_input(bsdf, ["Transmission Weight", "Transmission"], float(profile["transmission"]))
        if "emission_color" in profile or preset == "emissive":
            emission = profile.get("emission_color", profile.get("base_color", [0.08, 0.35, 0.9, 1.0]))
            _set_principled_input(bsdf, ["Emission Color", "Emission"], tuple(float(v) for v in emission))
        if "emission_strength" in profile:
            _set_principled_input(bsdf, ["Emission Strength"], float(profile["emission_strength"]))
        return {"ok": True, "material_name": mat.name, "preset": preset}

    if action == "apply_pbr_textures":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "PBR texture application requires a target MESH object."}
        material_name = str(params.get("material_name") or (obj.data.materials[0].name if obj.data.materials else f"{obj.name}_PBR"))
        mat = bpy.data.materials.get(material_name)
        if mat is None:
            mat = bpy.data.materials.new(name=material_name)
        mat.use_nodes = True
        if not obj.data.materials:
            obj.data.materials.append(mat)
        elif mat.name not in obj.data.materials:
            obj.data.materials[0] = mat
        tree = mat.node_tree
        nodes = tree.nodes
        links = tree.links
        bsdf = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nodes.clear()
            bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
            output = nodes.new(type="ShaderNodeOutputMaterial")
            links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
        loaded = {}
        for map_name, map_source in params["maps"].items():
            if isinstance(map_source, dict) and map_source.get("data_base64"):
                filename = Path(str(map_source.get("filename") or f"{map_name}.png")).name
                transfer_dir = Path(tempfile.gettempdir()) / "redai_blender_bridge"
                transfer_dir.mkdir(parents=True, exist_ok=True)
                image_path = transfer_dir / filename
                try:
                    raw_map = base64.b64decode(str(map_source["data_base64"]), validate=True)
                except Exception:
                    return {"ok": False, "error": f"Invalid {map_name} map transfer payload."}
                if len(raw_map) > 12 * 1024 * 1024:
                    return {"ok": False, "error": f"{map_name} map exceeds 12 MiB limit."}
                image_path.write_bytes(raw_map)
            else:
                image_path = Path(str(map_source))
            image = bpy.data.images.load(str(image_path), check_existing=True)
            image.colorspace_settings.name = "sRGB" if map_name == "albedo" else "Non-Color"
            tex = nodes.new(type="ShaderNodeTexImage")
            tex.name = f"RED_AI_{map_name.upper()}_Texture"
            tex.label = f"RED AI {map_name.title()}"
            tex.image = image
            loaded[map_name] = tex
        if "albedo" in loaded:
            links.new(loaded["albedo"].outputs["Color"], bsdf.inputs["Base Color"])
        if "roughness" in loaded:
            links.new(loaded["roughness"].outputs["Color"], bsdf.inputs["Roughness"])
        if "metallic" in loaded:
            links.new(loaded["metallic"].outputs["Color"], bsdf.inputs["Metallic"])
        if "normal" in loaded:
            normal_node = nodes.new(type="ShaderNodeNormalMap")
            normal_node.name = "RED_AI_Normal_Map"
            links.new(loaded["normal"].outputs["Color"], normal_node.inputs["Color"])
            links.new(normal_node.outputs["Normal"], bsdf.inputs["Normal"])
        if "ao" in loaded:
            # Preserve the AO image in the node graph for downstream baking/export workflows.
            loaded["ao"].label = "RED AI Ambient Occlusion (Non-Color)"
        return {"ok": True, "object_name": obj.name, "material_name": mat.name, "maps_applied": sorted(loaded)}

    if action == "assign_material":
        obj = _resolve_object(bpy, params.get("object_name"))
        mat_name = str(params.get("material_name", ""))
        mat = bpy.data.materials.get(mat_name)
        if obj is None or obj.type != "MESH" or mat is None:
            return {"ok": False, "error": f"Object ({obj}) or material ({mat_name}) not found."}
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat
        return {"ok": True, "object_name": obj.name, "material_name": mat.name}

    if action == "unwrap_uvs":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh object for UV unwrap."}
        _select_only(bpy, obj)
        mode = str(params.get("mode", "smart_project")).lower()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        try:
            if mode == "cube_project":
                bpy.ops.uv.cube_project()
            elif mode == "lightmap_pack":
                bpy.ops.uv.lightmap_pack()
            else:
                angle_rad = math.radians(float(params.get("angle_limit_deg", 66.0)))
                bpy.ops.uv.smart_project(angle_limit=angle_rad, island_margin=0.02)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"ok": True, "object_name": obj.name, "uv_layers": [uv.name for uv in obj.data.uv_layers]}

    if action == "setup_camera":
        cam_name = str(params.get("name", "RED_AI_Camera"))
        loc = tuple(float(v) for v in params.get("location", [4.5, -4.5, 3.0]))
        if "look_at" in params:
            target = mathutils.Vector(tuple(float(v) for v in params["look_at"]))
        else:
            meshes = [o for o in bpy.data.objects if o.type == "MESH"]
            if meshes:
                pts = [o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box]
                target = sum(pts, mathutils.Vector((0.0, 0.0, 0.0))) / len(pts)
            else:
                target = mathutils.Vector((0.0, 0.0, 0.8))
        cam = bpy.data.objects.get(cam_name)
        if cam is None or cam.type != "CAMERA":
            bpy.ops.object.camera_add(location=loc)
            cam = bpy.context.active_object
            cam.name = cam_name
        else:
            cam.location = loc
        cam.data.lens = float(params.get("lens_mm", 50.0))
        if hasattr(cam.data, "type") and params.get("lens_type") in {"PERSP", "ORTHO"}:
            cam.data.type = params["lens_type"]
            if cam.data.type == "ORTHO" and "ortho_scale" in params:
                cam.data.ortho_scale = float(params["ortho_scale"])
        direction = target - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.camera = cam
        return {"ok": True, "camera_name": cam.name, "lens_mm": cam.data.lens, "lens_type": getattr(cam.data, "type", "PERSP")}

    if action == "setup_lighting":
        rig = str(params.get("rig", "studio_3point")).lower()
        energy = float(params.get("energy", 1000.0))
        # Avoid duplicate RED AI lighting rigs on repeated calls
        for old_lt in list(bpy.data.objects):
            if old_lt.type == "LIGHT" and (
                old_lt.name.startswith("RED_AI_") or old_lt.name in {"Key_Light", "Fill_Light", "Rim_Light"}
            ):
                bpy.data.objects.remove(old_lt, do_unlink=True)
        lights_created = []
        if rig == "sun_sky":
            bpy.ops.object.light_add(type="SUN", location=(5.0, -5.0, 10.0))
            sun = bpy.context.active_object
            sun.name = "RED_AI_Sun"
            sun.data.energy = 4.0
            lights_created.append(sun.name)
        elif rig == "cyber_neon":
            for lname, loc, color in [
                ("RED_AI_Key_Red", (-3.5, -3.5, 3.5), (1.0, 0.12, 0.25)),
                ("RED_AI_Rim_Blue", (3.5, 3.0, 3.0), (0.05, 0.72, 1.0)),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy
                lt.data.color = color
                lt.data.size = 2.0
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        elif rig in {"low_key", "cinematic"}:
            for lname, loc, mult, color in [
                ("RED_AI_CinematicKey", (-3.2, -3.8, 3.4), 1.15, (1.0, 0.90, 0.82)),
                ("RED_AI_CinematicRim", (2.6, 3.8, 2.8), 1.35, (0.62, 0.80, 1.0)),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy * mult
                lt.data.color = color
                lt.data.size = 1.6
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        elif rig == "high_key":
            for lname, loc, mult in [
                ("RED_AI_HighKey_Main", (4.0, -4.0, 5.2), 1.4),
                ("RED_AI_HighKey_Fill", (-4.2, -3.0, 3.5), 1.1),
                ("RED_AI_HighKey_Back", (0.0, 4.0, 4.2), 1.0),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy * mult
                lt.data.size = 3.5
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        else:
            for lname, loc, mult in [
                ("Key_Light", (4.0, -4.0, 5.0), 1.0),
                ("Fill_Light", (-4.5, -2.5, 3.0), 0.45),
                ("Rim_Light", (0.0, 4.5, 4.0), 0.75),
            ]:
                bpy.ops.object.light_add(type="AREA", location=loc)
                lt = bpy.context.active_object
                lt.name = lname
                lt.data.energy = energy * mult
                lt.data.size = 2.5
                lt.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.8)) - lt.location).to_track_quat("-Z", "Y").to_euler()
                lights_created.append(lt.name)
        return {"ok": True, "rig": rig, "lights": lights_created}

    if action == "organize_scene":
        col_name = str(params.get("collection", "RED_AI_Assets"))
        col = bpy.data.collections.get(col_name) or bpy.data.collections.new(col_name)
        if col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(col)
        moved = []
        target_names = params.get("object_names") or ([] if not params.get("move_meshes") else [o.name for o in bpy.data.objects if o.type == "MESH"])
        for oname in target_names:
            o = bpy.data.objects.get(str(oname))
            if o is not None:
                if o.name not in col.objects:
                    col.objects.link(o)
                moved.append(o.name)
        return {"ok": True, "collection": col.name, "moved_objects": moved}

    if action == "prepare_unreal_export":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "No target mesh to prepare for Unreal Engine 5.8."}
        _select_only(bpy, obj)
        if params.get("asset_name"):
            obj.name = str(params["asset_name"])
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        if len(obj.data.uv_layers) == 0:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"ok": True, "object_name": obj.name, "uv_layers": [u.name for u in obj.data.uv_layers]}

    if action == "hardops_workflow":
        obj = _resolve_object(bpy, params.get("target") or params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "No target object for Hard Ops workflow."}
        _ensure_object_mode(bpy)
        _select_only(bpy, obj)
        wf = str(params.get("operation", "sharpen")).lower()
        used = None
        if params.get("prefer_addon", True):
            op_map = {
                "sharpen": ["soft_sharpen", "sharpen"],
                "bevel_finish": ["bevel", "adjust_bevel"],
                "weighted_normals": ["weighted_normal"],
                "clean_mesh": ["clean_mesh"],
                "smart_apply": ["apply_modifiers"],
            }
            if wf in op_map:
                used = _try_addon_operator(bpy, "hops", op_map[wf]) or _try_addon_operator(bpy, "hardops", op_map[wf])
        if used is None:
            if wf in {"sharpen", "bevel_finish"}:
                bev = obj.modifiers.get("RED_HOps_Bevel") or obj.modifiers.new(name="RED_HOps_Bevel", type="BEVEL")
                bev.width = max(0.0005, float(params.get("width", 0.02)))
                bev.segments = max(1, min(8, int(params.get("segments", 3))))
                bev.limit_method = "ANGLE"
                bev.angle_limit = math.radians(30.0)
                bev.harden_normals = True
                wn = obj.modifiers.get("WeightedNormal") or obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
                wn.keep_sharp = True
                _apply_auto_smooth(bpy, obj, 35.0)
                _ensure_modifier_order(obj)
            elif wf == "weighted_normals":
                _apply_auto_smooth(bpy, obj, 35.0)
                wn = obj.modifiers.get("WeightedNormal") or obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
                wn.keep_sharp = True
                _ensure_modifier_order(obj)
            elif wf == "mirror":
                mir = obj.modifiers.new(name="HOps_Mirror", type="MIRROR")
                axis = str(params.get("axis", "X")).upper()
                mir.use_axis = (axis == "X", axis == "Y", axis == "Z")
                _ensure_modifier_order(obj)
            elif wf == "array":
                arr = obj.modifiers.new(name="HOps_Array", type="ARRAY")
                arr.count = max(1, min(24, int(params.get("count", 3))))
                _ensure_modifier_order(obj)
            elif wf == "solidify":
                sol = obj.modifiers.new(name="HOps_Solidify", type="SOLIDIFY")
                sol.thickness = float(params.get("thickness", 0.04))
                _ensure_modifier_order(obj)
            elif wf == "clean_mesh":
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.remove_doubles(threshold=0.0005)
                bpy.ops.mesh.normals_make_consistent(inside=False)
                bpy.ops.object.mode_set(mode="OBJECT")
            elif wf == "smart_apply":
                for mod_name in [m.name for m in list(obj.modifiers)]:
                    with _view3d_override(bpy):
                        bpy.ops.object.modifier_apply(modifier=mod_name)
        return {"ok": True, "object_name": obj.name, "workflow": wf, "addon_used": used, "modifiers": [m.name for m in obj.modifiers]}

    if action == "boxcutter_workflow":
        target = _resolve_object(bpy, params.get("target") or params.get("object_name"))
        if target is None or target.type != "MESH":
            return {"ok": False, "error": "Boxcutter workflow requires an active MESH object."}
        _ensure_object_mode(bpy)
        bpy.context.view_layer.update()
        pts = [target.matrix_world @ mathutils.Vector(c) for c in target.bound_box]
        lo = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        c = (lo + hi) * 0.5
        d = hi - lo
        dx, dy, dz = max(d.x, 0.05), max(d.y, 0.05), max(d.z, 0.05)
        side = str(params.get("side", "front")).lower()
        presets = {
            "top": ([c.x, c.y, hi.z], [dx * 0.44, dy * 0.44, dz * 0.28], "Z"),
            "bottom": ([c.x, c.y, lo.z], [dx * 0.44, dy * 0.44, dz * 0.28], "Z"),
            "front": ([c.x, lo.y, c.z], [dx * 0.46, dz * 0.42, dy * 0.28], "Y"),
            "back": ([c.x, hi.y, c.z], [dx * 0.46, dz * 0.42, dy * 0.28], "Y"),
            "left": ([lo.x, c.y, c.z], [dy * 0.46, dz * 0.42, dx * 0.28], "X"),
            "right": ([hi.x, c.y, c.z], [dy * 0.46, dz * 0.42, dx * 0.28], "X"),
        }
        center, size, axis = presets.get(side, presets["front"])
        wf = str(params.get("operation", "box_cut")).lower()
        segs = int(params.get("segments", 24))
        count = max(1, min(16, int(params.get("count", 1))))
        with _view3d_override(bpy):
            if wf in {"circle_cut", "ngon_cut"}:
                v = min(10, max(3, segs)) if wf == "ngon_cut" else segs
                bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=max(size[0], size[1]) * 0.5, depth=size[2], location=tuple(center))
            else:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(center))
                cu = bpy.context.active_object
                cu.scale = tuple(size)
                bpy.ops.object.transform_apply(scale=True)
        cutter = bpy.context.active_object
        cutter.name = f"BC_{target.name}_{wf}"
        if axis == "X":
            cutter.rotation_euler = (0.0, math.pi / 2.0, 0.0)
        elif axis == "Y":
            cutter.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
        if count > 1:
            cutter.scale = (1.0 / (count * 0.9), 1.0, 1.0)
            with _view3d_override(bpy):
                bpy.ops.object.transform_apply(scale=True)
            arr = cutter.modifiers.new(name="BC_Array", type="ARRAY")
            arr.count = count
            arr.relative_offset_displace = (1.4, 0.0, 0.0)
        if wf == "inset_cut":
            sol = cutter.modifiers.new(name="BC_Solidify", type="SOLIDIFY")
            sol.thickness = min(size[0], size[1]) * 0.14
        cutter.display_type = "WIRE"
        cutter.hide_render = True
        mod = target.modifiers.new(name=f"BC_{wf}", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        _ensure_modifier_order(target)
        if params.get("apply_cut"):
            _select_only(bpy, target)
            if not _try_addon_operator(bpy, "bc", ["smart_apply"]):
                with _view3d_override(bpy):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
        if params.get("bevel_after", True):
            bev = target.modifiers.get("RED_HOps_Bevel") or target.modifiers.new(name="RED_HOps_Bevel", type="BEVEL")
            bev.width = 0.015
            bev.segments = 3
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(30.0)
            bev.harden_normals = True
            wn = target.modifiers.get("WeightedNormal") or target.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
            wn.keep_sharp = True
            _apply_auto_smooth(bpy, target, 35.0)
            _ensure_modifier_order(target)
        return {"ok": True, "object_name": target.name, "cutter": cutter.name, "workflow": wf, "side": side, "count": count}

    if action == "create_armature":
        requested_target = params.get("target") or params.get("object_name")
        target = _resolve_object(bpy, requested_target)
        if target is None and not requested_target:
            active = bpy.context.view_layer.objects.active
            target = active if active is not None and active.type == "MESH" else None
        if requested_target and target is None:
            return {"ok": False, "error": f"Armature target '{requested_target}' was not found; no active-object fallback was used."}
        _ensure_object_mode(bpy)
        if target is not None and target.type == "MESH":
            bpy.context.view_layer.update()
            pts = [target.matrix_world @ mathutils.Vector(c) for c in target.bound_box]
            lo = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            hi = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            base = mathutils.Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z))
            span_z = max(hi.z - lo.z, 0.5)
            span_x = max(hi.x - lo.x, 0.4)
        else:
            base = mathutils.Vector((0.0, 0.0, 0.0))
            span_z, span_x = 2.0, 1.0

        with _view3d_override(bpy):
            bpy.ops.object.armature_add(enter_editmode=True, location=tuple(base))
        arm = bpy.context.active_object
        arm.name = str(params.get("name", "RED_AI_Armature"))
        arm.show_in_front = True
        preset = str(params.get("preset", "spine_chain")).lower()
        if preset == "custom":
            arm.location = (0.0, 0.0, 0.0)
        ed = arm.data.edit_bones
        ed.remove(ed[0])
        if preset == "custom":
            definitions = params.get("bone_definitions") or []
            created = {}
            for definition in definitions:
                bone = ed.new(str(definition["name"]))
                bone.head = tuple(float(v) for v in definition["head"])
                bone.tail = tuple(float(v) for v in definition["tail"])
                created[bone.name] = bone
            for definition in definitions:
                parent_name = definition.get("parent")
                if parent_name:
                    created[definition["name"]].parent = created[parent_name]
        elif preset == "biped_simple":
            pelvis = ed.new("Pelvis")
            pelvis.head, pelvis.tail = (0.0, 0.0, span_z * 0.42), (0.0, 0.0, span_z * 0.56)
            spine = ed.new("Spine")
            spine.head, spine.tail, spine.parent = pelvis.tail, (0.0, 0.0, span_z * 0.78), pelvis
            spine.use_connect = True
            head = ed.new("Head")
            head.head, head.tail, head.parent = spine.tail, (0.0, 0.0, span_z * 0.98), spine
            head.use_connect = True
            for side_sign, suffix in ((1.0, "L"), (-1.0, "R")):
                arm_b = ed.new(f"Arm.{suffix}")
                arm_b.head = (side_sign * span_x * 0.25, 0.0, span_z * 0.74)
                arm_b.tail = (side_sign * span_x * 0.48, 0.0, span_z * 0.48)
                arm_b.parent = spine
                leg_b = ed.new(f"Leg.{suffix}")
                leg_b.head = (side_sign * span_x * 0.14, 0.0, span_z * 0.42)
                leg_b.tail = (side_sign * span_x * 0.14, 0.0, span_z * 0.02)
                leg_b.parent = pelvis
        else:
            count = 1 if preset == "single_bone" else max(2, int(params.get("bones_count", 3)))
            step = span_z / count
            parent_b = None
            for i in range(count):
                b = ed.new(f"Bone_{i+1:02d}")
                b.head = (0.0, 0.0, i * step)
                b.tail = (0.0, 0.0, (i + 1) * step)
                if parent_b is not None:
                    b.parent = parent_b
                    b.use_connect = True
                parent_b = b
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode="OBJECT")
        bind = str(params.get("bind_weights", "AUTOMATIC")).upper()
        weights_path = params.get("weights_path")
        if target is not None and target.type == "MESH" and weights_path:
            import numpy as np
            weight_file = Path(str(weights_path)).resolve()
            if not weight_file.is_file() or weight_file.suffix.lower() != ".npz" or weight_file.stat().st_size > 256 * 1024 * 1024:
                return {"ok": False, "error": "Skinning weights file is missing, invalid, or exceeds 256 MiB."}
            try:
                with np.load(str(weight_file), allow_pickle=False) as bundle:
                    weight_arrays = {str(key): np.asarray(bundle[key], dtype=np.float32) for key in bundle.files}
                if set(weight_arrays) != {bone.name for bone in arm.data.bones}:
                    return {"ok": False, "error": "Skinning weight names do not match the created armature bones."}
                vertex_count = len(target.data.vertices)
                for bone_name, values in weight_arrays.items():
                    if values.ndim != 1 or len(values) != vertex_count:
                        return {"ok": False, "error": f"Skinning weights for {bone_name} do not match mesh vertex count."}
                    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
                        return {"ok": False, "error": f"Skinning weights for {bone_name} contain invalid values."}
                total = np.zeros(vertex_count, dtype=np.float32)
                for values in weight_arrays.values():
                    total += values
                if vertex_count and not np.allclose(total, 1.0, atol=2e-3):
                    return {"ok": False, "error": "Skinning weights must be normalized per vertex."}
                for bone_name, values in weight_arrays.items():
                    group = target.vertex_groups.new(name=bone_name)
                    for vertex_index in np.flatnonzero(values > 1e-6):
                        group.add([int(vertex_index)], float(values[vertex_index]), "REPLACE")
                modifier = target.modifiers.new(name="RED_AI_Armature", type="ARMATURE")
                modifier.object = arm
                target.parent = arm
                _select_only(bpy, target)
                bound_method = "CUSTOM_WEIGHTS"
            except Exception as exc:
                return {"ok": False, "error": f"Could not apply custom skinning weights: {type(exc).__name__}: {exc}"}
        elif target is not None and target.type == "MESH" and bind != "NONE":
            _select_only(bpy, target)
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            with _view3d_override(bpy):
                bpy.ops.object.parent_set(type="ARMATURE_AUTO" if bind == "AUTOMATIC" else "ARMATURE_ENVELOPE")
            bound_method = bind
        else:
            bound_method = "NONE"
        return {"ok": True, "armature_name": arm.name, "bones": len(arm.data.bones), "bound_to": target.name if target else None, "preset": preset, "weight_binding": bound_method}

    if action == "apply_animation_clip":
        target_name = str(params.get("target") or params.get("object_name") or "").strip()
        arm = bpy.data.objects.get(target_name) if target_name else None
        if arm is None or arm.type != "ARMATURE":
            return {"ok": False, "error": "apply_animation_clip requires a target armature."}
        tracks = params.get("tracks") or {}
        unknown = sorted(set(tracks) - {bone.name for bone in arm.data.bones})
        if unknown:
            return {"ok": False, "error": f"Animation references bones absent from the armature: {unknown[:8]}"}
        if not tracks:
            return {"ok": False, "error": "apply_animation_clip requires at least one bone track."}

        scene = bpy.context.scene
        frame_start = int(params.get("frame_start", 1))
        fps = int(params.get("fps", 24))
        action_name = str(params.get("action_name", "RED_AI_Animation"))[:64]
        interpolation = str(params.get("interpolation", "LINEAR")).upper()
        previous_action = arm.animation_data.action if arm.animation_data else None
        previous_frame = scene.frame_current
        previous_range = (scene.frame_start, scene.frame_end)
        previous_fps = scene.render.fps
        # Snapshot pose-channel state as well as the active action. Keyframe insertion
        # can fail midway; restoring only the action would leave the visible pose
        # and rotation modes changed even though the operation reported failure.
        previous_pose_state = {
            bone.name: (
                bone.rotation_mode,
                tuple(float(v) for v in bone.location),
                tuple(float(v) for v in bone.rotation_quaternion),
            )
            for bone in arm.pose.bones
            if bone.name in tracks
        }
        new_action = None
        try:
            arm.animation_data_create()
            new_action = bpy.data.actions.new(name=action_name)
            arm.animation_data.action = new_action
            for bone_name, samples in tracks.items():
                pose_bone = arm.pose.bones[bone_name]
                pose_bone.rotation_mode = "QUATERNION"
                for sample_index, sample in enumerate(samples):
                    frame = frame_start + sample_index
                    pose_bone.location = tuple(float(v) for v in sample[:3])
                    pose_bone.rotation_quaternion = (float(sample[6]), float(sample[3]), float(sample[4]), float(sample[5]))
                    pose_bone.keyframe_insert(data_path="location", frame=frame, group=bone_name)
                    pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bone_name)
            for curve in _action_fcurves(new_action):
                for key in curve.keyframe_points:
                    key.interpolation = interpolation
            scene.render.fps = fps
            scene.frame_start = frame_start
            scene.frame_end = frame_start + len(next(iter(tracks.values()))) - 1
            scene.frame_set(frame_start)
        except Exception as exc:
            arm.animation_data.action = previous_action
            for bone_name, (rotation_mode, location, rotation_quaternion) in previous_pose_state.items():
                pose_bone = arm.pose.bones.get(bone_name)
                if pose_bone is not None:
                    pose_bone.rotation_mode = rotation_mode
                    pose_bone.location = location
                    pose_bone.rotation_quaternion = rotation_quaternion
            scene.render.fps = previous_fps
            scene.frame_start, scene.frame_end = previous_range
            scene.frame_set(previous_frame)
            if new_action is not None and new_action.users == 0:
                bpy.data.actions.remove(new_action)
            return {"ok": False, "error": f"Animation clip application failed; prior action and scene timing were restored: {exc}"}

        return {"ok": True, "armature_name": arm.name, "action_name": new_action.name,
                "bone_tracks": len(tracks), "frame_start": scene.frame_start,
                "frame_end": scene.frame_end, "fps": scene.render.fps}

    if action == "animate_object":
        scene = bpy.context.scene
        f_start = max(1, int(params.get("frame_start", 1)))
        f_end = max(f_start + 8, int(params.get("frame_end", 120)))
        fps = max(12, int(params.get("fps", 24)))
        scene.frame_start = f_start
        scene.frame_end = f_end
        scene.render.fps = fps
        obj = _resolve_object(bpy, params.get("target") or params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "No object or armature to animate."}
        preset = str(params.get("preset", "turntable")).lower()
        axis_idx = {"X": 0, "Y": 1, "Z": 2}[str(params.get("axis", "Z")).upper()]
        amp = float(params.get("amplitude", 1.0))
        mid = (f_start + f_end) // 2
        if preset == "turntable":
            obj.rotation_mode = "XYZ"
            base = list(obj.rotation_euler)
            scene.frame_set(f_start)
            obj.rotation_euler = tuple(base)
            obj.keyframe_insert(data_path="rotation_euler", index=axis_idx, frame=f_start)
            scene.frame_set(f_end)
            end = list(base)
            end[axis_idx] += 2.0 * math.pi
            obj.rotation_euler = tuple(end)
            obj.keyframe_insert(data_path="rotation_euler", index=axis_idx, frame=f_end)
            if obj.animation_data and obj.animation_data.action:
                for fc in _action_fcurves(obj.animation_data.action):
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
        elif preset in {"hover", "idle_breathe", "walk_bounce"}:
            base_loc = list(obj.location)
            base_scale = list(obj.scale)
            delta_z = (0.28 if preset == "hover" else (0.14 if preset == "walk_bounce" else 0.04)) * amp
            cycles = 2 if preset == "walk_bounce" else 1
            for k in range(cycles * 2 + 1):
                fr = f_start + int(round((f_end - f_start) * (k / (cycles * 2))))
                scene.frame_set(fr)
                up = (k % 2 == 1)
                obj.location = (base_loc[0], base_loc[1], base_loc[2] + (delta_z if up else 0.0))
                obj.keyframe_insert(data_path="location", frame=fr)
                if preset == "idle_breathe":
                    s_mul = 1.0 + (0.04 * amp if up else 0.0)
                    obj.scale = (base_scale[0] * s_mul, base_scale[1] * s_mul, base_scale[2] * s_mul)
                    obj.keyframe_insert(data_path="scale", frame=fr)
        elif preset in {"wave", "recoil", "pulse"}:
            target_obj = obj
            if obj.type != "ARMATURE" and preset == "wave":
                associated_armature = _associated_armature(obj)
                if associated_armature is not None:
                    target_obj = associated_armature
            if target_obj.type == "ARMATURE" and target_obj.pose and len(target_obj.pose.bones):
                requested_bone = str(params.get("bone_name", "")).strip()
                pb = target_obj.pose.bones.get(requested_bone) if requested_bone else target_obj.pose.bones[-1]
                if pb is None:
                    return {"ok": False, "error": f"Requested animation bone '{requested_bone}' was not found on armature '{target_obj.name}'."}
                pb.rotation_mode = "XYZ"
                for k, angle_deg in enumerate((0.0, 42.0 * amp, -20.0 * amp, 38.0 * amp, 0.0)):
                    fr = f_start + int(round((f_end - f_start) * (k / 4)))
                    scene.frame_set(fr)
                    pb.rotation_euler = (math.radians(angle_deg), 0.0, 0.0)
                    pb.keyframe_insert(data_path="rotation_euler", frame=fr)
            else:
                base_rot = list(obj.rotation_euler)
                base_scale = list(obj.scale)
                for k, mult in enumerate((0.0, 1.0, 0.0, -0.5, 0.0)):
                    fr = f_start + int(round((f_end - f_start) * (k / 4)))
                    scene.frame_set(fr)
                    if preset == "pulse":
                        s = 1.0 + 0.12 * abs(mult) * amp
                        obj.scale = (base_scale[0] * s, base_scale[1] * s, base_scale[2] * s)
                        obj.keyframe_insert(data_path="scale", frame=fr)
                    else:
                        r = list(base_rot)
                        r[axis_idx] += math.radians(28.0 * mult * amp)
                        obj.rotation_euler = tuple(r)
                        obj.keyframe_insert(data_path="rotation_euler", frame=fr)
        scene.frame_set(f_start)
        return {"ok": True, "object_name": obj.name, "preset": preset, "frames": [f_start, f_end], "fps": fps}

    if action == "bake_export_character_animation":
        # Explicit, single-operation path for a retargeted RED AI clip:
        # key the target armature, bake evaluated pose, then export only its
        # associated skinned meshes and armature (never unrelated scene objects).
        target_name = str(params.get("target") or params.get("object_name") or "").strip()
        arm = bpy.data.objects.get(target_name) if target_name else None
        if arm is None or arm.type != "ARMATURE":
            return {"ok": False, "error": "A named target armature is required."}
        tracks = params.get("tracks") or {}
        if not isinstance(tracks, dict) or not tracks:
            return {"ok": False, "error": "Non-empty per-bone animation tracks are required."}
        unknown = sorted(set(tracks) - {bone.name for bone in arm.data.bones})
        if unknown:
            return {"ok": False, "error": f"Animation references bones absent from the target armature: {unknown[:8]}"}
        frame_start = int(params.get("frame_start", 1))
        fps = int(params.get("fps", 30))
        fmt = str(params.get("format", "glb")).lower()
        raw_filepath = str(params.get("filepath") or "").strip()
        if fmt not in {"glb", "fbx"} or not raw_filepath:
            return {"ok": False, "error": "Specify a .glb or .fbx output filepath and supported format."}
        requested = Path(raw_filepath).expanduser()
        if requested.suffix.lower() != f".{fmt}":
            return {"ok": False, "error": f"Output extension must match the selected {fmt.upper()} format."}
        if frame_start < 1 or not 1 <= fps <= 120:
            return {"ok": False, "error": "Frame start must be positive and FPS must be between 1 and 120."}
        sample_counts = {len(samples) for samples in tracks.values() if isinstance(samples, (list, tuple))}
        if len(sample_counts) != 1 or not sample_counts or next(iter(sample_counts)) < 2:
            return {"ok": False, "error": "All bone tracks must contain the same number of at least two samples."}
        frame_end = frame_start + next(iter(sample_counts)) - 1
        for bone_name, samples in tracks.items():
            if not isinstance(samples, (list, tuple)):
                return {"ok": False, "error": f"Track for {bone_name} is not a sample list."}
            for sample in samples:
                if not isinstance(sample, (list, tuple)) or len(sample) < 7:
                    return {"ok": False, "error": f"Track for {bone_name} contains an invalid transform sample."}
                if not all(math.isfinite(float(v)) for v in sample[:7]):
                    return {"ok": False, "error": f"Track for {bone_name} contains non-finite transform values."}
        meshes = []
        for candidate in bpy.data.objects:
            if candidate.type != "MESH":
                continue
            if candidate.parent == arm or any(
                modifier.type == "ARMATURE" and modifier.object == arm
                for modifier in candidate.modifiers
            ):
                meshes.append(candidate)
        if not meshes:
            return {"ok": False, "error": "No skinned mesh is associated with the target armature."}
        scene = bpy.context.scene
        previous_action = arm.animation_data.action if arm.animation_data else None
        previous_frame = scene.frame_current
        previous_range = (scene.frame_start, scene.frame_end)
        previous_fps = scene.render.fps
        previous_selected = list(bpy.context.selected_objects)
        previous_active = bpy.context.view_layer.objects.active
        created_action = None
        output = None
        try:
            arm.animation_data_create()
            created_action = bpy.data.actions.new(name=str(params.get("action_name", "RED_AI_Retargeted"))[:64])
            arm.animation_data.action = created_action
            for bone_name, samples in tracks.items():
                pose_bone = arm.pose.bones.get(bone_name)
                if pose_bone is None:
                    raise ValueError(f"Pose bone '{bone_name}' is missing.")
                pose_bone.rotation_mode = "QUATERNION"
                for offset, sample in enumerate(samples):
                    frame = frame_start + offset
                    pose_bone.location = tuple(float(v) for v in sample[:3])
                    # RED AI stores quaternion as XYZW; Blender expects WXYZ.
                    pose_bone.rotation_quaternion = (float(sample[6]), float(sample[3]), float(sample[4]), float(sample[5]))
                    pose_bone.keyframe_insert(data_path="location", frame=frame, group=bone_name)
                    pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bone_name)
            scene.render.fps = fps
            scene.frame_start, scene.frame_end = frame_start, frame_end
            _ensure_object_mode(bpy)
            _select_only(bpy, arm)
            with _view3d_override(bpy):
                bpy.ops.object.mode_set(mode="POSE")
                bpy.ops.pose.select_all(action="SELECT")
                bpy.ops.nla.bake(
                    frame_start=frame_start, frame_end=frame_end,
                    only_selected=True, visual_keying=True,
                    clear_constraints=False, use_current_action=True,
                    bake_types={"POSE"},
                )
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.context.view_layer.update()
            scene.frame_set(frame_start)
            export_set = [arm] + meshes
            bpy.ops.object.select_all(action="DESELECT")
            for item in export_set:
                item.select_set(True)
            bpy.context.view_layer.objects.active = arm
            requested.parent.mkdir(parents=True, exist_ok=True)
            output = requested
            suffix = 2
            while output.exists():
                output = requested.with_name(f"{requested.stem}_{suffix}{requested.suffix}")
                suffix += 1
            if fmt == "glb":
                bpy.ops.export_scene.gltf(
                    filepath=str(output), export_format="GLB",
                    use_selection=True, export_animations=True,
                    export_skins=True, export_morph=True,
                )
            else:
                bpy.ops.export_scene.fbx(
                    filepath=str(output), use_selection=True,
                    apply_scale_options="FBX_SCALE_ALL", apply_unit_scale=True,
                    axis_forward="-Z", axis_up="Y", mesh_smooth_type="FACE",
                    add_leaf_bones=False, bake_anim=True,
                    bake_anim_use_all_actions=False, bake_anim_simplify_factor=0.0,
                )
            if not output.is_file() or output.stat().st_size <= 0:
                raise RuntimeError("Blender export did not create a non-empty animation file.")
            return {
                "ok": True, "filepath": str(output), "format": fmt,
                "armature": arm.name, "skinned_meshes": [mesh.name for mesh in meshes],
                "action": created_action.name, "frame_range": [frame_start, frame_end],
                "fps": fps, "size_bytes": output.stat().st_size,
                "note": "Exported selected skinned meshes and armature with baked animation. Runtime import into the target application remains to be verified.",
            }
        except Exception as exc:
            if output is not None:
                try:
                    output.unlink(missing_ok=True)
                except OSError:
                    pass
            if arm.animation_data:
                arm.animation_data.action = previous_action
            scene.render.fps = previous_fps
            scene.frame_start, scene.frame_end = previous_range
            scene.frame_set(previous_frame)
            if created_action is not None and created_action.users == 0:
                bpy.data.actions.remove(created_action)
            return {"ok": False, "error": f"Character animation bake/export failed; previous action and scene timing were restored: {type(exc).__name__}: {exc}"}
        finally:
            _ensure_object_mode(bpy)
            bpy.ops.object.select_all(action="DESELECT")
            for item in previous_selected:
                if item.name in bpy.data.objects:
                    item.select_set(True)
            if previous_active is not None and previous_active.name in bpy.data.objects:
                bpy.context.view_layer.objects.active = previous_active

    if action == "bake_animation":
        obj = _resolve_object(bpy, params.get("target") or params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "No object/armature to bake animation for."}
        _ensure_object_mode(bpy)
        _select_only(bpy, obj)
        f_start = max(1, int(params.get("frame_start", bpy.context.scene.frame_start)))
        f_end = max(f_start + 1, int(params.get("frame_end", bpy.context.scene.frame_end)))
        bake_types = {"POSE", "OBJECT"} if obj.type == "ARMATURE" else {"OBJECT"}
        with _view3d_override(bpy):
            bpy.ops.nla.bake(
                frame_start=f_start,
                frame_end=f_end,
                only_selected=True,
                visual_keying=True,
                clear_constraints=bool(params.get("clear_constraints", False)),
                use_current_action=True,
                bake_types=bake_types,
            )
        return {"ok": True, "object_name": obj.name, "baked_frames": [f_start, f_end], "bake_types": sorted(bake_types)}

    if action == "bake_textures":
        requested_target = params.get("target") or params.get("object_name")
        obj = _resolve_object(bpy, requested_target)
        if obj is None and not requested_target:
            active = bpy.context.view_layer.objects.active
            obj = active if active is not None and active.type == "MESH" else None
        if requested_target and obj is None:
            return {"ok": False, "error": f"Texture-bake target '{requested_target}' was not found; no active-object fallback was used."}
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "Texture baking requires a MESH object."}
        _ensure_object_mode(bpy)
        _select_only(bpy, obj)
        if len(obj.data.uv_layers) == 0:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            try:
                bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")

        out_dir = Path(str(params["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        res = int(params.get("resolution", 1024))
        samples = int(params.get("samples", 32))
        margin = int(params.get("margin", 8))
        bake_types = list(params.get("bake_types") or ["AO", "NORMAL"])

        if not obj.data.materials:
            mat = bpy.data.materials.new(name=f"{obj.name}_BakeMat")
            mat.use_nodes = True
            obj.data.materials.append(mat)
        mat = obj.data.materials[0]
        mat.use_nodes = True
        tree = mat.node_tree

        scene = bpy.context.scene
        prev_engine = scene.render.engine
        prev_samples = getattr(scene.cycles, "samples", 32)
        previous_active_node = tree.nodes.active
        saved_files: Dict[str, str] = {}
        created_images = []
        created_nodes = []
        wire_material = bool(params.get("wire_material", True))
        try:
            scene.render.engine = "CYCLES"
            scene.cycles.samples = samples
            scene.render.bake.margin = margin
            for btype in bake_types:
                img_name = f"{obj.name}_{btype}"
                img = bpy.data.images.new(img_name, width=res, height=res, is_data=(btype in {"AO", "NORMAL", "ROUGHNESS"}))
                created_images.append(img)
                tex_node = tree.nodes.new(type="ShaderNodeTexImage")
                created_nodes.append(tex_node)
                tex_node.image = img
                tree.nodes.active = tex_node
                with _view3d_override(bpy):
                    bpy.ops.object.bake(type=btype, margin=margin, use_clear=True)
                out_file = out_dir / f"{obj.name}_{btype.lower()}.png"
                img.file_format = "PNG"
                img.filepath_raw = str(out_file)
                img.save()
                saved_files[btype.lower()] = str(out_file)
                if not wire_material:
                    tree.nodes.remove(tex_node)
                    created_nodes.remove(tex_node)
                    bpy.data.images.remove(img)
                    created_images.remove(img)
        except Exception:
            # Do not leave partially-created maps or orphaned image nodes after a failed bake.
            for node in reversed(created_nodes):
                if node.id_data is tree:
                    tree.nodes.remove(node)
            for image in reversed(created_images):
                if image.name in bpy.data.images:
                    bpy.data.images.remove(image)
            for file_path in saved_files.values():
                try:
                    Path(file_path).unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            scene.render.engine = prev_engine
            if hasattr(scene, "cycles"):
                scene.cycles.samples = prev_samples
            tree.nodes.active = previous_active_node if previous_active_node and previous_active_node.name in tree.nodes else None
        return {"ok": True, "object_name": obj.name, "resolution": res, "samples": samples, "baked_files": saved_files}

    if action == "render_preview":
        scene = bpy.context.scene
        fp = Path(str(params["filepath"]))
        fp.parent.mkdir(parents=True, exist_ok=True)
        if scene.camera is None:
            execute_bpy_action("setup_camera", {"location": [4.5, -4.5, 3.0], "look_at": [0.0, 0.0, 0.8]})
        if not any(o.type == "LIGHT" for o in scene.objects):
            execute_bpy_action("setup_lighting", {"rig": "studio_3point", "energy": 1200.0})
        engines = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
        background = bool(getattr(bpy.app, "background", False))
        if background or params.get("use_cycles"):
            order = ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
        else:
            order = ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES")
        candidates = []
        for want in order:
            if want in engines and want not in candidates:
                candidates.append(want)
        if not candidates:
            candidates = engines[:1]
        res = int(params.get("resolution", 640))
        scene.render.resolution_x = scene.render.resolution_y = res
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(fp)
        samples = max(4, min(256, int(params.get("samples", 24))))
        last_error = None
        for engine in candidates:
            try:
                scene.render.engine = engine
                if engine == "CYCLES":
                    scene.cycles.samples = samples
                    scene.cycles.device = str(params.get("cycles_device", "CPU")).upper()
                bpy.ops.render.render(write_still=True)
                if fp.is_file() and fp.stat().st_size > 0:
                    return {"ok": True, "filepath": str(fp), "engine": engine, "size_bytes": fp.stat().st_size}
                last_error = f"{engine} produced no image file."
            except Exception as exc:
                last_error = f"{engine}: {type(exc).__name__}: {exc}"
                continue
        return {"ok": False, "error": f"Render failed on all available engines ({last_error})."}

    if action == "export_asset":
        requested_filepath = Path(str(params["filepath"]))
        requested_filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath = requested_filepath
        suffix = 2
        while (
            filepath.exists()
            or any(filepath.parent.glob(f"{filepath.stem}.*"))
            or any(filepath.parent.glob(f"{filepath.stem}_*"))
        ):
            filepath = requested_filepath.with_name(f"{requested_filepath.stem}_{suffix}{requested_filepath.suffix}")
            suffix += 1
        fmt = str(params.get("format", filepath.suffix.lstrip("."))).lower()
        selected_only = bool(params.get("selected_only", False))
        if params.get("object_name"):
            target_obj = _resolve_object(bpy, params.get("object_name"))
            if target_obj is None:
                return {"ok": False, "error": f"export_asset object not found: {params.get('object_name')}"}
            _select_only(bpy, target_obj)
            selected_only = True
        if fmt == "fbx":
            fbx_kwargs = dict(
                filepath=str(filepath),
                use_selection=selected_only,
                apply_scale_options="FBX_SCALE_ALL",
                apply_unit_scale=True,
                axis_forward="-Z",
                axis_up="Y",
                mesh_smooth_type="FACE",
                add_leaf_bones=False,
                bake_anim=True,
                bake_anim_use_all_actions=True,
                bake_anim_simplify_factor=0.0,
                path_mode="COPY",
                embed_textures=True,
            )
            try:
                bpy.ops.export_scene.fbx(**fbx_kwargs)
            except TypeError:
                fbx_kwargs.pop("embed_textures", None)
                bpy.ops.export_scene.fbx(**fbx_kwargs)
        elif fmt in {"glb", "gltf"}:
            gltf_kwargs = dict(
                filepath=str(filepath),
                export_format="GLB" if fmt == "glb" else "GLTF_SEPARATE",
                export_animations=True,
                use_selection=selected_only,
            )
            try:
                bpy.ops.export_scene.gltf(**gltf_kwargs)
            except TypeError:
                gltf_kwargs.pop("use_selection", None)
                bpy.ops.export_scene.gltf(**gltf_kwargs)
        elif fmt == "obj":
            if hasattr(bpy.ops.wm, "obj_export"):
                obj_kwargs = dict(filepath=str(filepath), export_materials=True, path_mode="COPY", export_selected_objects=selected_only)
                try:
                    bpy.ops.wm.obj_export(**obj_kwargs)
                except TypeError:
                    bpy.ops.wm.obj_export(filepath=str(filepath))
            else:
                bpy.ops.export_scene.obj(filepath=str(filepath), use_selection=selected_only)
        elif fmt == "stl":
            if hasattr(bpy.ops.wm, "stl_export"):
                stl_kwargs = dict(filepath=str(filepath), export_selected_objects=selected_only)
                try:
                    bpy.ops.wm.stl_export(**stl_kwargs)
                except TypeError:
                    bpy.ops.wm.stl_export(filepath=str(filepath))
            else:
                bpy.ops.export_mesh.stl(filepath=str(filepath), use_selection=selected_only)
        else:
            return {"ok": False, "error": f"Unsupported export format: {fmt}"}
        result = {"ok": True, "filepath": str(filepath), "size_bytes": filepath.stat().st_size if filepath.exists() else 0}
        if params.get("return_base64") and filepath.is_file():
            if filepath.stat().st_size > 42 * 1024 * 1024:
                return {"ok": False, "error": "Export exceeds 42 MiB transfer limit."}
            result["file_data_base64"] = base64.b64encode(filepath.read_bytes()).decode("ascii")
            result["filename"] = filepath.name
        return result

    if action == "delete_object":
        if not confirmed:
            return {"ok": False, "error": "Destructive action delete_object requires confirmation."}
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "Object not found."}
        name = obj.name
        bpy.data.objects.remove(obj, do_unlink=True)
        return {"ok": True, "deleted": name}

    if action == "clear_scene":
        if not confirmed:
            return {"ok": False, "error": "Destructive action clear_scene requires confirmation."}
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        return {"ok": True, "cleared": True}

    return {"ok": False, "error": f"Unhandled action: {action}"}


def start_bridge_server(host: str = "127.0.0.1", port: int = 9876, token: Optional[str] = None) -> None:
    import bpy

    task_queue: queue.Queue = queue.Queue()
    auth_token = token or os.environ.get("RED_AI_BLENDER_TOKEN", "")
    # Never expose a command-execution socket on a non-loopback interface
    # without a shared secret. Prefer a private VPN address (e.g. Tailscale),
    # not a public port-forward.
    import ipaddress
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = host.lower() == "localhost"
    if not is_loopback and not auth_token:
        raise RuntimeError(
            "Refusing to bind the RED AI Blender bridge to a network interface without "
            "RED_AI_BLENDER_TOKEN. Use a private VPN and a strong shared token."
        )

    def _process_main_thread_queue():
        while not task_queue.empty():
            payload, done_event, box = task_queue.get_nowait()
            try:
                box["response"] = execute_bpy_action(
                    action=str(payload.get("action", "")),
                    params=dict(payload.get("params") or {}),
                    confirmed=bool(payload.get("confirmed", False)),
                )
            except Exception as exc:
                box["response"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            finally:
                done_event.set()
        return 0.05

    bpy.app.timers.register(_process_main_thread_queue, persistent=True)

    def _handle_client(conn: socket.socket):
        with conn:
            data = b""
            conn.settimeout(120.0)
            while not data.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
                if len(data) > 64 * 1024 * 1024:
                    conn.sendall((json.dumps({"ok": False, "error": "Request exceeds 64 MiB bridge limit."}) + "\n").encode("utf-8"))
                    return
            if not data:
                return
            try:
                req = json.loads(data.decode("utf-8").strip())
            except Exception as exc:
                conn.sendall((json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}) + "\n").encode("utf-8"))
                return

            if auth_token:
                supplied = str(req.get("token", ""))
                if not hmac.compare_digest(auth_token, supplied):
                    conn.sendall((json.dumps({"ok": False, "error": "Unauthorized token"}) + "\n").encode("utf-8"))
                    return

            done = threading.Event()
            box: Dict[str, Any] = {}
            task_queue.put((req, done, box))
            done.wait(timeout=300.0)
            resp = box.get("response", {"ok": False, "error": "Blender main-thread execution timed out."})
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def _serve():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, int(port)))
        srv.listen(8)
        print(f"[RED AI Blender Bridge] Listening on {host}:{port} (Blender {'.'.join(map(str, bpy.app.version))})")
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()

    threading.Thread(target=_serve, daemon=True).start()
    return _process_main_thread_queue


if __name__ == "__main__":
    h = os.environ.get("RED_AI_BLENDER_HOST", "127.0.0.1")
    p = int(os.environ.get("RED_AI_BLENDER_PORT", "9876"))
    pump_queue = start_bridge_server(host=h, port=p)
    # If launched in --background mode, actively pump main-thread queue because GUI timers do not run
    import bpy

    if bpy.app.background:
        import time

        while True:
            pump_queue()
            time.sleep(0.05)
