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
    "animate_object",
    "modify_geometry",
    "cleanup_mesh",
    "hardops_workflow",
    "boxcutter_workflow",
    "create_pbr_material",
    "apply_pbr_textures",
    "apply_image_texture",
    "assign_material",
    "unwrap_uvs",
    "bake_textures",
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

    if action == "apply_image_texture":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None or obj.type != "MESH":
            return {"ok": False, "error": "Image-texture application requires a target MESH object."}
        image_spec = params.get("image")
        if isinstance(image_spec, dict):
            transfer_dir = Path(tempfile.gettempdir()) / "redai_blender_bridge"
            transfer_dir.mkdir(parents=True, exist_ok=True)
            image_path = transfer_dir / Path(image_spec.get("filename") or "reference.png").name
            try:
                raw_image = base64.b64decode(str(image_spec.get("data_base64") or ""), validate=True)
            except Exception:
                return {"ok": False, "error": "Invalid reference image transfer payload."}
            if len(raw_image) > 24 * 1024 * 1024:
                return {"ok": False, "error": "Reference image exceeds the 24 MiB transfer limit."}
            image_path.write_bytes(raw_image)
        else:
            image_path = Path(str(image_spec))
        if not image_path.is_file():
            return {"ok": False, "error": f"Reference image not found: {image_path}"}
        material_name = str(params.get("material_name") or f"{obj.name}_ImageTexture")[:64]
        mat = bpy.data.materials.get(material_name) or bpy.data.materials.new(name=material_name)
        mat.use_nodes = True
        if not obj.data.materials:
            obj.data.materials.append(mat)
        elif mat.name not in obj.data.materials:
            obj.data.materials[0] = mat
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nodes.clear()
            bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
            output = nodes.new(type="ShaderNodeOutputMaterial")
            links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
        for old_node in [n for n in nodes if n.name.startswith("RED_AI_Reference_Texture")]:
            nodes.remove(old_node)
        image = bpy.data.images.load(str(image_path), check_existing=True)
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.name = "RED_AI_Reference_Texture"
        tex.label = "RED AI Reference Image"
        tex.image = image
        base_input = bsdf.inputs.get("Base Color")
        if base_input is not None:
            for link in list(base_input.links):
                links.remove(link)
            links.new(tex.outputs["Color"], base_input)
        _set_principled_input(bsdf, ["Roughness"], float(params.get("roughness", 0.55)))
        projection = str(params.get("projection", "uv")).lower()
        if projection == "box":
            coord = nodes.new(type="ShaderNodeTexCoord")
            coord.name = "RED_AI_Reference_Coord"
            mapping = nodes.new(type="ShaderNodeMapping")
            mapping.name = "RED_AI_Reference_Mapping"
            links.new(coord.outputs["Object"], mapping.inputs["Vector"])
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            if hasattr(tex, "projection"):
                tex.projection = "BOX"
            if hasattr(tex, "projection_blend"):
                tex.projection_blend = 0.3
        return {
            "ok": True,
            "object_name": obj.name,
            "material_name": mat.name,
            "image_path": str(image_path),
            "projection": projection,
        }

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

    if action == "animate_object":
        obj = _resolve_object(bpy, params.get("object_name"))
        if obj is None:
            return {"ok": False, "error": "Animation target object was not found."}
        keyframes = params.get("keyframes") or []
        if not keyframes:
            return {"ok": False, "error": "animate_object requires at least one keyframe."}
        _ensure_object_mode(bpy)
        previous_frame = int(bpy.context.scene.frame_current)
        inserted = 0
        try:
            for item in keyframes:
                frame = int(item["frame"])
                if frame < 0:
                    return {"ok": False, "error": "Animation frame numbers must be non-negative."}
                bpy.context.scene.frame_set(frame)
                if "location" in item:
                    obj.location = tuple(float(v) for v in item["location"])
                    obj.keyframe_insert(data_path="location", frame=frame, group="RED AI Object Motion")
                    inserted += 1
                if "rotation_deg" in item:
                    obj.rotation_mode = "XYZ"
                    obj.rotation_euler = tuple(math.radians(float(v)) for v in item["rotation_deg"])
                    obj.keyframe_insert(data_path="rotation_euler", frame=frame, group="RED AI Object Motion")
                    inserted += 1
                if "scale" in item:
                    obj.scale = tuple(float(v) for v in item["scale"])
                    obj.keyframe_insert(data_path="scale", frame=frame, group="RED AI Object Motion")
                    inserted += 1
            if inserted == 0:
                return {"ok": False, "error": "Keyframes contained no location, rotation_deg, or scale channels."}
            scene = bpy.context.scene
            scene.frame_start = min(scene.frame_start, min(int(k["frame"]) for k in keyframes))
            scene.frame_end = max(scene.frame_end, max(int(k["frame"]) for k in keyframes))
            return {"ok": True, "object_name": obj.name, "keyframes": len(keyframes), "channels_inserted": inserted,
                    "frame_start": scene.frame_start, "frame_end": scene.frame_end}
        finally:
            bpy.context.scene.frame_set(previous_frame)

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
