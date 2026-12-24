"""Runs INSIDE Blender: blender -b --factory-startup -P blender_brain.py -- job.json

job = {"mesh": path, "out": dir, "steps": [{"do": name, ...args}]}
"op" steps can call any operator this Blender build registers.
"""
import json, math, os, subprocess, sys, traceback
from contextlib import nullcontext
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features

MAPS = {  # Principled input -> filename keywords
    "Base Color": ("basecolor", "base_color", "albedo", "diffuse", "color"),
    "Roughness": ("rough",),
    "Metallic": ("metal",),
    "Normal": ("normal", "nrm", "nor_"),
}


def catalog():
    """Every operator and its arguments, read from the running Blender."""
    found = {}
    for module in dir(bpy.ops):
        for name in dir(getattr(bpy.ops, module)):
            try:
                rna = getattr(getattr(bpy.ops, module), name).get_rna_type()
            except (KeyError, AttributeError):
                continue
            found[f"{module}.{name}"] = {
                "doc": rna.description,
                "args": {p.identifier: p.type for p in rna.properties if p.identifier != "rna_type"},
            }
    return found


def select(obj):
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def do_import(state, path):
    ext = Path(path).suffix.lower()
    before = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise ValueError(f"unsupported mesh type: {ext}")
    meshes = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    if not meshes:
        raise ValueError("no mesh in file")
    select(meshes[0])
    for m in meshes:
        m.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    state["mesh"] = obj


def do_cleanup(state, max_faces=60000, merge=0.0001):
    obj = state["mesh"]
    select(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=merge)
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.calc_loop_triangles()
    tris = len(obj.data.loop_triangles)
    if tris > max_faces:
        mod = obj.modifiers.new("decimate", "DECIMATE")
        mod.ratio = max_faces / tris
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.shade_smooth()


def do_uv(state):
    if state["mesh"].data.uv_layers and features.textured(state["mesh"]):
        return  # new UVs would scramble the model's own textures
    select(state["mesh"])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")


def find_map(folder, keys):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".exr"))
    for key in keys:
        for p in files:
            if key in p.name.lower():
                return p
    return None


def do_material(state, textures=None, color=(0.6, 0.6, 0.6, 1), roughness=0.5, preset=None):
    if not textures and not preset and features.textured(state["mesh"]):
        return  # keep the textures the model came with
    mat = bpy.data.materials.new("maker_mat")
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    if preset == "skin":
        features.skin(mat, max(state["mesh"].dimensions))
    if textures:
        used = []
        for socket, keys in MAPS.items():
            path = find_map(textures, keys)
            if not path:
                continue
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(str(path))
            if socket != "Base Color":
                tex.image.colorspace_settings.name = "Non-Color"
            if socket == "Normal":
                normal = nodes.new("ShaderNodeNormalMap")
                link(tex.outputs["Color"], normal.inputs["Color"])
                link(normal.outputs["Normal"], bsdf.inputs["Normal"])
            else:
                link(tex.outputs["Color"], bsdf.inputs[socket])
            used.append(path.name)
        if not used:
            raise ValueError(f"no PBR maps recognised in {textures}")
        state["textures"] = used
    state["mesh"].data.materials.clear()
    state["mesh"].data.materials.append(mat)


def do_bake(state, size=1024, samples=16, kind="AO"):
    obj = state["mesh"]
    select(obj)
    if not obj.data.uv_layers:
        do_uv(state)
    if not obj.data.materials:
        do_material(state)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    image = bpy.data.images.new(f"bake_{kind.lower()}", size, size)
    for mat in obj.data.materials:
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.nodes.active = node
    bpy.ops.object.bake(type=kind)
    image.filepath_raw = str(state["out"] / f"{kind.lower()}.png")
    image.file_format = "PNG"
    image.save()


def do_rig(state, bones=4):
    """Spine chain with automatic weights. Not a humanoid skeleton."""
    obj = state["mesh"]
    zs = [(obj.matrix_world @ v.co).z for v in obj.data.vertices]
    cx, cy = obj.location.x, obj.location.y
    low, step = min(zs), (max(zs) - min(zs)) / bones
    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    bpy.context.collection.objects.link(arm)
    select(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    parent = None
    for i in range(bones):
        bone = arm.data.edit_bones.new(f"spine_{i}")
        bone.head = (cx, cy, low + step * i)
        bone.tail = (cx, cy, low + step * (i + 1))
        bone.parent, bone.use_connect = parent, parent is not None
        parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    select(arm)
    obj.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    state["rig"] = arm
    unweighted = sum(1 for v in obj.data.vertices if not v.groups)
    if unweighted:
        state["warnings"].append(f"rig: {unweighted} vertices got no weight")


def do_animate(state, frames=48, sway=4.0):
    arm = state.get("rig")
    if not arm:
        raise ValueError("animate needs a rig step first")
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames + 1
    for i, bone in enumerate(arm.pose.bones):
        bone.rotation_mode = "XYZ"
        for f in range(1, frames + 2, max(1, frames // 8)):
            phase = 2 * math.pi * (f - 1) / frames
            bone.rotation_euler.x = math.radians(sway) * math.sin(phase - i * 0.6)
            bone.keyframe_insert("rotation_euler", frame=f)


def do_export(state, formats=("glb", "fbx", "blend")):
    for fmt in formats:
        path = str(state["out"] / f"model.{fmt}")
        if fmt == "glb":
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_animation_mode="SCENE",
                                      export_anim_scene_split_object=False)
        elif fmt == "fbx":
            bpy.ops.export_scene.fbx(filepath=path, add_leaf_bones=False, path_mode="COPY",
                                     embed_textures=True, object_types={"ARMATURE", "MESH"})
        elif fmt == "blend":
            bpy.ops.wm.save_as_mainfile(filepath=path)
        else:
            raise ValueError(f"unknown format {fmt}")


def window_context(editor="VIEW_3D"):
    """GUI mode only: turn the largest editor into the one an operator needs."""
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = editor
    with bpy.context.temp_override(window=window):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)  # let the editor initialise
    region = next(r for r in area.regions if r.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def do_op(state, name, args=None):
    """Generic access to any bpy.ops operator."""
    module, op = name.split(".", 1)
    result = getattr(getattr(bpy.ops, module), op)(**(args or {}))
    if "FINISHED" not in result:
        raise RuntimeError(f"{name} returned {result}")


STEPS = {"import": do_import, "cleanup": do_cleanup, "uv": do_uv, "material": do_material,
         "bake": do_bake, "rig": do_rig, "animate": do_animate, "export": do_export, "op": do_op,
         "humanoid_rig": features.humanoid_rig, "walk": features.walk, "cape": features.cape,
         "render": features.render, "demo": features.demo_character, "lowpoly": features.lowpoly}


def run(job):
    out = Path(job["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    state = {"out": out, "warnings": [], "info": {}, "gui": bool(job.get("gui"))}
    report = {"blender": bpy.app.version_string, "steps": [], "ok": True}
    if job.get("catalog"):
        ops = catalog()
        (out / "operators.json").write_text(json.dumps(ops, indent=1))
        report["operators"] = len(ops)
    steps = ([{"do": "import", "path": job["mesh"]}] if job.get("mesh") else []) + job.get("steps", [])
    for step in steps:
        args = {k: v for k, v in step.items() if k not in ("do", "area")}
        try:
            if step.get("area") and not state["gui"]:
                raise ValueError("area needs GUI mode (--gui)")
            with window_context(step.get("area", "VIEW_3D")) if state["gui"] else nullcontext():
                STEPS[step["do"]](state, **args)
            report["steps"].append({"do": step["do"], "ok": True})
        except Exception as exc:
            traceback.print_exc()
            report.update(ok=False)
            report["steps"].append({"do": step["do"], "ok": False, "error": str(exc)})
            break
    report["warnings"] = state["warnings"]
    report.update(state["info"])
    report["textures"] = state.get("textures", [])
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report["ok"]


def run_in_window(job):
    """Run after the window exists, then screenshot the virtual display and quit."""
    result = {"code": 1}

    def work():
        try:
            result["code"] = 0 if run(job) else 1
            with window_context():
                if bpy.context.object and bpy.context.object.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                bpy.ops.object.select_all(action="SELECT")
                bpy.ops.view3d.view_selected()
        except Exception:
            traceback.print_exc()
        bpy.app.timers.register(finish, first_interval=8, persistent=True)

    def finish():
        shot = Path(job["out"]) / "window.png"
        if subprocess.run(f'xwd -root -silent | convert xwd:- "{shot}"', shell=True).returncode:
            print("screenshot skipped: install x11-apps and imagemagick")
        sys.stdout.flush()
        os._exit(result["code"])

    bpy.context.preferences.view.show_splash = False
    bpy.app.timers.register(work, first_interval=2, persistent=True)


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    if job.get("gui"):
        run_in_window(job)
    else:
        sys.exit(0 if run(job) else 1)
