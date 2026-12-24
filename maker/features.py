"""Character features. Runs inside Blender (imported by blender_brain)."""
import math

import bpy
from mathutils import Quaternion, Vector
from mathutils.geometry import intersect_point_line


def bounds(obj):
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    low = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    return pts, low, high


def fill_unweighted(obj, arm):
    """Bone heat often fails on generated meshes: give leftovers to the nearest bone."""
    missed = [v for v in obj.data.vertices if not any(g.weight > 0 for g in v.groups)]
    bones = [(b.name, b.head_local, b.tail_local) for b in arm.data.bones]
    groups = {n: obj.vertex_groups.get(n) or obj.vertex_groups.new(name=n) for n, _, _ in bones}
    for v in missed:
        def distance(bone):
            _, head, tail = bone
            point, t = intersect_point_line(v.co, head, tail)
            point = head if t < 0 else tail if t > 1 else point
            return (v.co - point).length
        groups[min(bones, key=distance)[0]].add([v.index], 1.0, "REPLACE")
    return len(missed)


def humanoid_rig(state):
    """Biped fitted to an upright A/T-pose character facing -Y."""
    obj = state["mesh"]
    pts, low, high = bounds(obj)
    h, cx, cy = high.z - low.z, (low.x + high.x) / 2, (low.y + high.y) / 2

    def at(x, z, y=0.0):
        return Vector((cx + x * h, cy + y * h, low.z + z * h))

    data = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("rig", data)
    bpy.context.collection.objects.link(arm)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, head, tail, parent=None):
        b = data.edit_bones.new(name)
        b.head, b.tail, b.parent = head, tail, parent
        return b

    hips = bone("hips", at(0, .50), at(0, .60))
    spine = bone("spine", hips.tail, at(0, .70), hips)
    chest = bone("chest", spine.tail, at(0, .82), spine)
    neck = bone("neck", chest.tail, at(0, .87), chest)
    bone("head", neck.tail, at(0, 1.0), neck)
    for side, sign in (("L", 1), ("R", -1)):
        feet = [abs(p.x - cx) / h for p in pts if p.z < low.z + .15 * h and (p.x - cx) * sign > 0]
        leg = sum(feet) / len(feet) if feet else .07
        thigh = bone(f"thigh.{side}", at(sign * leg, .50), at(sign * leg, .28, -.01), hips)
        shin = bone(f"shin.{side}", thigh.tail, at(sign * leg, .05), thigh)
        bone(f"foot.{side}", shin.tail, at(sign * leg, .02, -.09), shin)
        tip = max(pts, key=lambda p: (p.x - cx) * sign)
        shoulder = at(sign * .11, .79)
        elbow = shoulder.lerp(tip, .5)
        upper = bone(f"upper_arm.{side}", shoulder, elbow, chest)
        bone(f"forearm.{side}", elbow, tip, upper)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    state["rig"] = arm
    filled = fill_unweighted(obj, arm)
    if filled:
        state["warnings"].append(f"rig: {filled} vertices weighted by nearest bone, check deformation")


def walk(state, frames=32):
    """In-place walk cycle for the humanoid rig."""
    arm = state.get("rig")
    if not arm or "thigh.L" not in arm.pose.bones:
        raise ValueError("walk needs a humanoid_rig step first")
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames + 1
    height = arm.data.bones["head"].tail_local.z - arm.data.bones["foot.L"].tail_local.z

    def turn(name, degrees, frame):
        pose = arm.pose.bones[name]
        rest = pose.bone.matrix_local.to_3x3()
        world = Quaternion((1, 0, 0), math.radians(degrees)).to_matrix()
        pose.rotation_mode = "QUATERNION"
        pose.rotation_quaternion = (rest.inverted() @ world @ rest).to_quaternion()
        pose.keyframe_insert("rotation_quaternion", frame=frame)

    for f in range(1, frames + 2, 2):
        p = 2 * math.pi * (f - 1) / frames
        for side, offset in (("L", 0), ("R", math.pi)):
            swing = math.sin(p + offset)
            turn(f"thigh.{side}", -28 * swing, f)
            turn(f"shin.{side}", 45 * max(0, math.cos(p + offset)) + 5, f)
            turn(f"upper_arm.{side}", 18 * swing, f)
            turn(f"forearm.{side}", -12 - 8 * max(0, -swing), f)
        hips = arm.pose.bones["hips"]
        hips.location.y = 0.012 * height * math.cos(2 * p)
        hips.keyframe_insert("location", frame=f)


def cape(state, color=(0.35, 0.02, 0.02, 1), res=24):
    """Simulated cape pinned at the shoulders, stored as shape keys so it exports."""
    arm, body = state.get("rig"), state["mesh"]
    if not arm or "chest" not in arm.pose.bones:
        raise ValueError("cape needs a humanoid_rig step first")
    scene = bpy.context.scene
    pts, low, high = bounds(body)
    h = high.z - low.z
    top = low.z + .80 * h
    back = max(p.y for p in pts if abs(p.z - top) < .06 * h) + .012 * h
    cx = (low.x + high.x) / 2
    verts, faces = [], []
    for row in range(res + 1):
        t = row / res
        for col in range(res + 1):
            u = col / res - .5
            verts.append((cx + u * h * (.24 + .14 * t), back + .17 * h * t, top - .55 * h * t))
    for row in range(res):
        for col in range(res):
            a = row * (res + 1) + col
            faces.append((a, a + res + 1, a + res + 2, a + 1))
    mesh = bpy.data.meshes.new("cape")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("cape", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("cape")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = .8
    mesh.materials.append(mat)
    obj.vertex_groups.new(name="chest").add(range(len(verts)), 1.0, "REPLACE")
    obj.vertex_groups.new(name="pin").add(range(res + 1), 1.0, "REPLACE")
    obj.modifiers.new("follow", "ARMATURE").object = arm
    cloth = obj.modifiers.new("cloth", "CLOTH")
    cloth.settings.vertex_group_mass = "pin"
    cloth.settings.quality = 6
    cloth.collision_settings.distance_min = .006 * h
    cloth.point_cache.frame_start, cloth.point_cache.frame_end = scene.frame_start, scene.frame_end
    body.modifiers.new("collide", "COLLISION")
    body.collision.thickness_outer = .008 * h

    shapes = []
    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        shapes.append([v.co.copy() for v in evaluated.data.vertices])
    obj.modifiers.clear()
    body.modifiers.remove(body.modifiers["collide"])
    obj.shape_key_add(name="rest", from_mix=False)
    for i, coords in enumerate(shapes):
        key = obj.shape_key_add(name=f"f{i}", from_mix=False)
        for point, co in zip(key.data, coords):
            point.co = co
        for j in range(len(shapes)):
            key.value = 1.0 if i == j else 0.0
            key.keyframe_insert("value", frame=scene.frame_start + j)
    scene.frame_set(scene.frame_start)


def skin(mat, size, tone=(0.55, 0.30, 0.22, 1)):
    """Subsurface skin with pore bump (the bump shows in Blender, not in GLB)."""
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = tone
    bsdf.inputs["Roughness"].default_value = .45
    bsdf.inputs["Subsurface Weight"].default_value = .3
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, .45, .25)
    bsdf.inputs["Subsurface Scale"].default_value = .02 * size
    coords, noise, bump = (nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeTexNoise", "ShaderNodeBump"))
    noise.inputs["Scale"].default_value = 180 / max(size, 1e-6)
    bump.inputs["Strength"].default_value = .15
    bump.inputs["Distance"].default_value = .004 * size
    link(coords.outputs["Object"], noise.inputs["Vector"])
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], bsdf.inputs["Normal"])


def render(state, name="preview", frame=None, angle=30, width=480, height=640, samples=24):
    scene = bpy.context.scene
    if frame is not None:
        scene.frame_set(frame)
    _, low, high = bounds(state["mesh"])
    center, size = (low + high) / 2, max(high - low)
    a = math.radians(angle)
    camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(camera)
    camera.location = center + Vector((math.sin(a), -math.cos(a), .15)) * size * 2.4
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = 70
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 3
    sun.rotation_euler = (math.radians(45), 0, a - math.radians(35))
    world = scene.world or bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (.25, .27, .3, 1)
    scene.camera, scene.render.engine = camera, "CYCLES"
    scene.cycles.samples = samples
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.filepath = str(state["out"] / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    for extra in (camera, sun):
        bpy.data.objects.remove(extra)


def demo_character(state):
    """Simple A-pose mannequin, so the pipeline can be tested without a model file."""
    def limb(a, b, radius):
        a, b = Vector(a), Vector(b)
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=(b - a).length, location=(a + b) / 2, vertices=20)
        bpy.context.object.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        for point in (a, b):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=point)

    before = set(bpy.data.objects)
    limb((0, 0, .92), (0, 0, 1.45), .15)
    for s in (1, -1):
        limb((s * .1, 0, .95), (s * .12, 0, .08), .075)
        limb((s * .12, 0, .06), (s * .12, -.14, .05), .05)
        limb((s * .18, 0, 1.40), (s * .62, 0, 1.0), .052)
    limb((0, 0, 1.45), (0, 0, 1.58), .05)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.13, location=(0, 0, 1.68))
    for part in set(bpy.data.objects) - before:
        part.select_set(True)
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    remesh = obj.modifiers.new("remesh", "REMESH")
    remesh.voxel_size = .018
    bpy.ops.object.modifier_apply(modifier=remesh.name)
    state["mesh"] = obj
