"""Generate the three RigVerse characters: skeleton, low-poly mesh, skin weights, GLB.

    python blender/rig_generator.py                      # build all (needs `pip install bpy`)
    python blender/rig_generator.py --export-only max    # re-export after manual weight painting
    blender -b --python blender/rig_generator.py -- --export-only max
"""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "blender")]

from backend.services.rigging import load_characters, skeleton  # noqa: E402
from skinning import auto_skin  # noqa: E402

BLEND_DIR = ROOT / "blender" / "character_files"
GLB_DIR = ROOT / "frontend" / "assets" / "characters"


def bl(v):
    """Project coordinates (Y up, +Z front) -> Blender (Z up, -Y front)."""
    return Vector((float(v[0]), float(-v[2]), float(v[1])))


def material(name, hex_color):
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    node = mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (*linear, 1)
    node.inputs["Roughness"].default_value = 0.75
    return mat


def active():
    return bpy.context.view_layer.objects.active


def sphere(center, radius, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=radius, location=center)
    active().scale = scale
    return active()


def box(center, size):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    active().scale = size
    return active()


def tube(a, b, r1, r2):
    """Tapered limb segment between two points, with rounded ends."""
    d = b - a
    bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=r1, radius2=r2, depth=d.length,
                                    location=(a + b) / 2)
    obj = active()
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = d.to_track_quat("Z", "Y")
    return [obj, sphere(a, r1), sphere(b, r2)]


def body_parts(c, skel):
    """List of (objects, colour key) that make up the body."""
    pt = lambda bone, i: bl(skel[bone][i])
    boxy = c["shape"] == "box"
    r, t = c["limb"], c["torso"]
    parts = []
    hip, spine, chest, neck = pt("hips", 1), pt("spine", 1), pt("chest", 1), pt("neck", 1)
    hw, sw = c["hipWidth"], c["shoulderWidth"]
    if boxy:
        parts.append(([box((hip + spine) / 2, (hw + r, t * 1.3, c["spine"] * 0.6))], "pants"))
        parts.append(([box((spine + neck) / 2, (sw * 0.78, t * 1.5, (neck - spine).z * 1.05))], "shirt"))
    else:
        parts.append(([sphere(hip + Vector((0, 0, 0.02)), t * 0.8, (hw / t / 1.3 + 0.35, 0.85, 0.8))], "pants"))
        parts.append((tube(spine, neck - Vector((0, 0, t * 0.55)), t * 0.78, t * 0.92), "shirt"))
    parts.append((tube(neck - Vector((0, 0, 0.05)), pt("head", 1) + Vector((0, 0, 0.04)), r * 0.8, r * 0.8), "skin"))

    hc = (pt("head", 1) + pt("head", 2)) / 2
    hr = c["head"] / 2
    parts.append(([box(hc, (hr * 1.9, hr * 1.7, hr * 1.8)) if boxy else sphere(hc, hr, (0.95, 0.92, 1.02))], "skin"))

    for s in "LR":
        parts.append((tube(pt("chest", 1) + Vector((0, 0, (neck - chest).z * 0.7)),
                           pt(f"upperArm_{s}", 1), r * 1.3, r * 1.15), "shirt"))
        parts.append((tube(pt(f"upperArm_{s}", 1), pt(f"upperArm_{s}", 2), r * 1.1, r * 0.9), "shirt"))
        parts.append((tube(pt(f"forearm_{s}", 1), pt(f"forearm_{s}", 2), r * 0.9, r * 0.75), "skin"))
        wrist, tip = pt(f"hand_{s}", 1), pt(f"hand_{s}", 2)
        parts.append(([sphere((wrist + tip) / 2, c["hand"] * 0.55, (1.1, 0.7, 0.9))], "shoe" if boxy else "skin"))
        parts.append((tube(pt(f"thigh_{s}", 1), pt(f"thigh_{s}", 2), r * 1.35, r * 1.05), "pants"))
        parts.append((tube(pt(f"shin_{s}", 1), pt(f"shin_{s}", 2), r * 1.05, r * 0.85), "pants"))
        ankle = pt(f"foot_{s}", 1)
        foot_center = Vector((ankle.x, ankle.y - c["foot"] * 0.4, c["ankle"] * 0.55))
        size = (r * 2.3, c["foot"] * 1.25, c["ankle"] * 1.1)
        parts.append(([box(foot_center, size)], "shoe"))
    return parts


def join(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return active()


def build_mesh(c, skel, mats):
    """One watertight mesh (needed for bone-heat weights), coloured by the nearest part."""
    parts = body_parts(c, skel)
    trees, objects = [], []
    bpy.context.view_layer.update()
    for objs, key in parts:
        for o in objs:
            verts = [o.matrix_world @ v.co for v in o.data.vertices]
            trees.append((BVHTree.FromPolygons(verts, [p.vertices for p in o.data.polygons]), key))
            objects.append(o)

    mesh = join(objects)
    mod = mesh.modifiers.new("remesh", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", 0.014
    bpy.ops.object.modifier_apply(modifier=mod.name)

    mesh.data.materials.clear()
    order = list(mats)
    for key in order:
        mesh.data.materials.append(mats[key])
    # Where two parts' surfaces coincide, prefer clothing so sleeve and waist borders stay clean.
    bias = {"shoe": 0.006, "shirt": 0.004, "pants": 0.003}
    for poly in mesh.data.polygons:
        key = min(trees, key=lambda t: t[0].find_nearest(poly.center)[3] - bias.get(t[1], 0))[1]
        poly.material_index = order.index(key)
    # Decimate after colouring so colour borders stay clean.
    mod = mesh.modifiers.new("decimate", "DECIMATE")
    mod.ratio = min(1.0, 7000 / max(1, len(mesh.data.polygons)))
    mod.delimit = {"MATERIAL"}
    bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh.name = "body"
    return mesh


def build_face(c, skel, mats):
    """Eyes, pupils and hair/antenna: rigid details that follow the head bone."""
    hc = (bl(skel["head"][1]) + bl(skel["head"][2])) / 2
    hr = c["head"] / 2
    boxy = c["shape"] == "box"
    front = hr * (0.86 if boxy else 0.82)
    white, dark = material("eyeWhite", "#ffffff"), material("eyeDark", "#1c1c1c")
    pieces = []
    for s in (-1, 1):
        eye = hc + Vector((s * hr * 0.36, -front, hr * 0.12))
        pieces.append((sphere(eye, hr * 0.2, (1, 0.45, 1.15)), white))
        pieces.append((sphere(eye + Vector((0, -hr * 0.09, 0)), hr * 0.1, (1, 0.5, 1.1)), dark))
    pieces.append((box(hc + Vector((0, -front - 0.004, -hr * 0.38)), (hr * 0.5, hr * 0.06, hr * 0.08)), dark))
    if boxy:
        top = hc + Vector((0, 0, hr * 0.9))
        pieces += [(o, mats["accent"]) for o in tube(top, top + Vector((0, 0, hr * 0.55)), 0.012, 0.012)]
        pieces.append((sphere(top + Vector((0, 0, hr * 0.62)), hr * 0.16), mats["accent"]))
    else:
        pieces.append((sphere(hc + Vector((0, hr * 0.14, hr * 0.34)), hr * 0.9, (1.07, 1.0, 0.82)), mats["accent"]))
    for obj, mat in pieces:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    face = join([o for o, _ in pieces])
    face.name = "face"
    face.vertex_groups.new(name="head").add(range(len(face.data.vertices)), 1.0, "REPLACE")
    return face


def build_armature(skel):
    data = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("Armature", data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in skel.items():
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = bl(head), bl(tail)
        if parent:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def export_glb(character_id):
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB_DIR / f"{character_id}.glb"), export_format="GLB",
                              export_animations=False, export_yup=True)


def build(character_id):
    start = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    c, skel = load_characters()[character_id], skeleton(character_id)
    mats = {k: material(k, v) for k, v in c["colors"].items()}
    mesh = build_mesh(c, skel, mats)
    face = build_face(c, skel, mats)
    arm = build_armature(skel)
    fallback = auto_skin(mesh, arm)
    face.parent = arm
    face.modifiers.new("Armature", "ARMATURE").object = arm
    BLEND_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_DIR / f"{character_id}.blend"), compress=True)
    export_glb(character_id)
    return {"rigging_seconds": round(time.perf_counter() - start, 2), "bones": len(skel),
            "vertices": len(mesh.data.vertices), "fallback_weighted_vertices": fallback}


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", metavar="CHARACTER", help="re-export an edited .blend")
    args = parser.parse_args(argv)
    if args.export_only:
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_DIR / f"{args.export_only}.blend"))
        export_glb(args.export_only)
        print("exported", args.export_only)
    else:
        report = {cid: build(cid) for cid in load_characters()}
        (GLB_DIR / "manifest.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
