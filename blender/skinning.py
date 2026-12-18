"""Automatic skinning weights (Blender bone heat) with a nearest-bone fallback."""
import bpy
from mathutils.geometry import intersect_point_line


def auto_skin(mesh_obj, arm_obj):
    """Parent mesh to armature with automatic weights. Returns vertices that needed the fallback."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    missing = [v for v in mesh_obj.data.vertices if sum(g.weight for g in v.groups) < 1e-4]
    for v in missing:
        def distance(bone):
            point, t = intersect_point_line(v.co, bone.head_local, bone.tail_local)
            if t < 0:
                point = bone.head_local
            elif t > 1:
                point = bone.tail_local
            return (v.co - point).length

        bone = min(arm_obj.data.bones, key=distance)
        group = mesh_obj.vertex_groups.get(bone.name) or mesh_obj.vertex_groups.new(name=bone.name)
        group.add([v.index], 1.0, "REPLACE")

    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    return len(missing)
