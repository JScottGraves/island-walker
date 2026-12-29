"""Find z-fighting in a .blend: drawn faces of different objects that lie in the same plane and
overlap, so neither is nearer and the GPU flips between them pixel by pixel. Faces either way
round count (buildings draw both sides).

    /path/to/blender-python models/zfight_check.py models/control-tower.blend [--tol 0.0005]

Colliders (COL_, FLOOR_, WALL_, RAMP_) and hidden objects are skipped. A pair is reported only
where their overlap is visible: not buried inside another drawn box-shaped object. Exits 1 if
any pair is found, so it can run as a check after a build script.

Needs shapely in Blender's Python (`pip install shapely`).
"""

import argparse
import sys
from collections import defaultdict

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

COLLIDERS = ("COL_", "FLOOR_", "WALL_", "RAMP_")


def faces(tol):
    """Every drawn face in world space: (object, normal, offset, 3D points)."""
    out = []
    deps = bpy.context.evaluated_depsgraph_get()
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.hide_render or ob.name.startswith(COLLIDERS):
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        mw = ob.matrix_world
        nm = mw.to_3x3().inverted().transposed()
        for p in me.polygons:
            if p.area < 1e-8:
                continue
            n = (nm @ p.normal).normalized()
            pts = [mw @ me.vertices[v].co for v in p.vertices]
            out.append((ob.name, n, n.dot(pts[0]), pts))
        ev.to_mesh_clear()
    return out


def plane_key(n, d, tol):
    """A bucket for a plane: its normal to ~0.5° and its offset to the tolerance (neighbouring
    buckets are searched too)."""
    k = (round(n.x * 100), round(n.y * 100), round(n.z * 100))
    if next((c for c in k if c != 0), 0) < 0:      # either way round: one bucket
        k, d = tuple(-c for c in k), -d
    return k, round(d / tol)


def basis(n):
    a = Vector((1, 0, 0)) if abs(n.x) < 0.9 else Vector((0, 1, 0))
    u = n.cross(a).normalized()
    return u, n.cross(u)


def solids():
    """Every drawn object as a BVH in world space, to tell whether a point is inside it."""
    out = []
    deps = bpy.context.evaluated_depsgraph_get()
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.hide_render or ob.name.startswith(COLLIDERS):
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        mw = ob.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        polys = [list(p.vertices) for p in me.polygons]
        ev.to_mesh_clear()
        if not polys:
            continue
        lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
        hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
        out.append((ob.name, lo, hi, BVHTree.FromPolygons(verts, polys)))
    return out


DIRS = [Vector(d).normalized() for d in ((0.13, 0.27, 1), (0.31, -1, 0.17), (-1, 0.21, -0.37))]


def inside(q, tree):
    """Whether q is inside a closed mesh: an odd number of crossings, by most of three rays."""
    votes = 0
    for d in DIRS:
        n, o = 0, q.copy()
        while True:
            hit = tree.ray_cast(o, d)
            if hit[0] is None:
                break
            n += 1
            o = hit[0] + d * 1e-5
        votes += n % 2
    return votes >= 2


def buried(point, n, names, boxes, eps=0.003):
    """Whether a point on the shared plane is inside some other drawn object, a little in front
    of the plane (the faces' visible side)."""
    q = point + n * eps
    for name, lo, hi, tree in boxes:
        if name in names:
            continue
        if all(lo[i] - 1e-5 < q[i] < hi[i] + 1e-5 for i in range(3)) and inside(q, tree):
            return True
    return False


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("blend")
    ap.add_argument("--tol", type=float, default=0.0005, help="planes closer than this fight (m)")
    ap.add_argument("--min-area", type=float, default=1e-4, help="ignore overlaps smaller (m²)")
    a = ap.parse_args(argv)
    bpy.ops.wm.open_mainfile(filepath=a.blend)
    fs = faces(a.tol)
    buckets = defaultdict(list)
    for i, (_, n, d, _) in enumerate(fs):
        buckets[plane_key(n, d, a.tol)].append(i)
    boxes = solids()
    found = defaultdict(float)
    where = {}
    for (nk, dk), idx in buckets.items():
        cand = idx + [j for dd in (-1, 1) for j in buckets.get((nk, dk + dd), [])]
        for ii, i in enumerate(idx):
            oi, n, d, pi = fs[i]
            u, v = basis(n)
            P = Polygon([(p.dot(u), p.dot(v)) for p in pi])
            if not P.is_valid:
                P = P.buffer(0)
            for j in cand:
                if j <= i and j in idx:
                    continue
                oj, nj, dj, pj = fs[j]
                if oi == oj or abs(d * (1 if n.dot(nj) > 0 else -1) - dj) > a.tol or abs(n.dot(nj)) < 0.9999:
                    continue
                same = n.dot(nj) > 0
                Q = Polygon([(p.dot(u), p.dot(v)) for p in pj])
                if not Q.is_valid:
                    Q = Q.buffer(0)
                inter = P.intersection(Q)
                if inter.area < a.min_area:
                    continue
                # Sample the overlap; drop it if it's all inside another box.
                c = inter.representative_point()
                pt = u * c.x + v * c.y + n * d
                if same and buried(pt, n, {oi, oj}, boxes):
                    continue
                # Facing each other (the renderer draws both sides): seen only where one side
                # of the shared plane is open, which two boxes touching never leave.
                if not same and buried(pt, n, set(), boxes) and buried(pt, -n, set(), boxes):
                    continue
                key = tuple(sorted((oi, oj)))
                found[key] += inter.area
                where[key] = (pt, n)
    if not found:
        print("no z-fighting found")
        return 0
    print(f"{len(found)} z-fighting pairs:")
    for key, area in sorted(found.items(), key=lambda kv: -kv[1]):
        pt, n = where[key]
        print(f"  {key[0]} / {key[1]}: {area * 1e4:.0f} cm² at ({pt.x:.2f}, {pt.y:.2f}, {pt.z:.2f}) "
              f"facing ({n.x:.0f}, {n.y:.0f}, {n.z:.0f})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
