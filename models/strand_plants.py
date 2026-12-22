"""The coastal strand's shrubs and mats (docs/flora.md §14), built in Blender from code.

Five native plants that grow with naupaka on Oʻahu's beaches and coastal dunes:

  * naio (Myoporum sandwicense): a mounded woody shrub, dense narrow glossy leaves,
    small white flowers.
  * maʻo (Gossypium tomentosum), Hawaiian cotton: an open rounded shrub with grey-green,
    velvety three- to five-lobed leaves and yellow flowers.
  * ʻilima (Sida fallax): low and spreading on the coast, small grey-green toothed leaves
    and orange-yellow flowers.
  * pōhuehue (Ipomoea pes-caprae), beach morning glory: runners across the sand, thick
    notched leaves held up on stalks, pink-purple flowers.
  * ʻākulikuli (Sesuvium portulacastrum), sea purslane: a low succulent mat on red stems.

Each plant is four variants at two levels of detail, stems as tubes and leaves as alpha-tested
cards, like the plants built in Swift (Sources/Flora/Builders.swift). The cards' textures are
modelled here too: a sprig of each plant, rendered from above as an RGBA image.

Run it in the open Blender (through the MCP server; it builds in scenes of its own and leaves
the rest of the file alone), or headless:

    blender -b --factory-startup --python models/strand_plants.py

Writes Sources/Flora/Assets/plants/ID.glb (nodes v0_lod0 … v3_lod1), Sources/Flora/Assets/
ID-leaves.png (512², the card texture) and models/strand-plants.blend.

Materials are named pbr_flora_<FloraMaterial.ID>: the Flora loader (PlantModel) maps them to
its shading table. The engine's plant frame is Blender's: metres, +Z up, the plant's base at
the origin.
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

try:
    REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:   # exec()'d through the MCP server: the caller sets REPO
    REPO = globals().get("REPO") or os.path.expanduser("~/JScottGraves/island-walker-strand")

ASSETS = os.path.join(REPO, "Sources", "Flora", "Assets")
VARIANTS = 4
CARD_PIXELS = 512


def linear(srgb):
    """sRGB 0–255 → linear 0–1 (the render's Standard view writes linear values back as sRGB)."""
    def one(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (one(srgb[0]), one(srgb[1]), one(srgb[2]), 1.0)


def jitter(rng, colour, amount):
    k = 1 + rng.uniform(-amount, amount)
    h = rng.uniform(-amount, amount) * 0.5
    return (colour[0] * k * (1 + h), colour[1] * k, colour[2] * k * (1 - h), 1.0)


def mix(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(4))


# ---------------------------------------------------------------------------------------
# Sprigs: the leaf cards' textures
# ---------------------------------------------------------------------------------------

class Sprig:
    """Flat geometry in the XY plane, coloured per corner, drawn back to front by z."""

    def __init__(self, size, seed):
        self.bm = bmesh.new()
        self.col = self.bm.loops.layers.float_color.new("col")
        self.size = size
        self.rng = random.Random(seed)
        self.z = 0.0

    def _face(self, points, colours):
        self.z += 1e-4
        verts = [self.bm.verts.new((p[0], p[1], self.z)) for p in points]
        face = self.bm.faces.new(verts)
        for loop, c in zip(face.loops, colours):
            loop[self.col] = c
        return face

    def stalk(self, a, b, width0, width1, colour, dark):
        """A stem or leaf stalk from a to b: a tapered strip, darker along its edges."""
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        n = Vector((-d.y, d.x))
        steps = 4
        for k in range(steps):
            t0, t1 = k / steps, (k + 1) / steps
            p0, p1 = a.lerp(b, t0), a.lerp(b, t1)
            w0, w1 = width0 + (width1 - width0) * t0, width0 + (width1 - width0) * t1
            self._face([p0 - n * w0 / 2, p1 - n * w1 / 2, p1 + n * w1 / 2, p0 + n * w0 / 2],
                       [dark, dark, colour, colour])

    def blade(self, base, angle, length, width, shape, edge, mid, tip=None, rows=10, serrate=0.0):
        """A leaf blade along its midrib: three columns (edge, midrib, edge), half-width
        width × shape(t) at t along it. The midrib is lighter; `tip` tints towards the end."""
        base = Vector(base)
        d = Vector((math.cos(angle), math.sin(angle)))
        n = Vector((-d.y, d.x))
        k = 1 + self.rng.uniform(-0.12, 0.12)
        edge, mid = tuple(c * k for c in edge[:3]) + (1.0,), tuple(c * k for c in mid[:3]) + (1.0,)
        bend = self.rng.uniform(-0.25, 0.25) / length

        def at(t, side):
            w = width * shape(t)
            if serrate and 0.15 < t < 0.95:
                w *= 1 - serrate * (((t * 14) % 1.0))
            p = base + d * (t * length) + n * (side * w + bend * (t * length) ** 2)
            return p

        def colour(t, side):
            c = mid if side == 0 else edge
            if tip is not None:
                c = mix(c, tip, max(0.0, t - 0.6) / 0.4 * 0.6)
            return c

        for r in range(rows):
            t0, t1 = r / rows, (r + 1) / rows
            for s0, s1 in ((-1, 0), (0, 1)):
                pts = [at(t0, s0), at(t1, s0), at(t1, s1), at(t0, s1)]
                cols = [colour(t0, s0), colour(t1, s0), colour(t1, s1), colour(t0, s1)]
                if (pts[0] - pts[3]).length < 1e-6 and (pts[1] - pts[2]).length < 1e-6:
                    continue
                self._face(pts, cols)

    def fan(self, centre, radius, centre_colour, edge_colour, steps=48):
        """A round outline (leaf, petal ring, flower) round `centre`: radius(θ) in metres."""
        c = Vector(centre)
        ring = []
        for k in range(steps):
            th = 2 * math.pi * k / steps
            ring.append(c + Vector((math.cos(th), math.sin(th))) * radius(th))
        for k in range(steps):
            a, b = ring[k], ring[(k + 1) % steps]
            self._face([c, a, b], [centre_colour, edge_colour, edge_colour])

    def flower(self, centre, radius, petals, petal, throat, pointed=False, turn=0.0):
        def r(th):
            x = abs(math.cos(petals * (th - turn) / 2))
            return radius * ((0.25 + 0.75 * x ** 2) if pointed else (0.62 + 0.38 * x ** 0.6))
        self.fan(centre, r, throat, petal)

    def object(self, name, collection):
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        return obj


def lanceolate(t):
    return math.sin(math.pi * min(t, 1.0)) ** 0.8 * (1 - 0.35 * t)


def ovate(t):
    return math.sin(math.pi * min(t, 1.0)) ** 0.7 * (1.15 - 0.45 * t)


def oblong(t):
    return (max(t, 0.0) * max(1 - t, 0.0)) ** 0.3 * 1.5


def naio_sprig(seed):
    s = Sprig(0.38, seed)
    rng = s.rng
    leaf_edge, leaf_mid = linear((46, 92, 34)), linear((104, 150, 70))
    twig, twig_dark = linear((112, 96, 74)), linear((70, 58, 44))
    y0 = -0.19
    tip = Vector((rng.uniform(-0.02, 0.02), 0.13))
    s.stalk((0, y0), tip, 0.008, 0.004, twig, twig_dark)
    side = [((0, -0.06), (-0.09, 0.07)), ((0, -0.02), (0.1, 0.09))]
    for a, b in side:
        s.stalk(a, b, 0.005, 0.003, twig, twig_dark)
    # Leaves crowded towards the tips, alternate up the twig.
    stems = [((0, y0), tip, 22)] + [(Vector(a), Vector(b), 9) for a, b in side]
    for a, b, count in stems:
        a, b = Vector(a), Vector(b)
        axis = math.atan2(b.y - a.y, b.x - a.x)
        for k in range(count):
            t = 0.35 + 0.65 * (k / count) ** 0.7
            p = a.lerp(b, t)
            sign = 1 if k % 2 else -1
            angle = axis + sign * rng.uniform(0.35, 0.95) * (1.1 - t * 0.5)
            length = rng.uniform(0.07, 0.11) * (1.05 - 0.3 * t)
            s.blade(p, angle, length, rng.uniform(0.008, 0.011), lanceolate, leaf_edge, leaf_mid)
        for _ in range(2 if count > 10 else 1):
            p = b + Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.0)))
            s.flower(p, 0.007, 5, linear((246, 238, 242)), linear((214, 140, 168)))
    return s


def mao_sprig(seed):
    s = Sprig(0.34, seed)
    rng = s.rng
    edge, mid = linear((112, 132, 96)), linear((168, 182, 146))
    twig, twig_dark = linear((128, 134, 104)), linear((86, 90, 68))
    y0 = -0.17
    tip = Vector((0.01, 0.06))
    s.stalk((0, y0), tip, 0.007, 0.004, twig, twig_dark)
    for k in range(9):
        t = 0.2 + 0.75 * k / 8
        p = Vector((0, y0)).lerp(tip, t)
        sign = 1 if k % 2 else -1
        axis = math.pi / 2 + sign * rng.uniform(0.5, 1.1)
        stalk = rng.uniform(0.025, 0.045)
        q = p + Vector((math.cos(axis), math.sin(axis))) * stalk
        s.stalk(p, q, 0.003, 0.002, twig, twig_dark)
        R = rng.uniform(0.04, 0.055) * (1.1 - 0.3 * t)
        lobes = rng.choice((3, 5))
        c = q + Vector((math.cos(axis), math.sin(axis))) * R * 0.75

        def radius(th, axis=axis, R=R, lobes=lobes):
            rel = math.atan2(math.sin(th - axis), math.cos(th - axis))
            spread = 1.25 if lobes == 3 else 1.6
            # Lobes point within ±spread of the leaf's axis; a cordate notch at its stalk.
            phase = (rel + spread) / (2 * spread) * (lobes - 1)
            between = abs(phase - round(phase))
            r = 0.74 + 0.26 * (1 - (between * 2) ** 1.5) if abs(rel) <= spread + 0.2 else 0.7
            r *= 1 - 0.35 * max(0.0, math.cos(rel - math.pi)) ** 6
            return R * r
        s.fan(c, radius, mid, edge)
    # A flower at the tip: five broad yellow petals.
    s.flower(tip + Vector((0, 0.03)), 0.025, 5, linear((246, 208, 52)), linear((222, 168, 44)),
             turn=rng.uniform(0, 1))
    return s


def ilima_sprig(seed):
    s = Sprig(0.22, seed)
    rng = s.rng
    edge, mid = linear((98, 118, 72)), linear((150, 166, 118))
    twig, twig_dark = linear((120, 118, 90)), linear((80, 76, 56))
    y0 = -0.11
    tip = Vector((rng.uniform(-0.01, 0.01), 0.08))
    s.stalk((0, y0), tip, 0.004, 0.0025, twig, twig_dark)
    s.stalk((0, -0.04), (0.06, 0.04), 0.003, 0.002, twig, twig_dark)
    for a, b, count in [(Vector((0, y0)), tip, 12), (Vector((0, -0.04)), Vector((0.06, 0.04)), 5)]:
        axis = math.atan2(b.y - a.y, b.x - a.x)
        for k in range(count):
            t = 0.2 + 0.8 * k / count
            p = a.lerp(b, t)
            sign = 1 if k % 2 else -1
            angle = axis + sign * rng.uniform(0.6, 1.1)
            s.blade(p, angle, rng.uniform(0.03, 0.045), rng.uniform(0.009, 0.012), ovate, edge, mid, serrate=0.12)
    for p in (tip + Vector((0, 0.012)), Vector((0.06, 0.05)), Vector((-0.03, 0.03))):
        s.flower(p, 0.013, 5, linear((246, 176, 36)), linear((226, 120, 22)), turn=rng.uniform(0, 1))
    return s


def pohuehue_sprig(seed):
    s = Sprig(0.26, seed)
    rng = s.rng
    edge, mid = linear((52, 104, 36)), linear((112, 158, 74))
    stalk, stalk_dark = linear((104, 128, 62)), linear((96, 64, 52))
    y0 = -0.13
    for k, (dx, top) in enumerate(((-0.04, 0.02), (0.045, -0.01))):
        base = Vector((dx * 0.3, y0))
        end = Vector((dx, top))
        s.stalk(base, end, 0.005, 0.004, stalk, stalk_dark)
        axis = math.atan2(end.y - base.y, end.x - base.x) + rng.uniform(-0.25, 0.25)
        R = rng.uniform(0.05, 0.06)
        c = end + Vector((math.cos(axis), math.sin(axis))) * R * 0.8

        def radius(th, axis=axis, R=R):
            rel = math.atan2(math.sin(th - axis), math.cos(th - axis))
            r = 0.9 + 0.1 * math.cos(rel)
            r *= 1 - 0.5 * math.exp(-(rel / 0.22) ** 2)            # the notch at its tip
            r *= 1 - 0.25 * math.exp(-((abs(rel) - math.pi) / 0.3) ** 2)   # and at its stalk
            return R * r
        s.fan(c, radius, mid, edge, steps=64)
    # A funnel flower over them: five shallow lobes, a darker throat.
    s.flower(Vector((rng.uniform(-0.02, 0.02), 0.09)), 0.024, 5, linear((214, 92, 172)), linear((120, 34, 96)),
             turn=rng.uniform(0, 1))
    return s


def akulikuli_sprig(seed):
    s = Sprig(0.14, seed)
    rng = s.rng
    green, base_red, mid = linear((84, 138, 52)), linear((150, 72, 58)), linear((124, 170, 84))
    stem, stem_dark = linear((168, 64, 52)), linear((110, 40, 36))
    y0 = -0.07
    tip = Vector((rng.uniform(-0.01, 0.01), 0.05))
    s.stalk((0, y0), tip, 0.004, 0.003, stem, stem_dark)
    s.stalk((0, -0.02), (-0.045, 0.035), 0.003, 0.0025, stem, stem_dark)
    for a, b, pairs in [(Vector((0, y0)), tip, 5), (Vector((0, -0.02)), Vector((-0.045, 0.035)), 3)]:
        axis = math.atan2(b.y - a.y, b.x - a.x)
        for k in range(pairs):
            t = 0.15 + 0.85 * k / pairs
            p = a.lerp(b, t)
            for sign in (-1, 1):
                angle = axis + sign * rng.uniform(0.35, 0.8)
                reddish = rng.random() < 0.3
                s.blade(p, angle, rng.uniform(0.022, 0.034), rng.uniform(0.0045, 0.006), oblong,
                        mix(green, base_red, 0.5) if reddish else green, mid,
                        tip=base_red if reddish else None, rows=6)
    for p in (tip + Vector((0, 0.006)), Vector((-0.045, 0.04))):
        s.flower(p, 0.008, 5, linear((236, 140, 190)), linear((250, 220, 236)), pointed=True, turn=rng.uniform(0, 1))
    return s


# id: (sprig builder, card size m)
SPRIGS = {
    "naio": naio_sprig,
    "mao": mao_sprig,
    "ilima": ilima_sprig,
    "pohuehue": pohuehue_sprig,
    "akulikuli": akulikuli_sprig,
}


def sprig_material():
    mat = bpy.data.materials.get("sprig_colour") or bpy.data.materials.new("sprig_colour")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "col"
    attr.attribute_type = "GEOMETRY"
    emit = nodes.new("ShaderNodeEmission")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(attr.outputs["Color"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def scene_named(name):
    scene = bpy.data.scenes.get(name)
    if scene is None:
        scene = bpy.data.scenes.new(name)
    for obj in list(scene.collection.all_objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
    for child in list(scene.collection.children):
        bpy.data.collections.remove(child)
    return scene


def render_cards(out_dir=ASSETS, only=None):
    """Models each plant's sprig in the `strand-cards` scene and renders it from above to
    OUT/ID-leaves.png: RGBA, 512², straight alpha."""
    scene = scene_named("strand-cards")
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = CARD_PIXELS
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    mat = sprig_material()
    cam_data = bpy.data.cameras.new("sprig_camera")
    cam_data.type = "ORTHO"
    camera = bpy.data.objects.new("sprig_camera", cam_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    written = []
    for k, (pid, build) in enumerate(SPRIGS.items()):
        if only and pid not in only:
            continue
        sprig = build(7000 + k)
        coll = bpy.data.collections.new(f"sprig_{pid}")
        scene.collection.children.link(coll)
        obj = sprig.object(f"sprig_{pid}", coll)
        obj.data.materials.append(mat)
        # Laid out side by side to look at; the camera visits each in turn.
        obj.location.x = 0.5 * k
        cam_data.ortho_scale = sprig.size
        camera.location = (0.5 * k, 0, 1)
        camera.rotation_euler = (0, 0, 0)
        for other in scene.collection.children:
            other.hide_render = other is not coll
        path = os.path.join(out_dir, f"{pid}-leaves.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=scene.name)
        written.append(path)
    for other in scene.collection.children:
        other.hide_render = False
    return written


# ---------------------------------------------------------------------------------------
# Plants
# ---------------------------------------------------------------------------------------

def unit(v):
    return v.normalized() if v.length > 1e-9 else Vector((0, 0, 1))


def perpendicular(d):
    a = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
    return d.cross(a).normalized()


class Builder:
    """Tubes and cards into one bmesh, with UVs; material 0 the stems, 1 the leaves."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")

    def tube(self, points, radii, sides, repeat=0.6):
        if len(points) < 2:
            return
        rings = []
        along = 0.0
        side = perpendicular(unit(points[1] - points[0]))
        for k, p in enumerate(points):
            if k > 0:
                along += (p - points[k - 1]).length
            d = unit(points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)])
            side = unit(side - d * side.dot(d))
            other = d.cross(side)
            ring = []
            for s in range(sides + 1):
                a = 2 * math.pi * s / sides
                n = side * math.cos(a) + other * math.sin(a)
                ring.append((self.bm.verts.new(p + n * radii[k]), (s / sides, along / repeat)))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for s in range(sides):
                quad = [rings[k][s], rings[k][s + 1], rings[k + 1][s + 1], rings[k + 1][s]]
                face = self.bm.faces.new([q[0] for q in quad])
                face.material_index = 0
                face.smooth = True
                for loop, q in zip(face.loops, quad):
                    loop[self.uv].uv = q[1]

    def card(self, base, up, right, size):
        """A sprig card standing on `base`, reaching `size` along `up`, ±size/2 along `right`."""
        up, right = unit(up), unit(right - unit(up) * right.dot(unit(up)))
        h = right * (size / 2)
        corners = [(base - h, (0, 0)), (base + h, (1, 0)), (base + h + up * size, (1, 1)), (base - h + up * size, (0, 1))]
        face = self.bm.faces.new([self.bm.verts.new(p) for p, _ in corners])
        face.material_index = 1
        for loop, (_, uv) in zip(face.loops, corners):
            loop[self.uv].uv = uv

    def object(self, name, collection, materials):
        mesh = bpy.data.meshes.new(name)
        bmesh.ops.triangulate(self.bm, faces=self.bm.faces[:])
        self.bm.to_mesh(mesh)
        self.bm.free()
        for m in materials:
            mesh.materials.append(m)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        return obj


def random_dir(rng):
    z = rng.uniform(-1, 1)
    a = rng.uniform(0, 2 * math.pi)
    r = math.sqrt(1 - z * z)
    return Vector((r * math.cos(a), r * math.sin(a), z))


def shrub(rng, lod, height, width, stems, tips, cards_per_tip, card, inner, stem_radius, twig_radius,
          flat=1.0, sides=5):
    """A woody shrub: main stems from the base, twigs out to tips on a dome (an upper
    half-ellipsoid `width` across and `height` tall, less a card), sprig cards at the tips
    and a few inside so the dome isn't hollow. LOD1: no wood, a fifth of the cards, bigger."""
    b = Builder()
    rx, ry = width / 2 * rng.uniform(0.85, 1.1), width / 2 * rng.uniform(0.85, 1.1)
    scale = 1.0 if lod == 0 else 2.2
    rz = height - card * (0.75 if lod == 0 else scale * 0.95)
    mains = []
    for k in range(stems):
        az = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / stems
        tilt = rng.uniform(0.45, 1.05) * flat + (1 - flat) * 1.25
        d = Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)))
        reach = rng.uniform(0.45, 0.6) * (Vector((rx * d.x, ry * d.y, rz * d.z))).length
        end = d * reach
        mid = end * 0.5 + Vector((0, 0, reach * 0.08)) + random_dir(rng) * reach * 0.08
        mains.append((Vector((0, 0, -0.05)), mid, end))
        if lod == 0:
            pts = [Vector((0, 0, -0.05)), mid, end]
            b.tube(pts, [stem_radius, stem_radius * 0.8, stem_radius * 0.55], sides)
    n_tips = tips if lod == 0 else max(4, tips // 5)
    golden = 2.39996
    for k in range(n_tips):
        z = 1 - (k + 0.5) / n_tips * 0.92
        r = math.sqrt(max(0.0, 1 - z * z))
        a = k * golden + rng.uniform(-0.25, 0.25)
        u = Vector((r * math.cos(a), r * math.sin(a), z))
        tip = Vector((u.x * rx, u.y * ry, u.z * rz)) * rng.uniform(0.82, 0.98)
        tip.z = max(tip.z, 0.04 * height)
        # The main stem nearest the tip carries it.
        start = min(mains, key=lambda m: (m[2] - tip).length)[2]
        if lod == 0:
            b.tube([start, tip], [twig_radius, twig_radius * 0.5], 3)
        normal = unit(Vector((tip.x / (rx * rx), tip.y / (ry * ry), tip.z / (rz * rz))))
        for c in range(cards_per_tip if lod == 0 else 2):
            up = unit(normal * 0.6 + unit(tip - start) * 0.4 + Vector((0, 0, 0.35)) + random_dir(rng) * 0.45)
            right = perpendicular(up)
            right = Matrix.Rotation(rng.uniform(0, 2 * math.pi), 3, up) @ right
            size = card * scale * rng.uniform(0.85, 1.15)
            b.card(tip - up * size * 0.25, up, right, size)
    for _ in range(inner if lod == 0 else inner // 6):
        d = random_dir(rng)
        d.z = abs(d.z) * 0.8 + 0.1
        p = Vector((d.x * rx, d.y * ry, d.z * rz)) * rng.uniform(0.35, 0.7)
        up = unit(random_dir(rng) + Vector((0, 0, 1.2)))
        size = card * scale * rng.uniform(0.9, 1.2)
        b.card(p - up * size * 0.3, up, perpendicular(up), size)
    return b


def mat(rng, lod, height, runners, length, step, card, tilt, petiole, runner_radius, mound=0, branch=0.25, per_node=2, coarse_step=2):
    """A creeping mat: runners out across the ground from the centre, wandering and now and
    then branching, with sprig cards along them tilted up off the ground (leaves held up on
    their stalks). `mound` cards stand in a low heap at the centre. LOD1: no runners, a
    fifth of the cards, bigger and lower."""
    b = Builder()
    paths = []
    queue = []
    for k in range(runners):
        az = 2 * math.pi * (k + rng.uniform(-0.35, 0.35)) / runners
        queue.append((Vector((math.cos(az), math.sin(az), 0)) * rng.uniform(0.0, 0.08), az,
                      length * rng.uniform(0.7, 1.15)))
    while queue:
        start, az, reach = queue.pop()
        pts = [start + Vector((0, 0, runner_radius))]
        travelled = 0.0
        while travelled < reach:
            az += rng.uniform(-0.3, 0.3)
            p = pts[-1] + Vector((math.cos(az), math.sin(az), 0)) * step
            p.z = runner_radius + 0.01 * rng.random()
            pts.append(p)
            travelled += step
            if rng.random() < branch * step and reach - travelled > 3 * step and len(paths) < runners * 3:
                queue.append((p.copy(), az + rng.choice((-1, 1)) * rng.uniform(0.5, 1.0), (reach - travelled) * 0.6))
        paths.append(pts)
    scale = 1.0 if lod == 0 else 2.0
    every = 1 if lod == 0 else 5
    n = 0
    for pts in paths:
        if lod == 0:
            # The runner under its leaves, coarser than the steps the leaves stand on.
            coarse = pts[::coarse_step] + ([pts[-1]] if (len(pts) - 1) % coarse_step else [])
            b.tube(coarse, [runner_radius] * len(coarse), 3, repeat=0.3)
        for k, c in ((k, c) for k in range(1, len(pts)) for c in range(per_node)):
            n += 1
            if n % every:
                continue
            p, prev = pts[k], pts[k - 1]
            p = prev.lerp(p, (c + rng.uniform(0.2, 0.8)) / per_node)
            along = unit(pts[k] - prev)
            side = Vector((-along.y, along.x, 0)) * (1 if (k + c) % 2 else -1)
            out = unit(side * 0.6 + along * 0.4 + random_dir(rng) * 0.3 * Vector((1, 1, 0)))
            t = rng.uniform(*tilt) * (1 if lod == 0 else 0.3)
            up = unit(Vector((out.x * math.cos(t), out.y * math.cos(t), math.sin(t))))
            size = card * scale * rng.uniform(0.85, 1.15)
            lift = rng.uniform(*petiole) * (1 if lod == 0 else 0.3)
            right = Matrix.Rotation(rng.uniform(-0.4, 0.4), 3, up) @ perpendicular(up)
            b.card(p + side * 0.02 + Vector((0, 0, lift)), up, right, size)
    for _ in range(mound if lod == 0 else mound // 5):
        r = rng.uniform(0, 0.25) * length
        a = rng.uniform(0, 2 * math.pi)
        p = Vector((r * math.cos(a), r * math.sin(a), rng.uniform(0, height * (0.35 if lod == 0 else 0.1))))
        if lod == 0:
            up = unit(random_dir(rng) * 0.6 + Vector((0, 0, 1)))
        else:
            a2 = rng.uniform(0, 2 * math.pi)
            up = unit(Vector((math.cos(a2), math.sin(a2), 0.35)))
        size = card * scale * rng.uniform(0.9, 1.1)
        b.card(p, up, perpendicular(up), size)
    return b


# id: reference height (m) and builder(rng, lod). The Swift side's Plant.referenceHeight must
# match (FloraTests checks the meshes' heights).
PLANTS = {
    "naio": (1.4, lambda rng, lod: shrub(rng, lod, 1.4, 2.3, stems=rng.randint(4, 6), tips=80, cards_per_tip=4,
                                          card=0.36, inner=70, stem_radius=0.035, twig_radius=0.012)),
    "mao": (1.0, lambda rng, lod: shrub(rng, lod, 1.0, 1.5, stems=rng.randint(3, 5), tips=40, cards_per_tip=3,
                                         card=0.32, inner=18, stem_radius=0.022, twig_radius=0.008)),
    "ilima": (0.55, lambda rng, lod: shrub(rng, lod, 0.55, 1.3, stems=rng.randint(6, 9), tips=48, cards_per_tip=3,
                                            card=0.2, inner=24, stem_radius=0.01, twig_radius=0.005, flat=0.5,
                                            sides=4)),
    "pohuehue": (0.3, lambda rng, lod: mat(rng, lod, 0.3, runners=rng.randint(9, 12), length=1.6, step=0.11,
                                            card=0.24, branch=0.5, tilt=(0.5, 1.0), petiole=(0.02, 0.09), runner_radius=0.008)),
    "akulikuli": (0.18, lambda rng, lod: mat(rng, lod, 0.18, runners=rng.randint(12, 16), length=0.75, step=0.05, per_node=2,
                                              card=0.13, tilt=(0.5, 1.1), petiole=(0.0, 0.02), runner_radius=0.005,
                                              mound=70, branch=0.8, coarse_step=3)),
}

# FloraMaterial.ID names: (stem, leaves).
MATERIALS = {
    "naio": ("naioBark", "naioLeaves"),
    "mao": ("maoStem", "maoLeaves"),
    "ilima": ("ilimaStem", "ilimaLeaves"),
    "pohuehue": ("pohuehueStem", "pohuehueLeaves"),
    "akulikuli": ("akulikuliStem", "akulikuliLeaves"),
}


def preview_material(name, colour, image=None):
    """A material the engine reads only by name; in Blender it previews the plant (leaf
    cards cut out by their texture's alpha)."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = colour
    bsdf.inputs["Roughness"].default_value = 0.7
    if image and os.path.exists(image):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(image, check_existing=True)
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return m


def build_plants(only=None, export=True, spacing=4.5):
    """Builds every plant's variants and LODs into the `strand-plants` scene, laid out in
    rows to look at (plant by row, variant by column, LOD1 behind), and exports each plant's
    .glb with its objects at the origin."""
    scene = scene_named("strand-plants")
    out_dir = os.path.join(ASSETS, "plants")
    os.makedirs(out_dir, exist_ok=True)
    stem_colours = {"naio": (0.25, 0.2, 0.15, 1), "mao": (0.3, 0.3, 0.22, 1), "ilima": (0.28, 0.27, 0.2, 1),
                    "pohuehue": (0.25, 0.3, 0.12, 1), "akulikuli": (0.45, 0.12, 0.1, 1)}
    built = {}
    for row, (pid, (height, make)) in enumerate(PLANTS.items()):
        if only and pid not in only:
            continue
        coll = bpy.data.collections.new(f"plant_{pid}")
        scene.collection.children.link(coll)
        stem_name, leaf_name = MATERIALS[pid]
        mats = [preview_material(f"pbr_flora_{stem_name}", stem_colours[pid]),
                preview_material(f"pbr_flora_{leaf_name}", (0.2, 0.35, 0.1, 1),
                                 os.path.join(ASSETS, f"{pid}-leaves.png"))]
        objs = []
        for v in range(VARIANTS):
            for lod in range(2):
                rng = random.Random(1000 * (row + 1) + v)
                obj = make(rng, lod).object(f"{pid}_v{v}_lod{lod}", coll, mats)
                obj.location = (v * spacing, -row * spacing * 1.3 + lod * spacing * 0.55, 0)
                objs.append(obj)
        built[pid] = objs
        if export:
            export_plant(pid, objs, os.path.join(out_dir, f"{pid}.glb"), scene)
    return built


def export_plant(pid, objs, path, scene):
    """Exports one plant's objects, each at the origin, named v<variant>_lod<lod>."""
    saved = [(o, o.location.copy(), o.name) for o in objs]
    window_scene = bpy.context.window.scene if bpy.context.window else None
    try:
        if bpy.context.window:
            bpy.context.window.scene = scene
        for o in objs:
            o.location = (0, 0, 0)
            o.name = o.name.split("_", 1)[1]     # naio_v0_lod0 → v0_lod0
        for o in scene.objects:
            o.select_set(o in objs)
        bpy.ops.export_scene.gltf(
            filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
            export_texcoords=True, export_normals=True, export_materials="EXPORT", export_image_format="NONE",
            export_cameras=False, export_lights=False, export_animations=False)
    finally:
        for o, loc, name in saved:
            o.location = loc
            o.name = name
        if window_scene is not None:
            bpy.context.window.scene = window_scene
    print(f"exported {path}")


def save_blend(path=os.path.join(REPO, "models", "strand-plants.blend")):
    """Writes the two scenes (and what they use) to their own .blend, without saving the
    open file."""
    scenes = {s for s in (bpy.data.scenes.get("strand-plants"), bpy.data.scenes.get("strand-cards")) if s}
    bpy.data.libraries.write(path, scenes, path_remap="RELATIVE_ALL", compress=True)
    return path


def main(only=None):
    render_cards(only=only)
    build_plants(only=only)
    return save_blend()


if __name__ == "__main__" and bpy.app.background:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    print(main(only=set(argv) or None))


def render_preview(path, location, target, size=(1280, 720)):
    """Renders the `strand-plants` rows from `location` looking at `target` on a sand-coloured
    ground under a sun (a look at the plants, not used by the engine)."""
    sc = bpy.data.scenes["strand-plants"]

    def get(name, make):
        o = bpy.data.objects.get(name)
        if o is None:
            o = bpy.data.objects.new(name, make())
        if o.name not in sc.collection.objects:
            sc.collection.objects.link(o)
        return o

    cam = get("preview_camera", lambda: bpy.data.cameras.new("preview_camera"))
    sun = get("preview_sun", lambda: bpy.data.lights.new("preview_sun", "SUN"))
    sun.data.energy = 4
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))

    def sand():
        me = bpy.data.meshes.new("preview_sand")
        me.from_pydata([(-5, -30, 0), (25, -30, 0), (25, 8, 0), (-5, 8, 0)], [], [(0, 1, 2, 3)])
        m = bpy.data.materials.new("preview_sand")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.47, 0.33, 1)
        me.materials.append(m)
        return me
    get("preview_sand", sand)
    sc.world = sc.world or bpy.data.worlds.new("preview_world")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.45, 0.6, 0.85, 1)
    bg.inputs["Strength"].default_value = 0.8
    sc.camera = cam
    cam.data.lens = 35
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "JPEG"
    sc.view_settings.view_transform = "AgX"
    cam.location = location
    cam.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc.name)
    return path
