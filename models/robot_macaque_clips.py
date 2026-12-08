"""The robot macaque's standing clips, keyframed on models/robot-macaque.blend's parts.

    blender -b models/robot-macaque.blend --python models/robot_macaque_clips.py -- export OUT.json

Or, in an open Blender (through the MCP server), run this file and call `build()`. It keys the
four clips one after another on the timeline, at 30 frames a second, marked by name:

  * `rise` (0.8 s): from all fours to standing on the hind legs. The trunk pitches up 62°,
    the hips moving back over the feet, which stay where they stood and flatten heel-down.
    The hands push off and come in to hang at the sides.
  * `stand` (4 s, a loop): standing. The weight shifts from foot to foot, the chest
    breathes, the head looks left, then right, and the arms sway a little.
  * `shuffle` (1.3 s, a loop): the slow bipedal walk, in place at 0.5 m/s, the feet sweeping
    back under the body. Japanese macaques walk bipedally with hips and knees bent and the
    trunk leaning forward; their cycles are 0.85, 0.75 and 0.62 s at Froude numbers 0.2, 0.4
    and 0.6 (Ogihara et al. 2012). This is slower, Fr 0.03, so its cycle is longer than
    those scaled up (1.6 s) and its duty factor high (0.65). The pelvis rolls and turns with
    the steps and the arms swing against the legs.
  * `lower` (0.6 s): back down to all fours, the hands reaching forward to the ground.

Each part keeps its rest frame (the walking stance) and is keyed by its rotation (a
quaternion) relative to its parent, the pelvis also by where its joint goes. `export(path)`
writes, for every frame of every clip, each part's rigid transform in the body frame (the
model's: x right, y forward, z up; maps the modelled stance to the posed one), which is what
the engine's gait poses are (Walker/Clips.swift reads it).
"""

import json
import math
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

FPS = 30
PARTS = ["pelvis", "abdomen", "chest", "neck", "head", "battery",
         "l_thigh", "l_shank", "l_foot", "l_toes", "r_thigh", "r_shank", "r_foot", "r_toes",
         "l_upper_arm", "l_forearm", "l_hand", "l_fingers", "r_upper_arm", "r_forearm", "r_hand", "r_fingers"]
CLIPS = [("rise", 0.8), ("stand", 4.0), ("shuffle", 1.3), ("lower", 0.6)]

# The upright stance (absolute pitch of each part from its rest, degrees, nose up positive).
TRUNK = (62.0, 64.0, 66.0)          # pelvis, abdomen, chest
NECK, HEAD = 30.0, 0.0              # the head carried level
FLAT = 25.0                         # the foot turned heel-down, flat on the ground
HIP_UPRIGHT = Vector((-0.30, 0.75))  # the hip joint (y, z) standing
# Arms hanging: each segment's pitch from rest (the arms stand vertical at rest; the hands,
# flat on the ground at rest, hang down).
HANG = (("upper_arm", 0.0), ("forearm", 12.0), ("hand", -62.0), ("fingers", -48.0))
SHUFFLE = dict(speed=0.5, cycle=1.3, duty=0.65, clearance=0.06)


def ob(name):
    return bpy.data.objects[name]


# The pelvis's joint at rest (its location is keyed; every other part's is its joint's).
PELVIS = Vector((0.0, -0.27, 0.82))


def rest_pivot(name):
    return PELVIS.copy() if name == "pelvis" else ob(name).location.copy()


def rot(axis, degrees):
    return Matrix.Rotation(math.radians(degrees), 4, axis)


def yz(v):
    return Vector((v.y, v.z))


def angle(v):
    return math.degrees(math.atan2(v.y, v.x))


class Pose:
    """Absolute rotations (4×4, about each part's joint, rest axes) and the pelvis's joint."""

    def __init__(self):
        self.abs = {n: Matrix.Identity(4) for n in PARTS}
        self.pelvis = rest_pivot("pelvis")

    def pitch(self, name, degrees, extra=None):
        self.abs[name] = rot("X", degrees) if extra is None else extra @ rot("X", degrees)

    def delta(self, name):
        """The part's rigid transform (world from rest world)."""
        o = ob(name)
        if o.parent is None:
            return Matrix.Translation(self.pelvis) @ self.abs[name] @ Matrix.Translation(-rest_pivot(name))
        p = rest_pivot(name)
        parent = self.delta(o.parent.name)
        local = self.abs[o.parent.name].inverted() @ self.abs[name]
        return parent @ Matrix.Translation(p) @ local @ Matrix.Translation(-p)

    def point(self, name, p):
        return self.delta(name) @ p

    def key(self, frame):
        for n in PARTS:
            o = ob(n)
            o.rotation_mode = "QUATERNION"
            local = self.abs[n] if o.parent is None else self.abs[o.parent.name].inverted() @ self.abs[n]
            o.rotation_quaternion = local.to_quaternion()
            o.keyframe_insert("rotation_quaternion", frame=frame)
        ob("pelvis").location = self.pelvis
        ob("pelvis").keyframe_insert("location", frame=frame)


def two_bone(hip, target, j0, j1, j2):
    """(y, z) sagittal IK: absolute pitches (degrees) of the upper and lower segment taking the
    joint at j2 to `target` from `hip`, bending the way the rest pose bends."""
    a, b = (j1 - j0).length, (j2 - j1).length
    d = target - hip
    dist = min(max(d.length, abs(a - b) + 1e-4), a + b - 1e-4)
    d = d.normalized() * dist
    cos_h = (a * a + dist * dist - b * b) / (2 * a * dist)
    h = math.degrees(math.acos(max(-1, min(1, cos_h))))
    rest_side = (j2 - j0).x * (j1 - j0).y - (j2 - j0).y * (j1 - j0).x
    side = 1 if rest_side > 0 else -1
    upper = angle(d) + side * h
    knee = hip + Vector((math.cos(math.radians(upper)), math.sin(math.radians(upper)))) * a
    return upper - angle(j1 - j0), angle(target - knee) - angle(j2 - j1)


def leg(pose, side, ball, foot_pitch, toes_pitch=0.0):
    """Puts a hind foot's ball joint at `ball` (y, z), the foot pitched `foot_pitch`."""
    thigh, shank, foot, toes = (side + n for n in ("thigh", "shank", "foot", "toes"))
    j0, j1, j2, j3 = (yz(rest_pivot(n)) for n in (thigh, shank, foot, toes))
    f = j3 - j2
    c, s = math.cos(math.radians(foot_pitch)), math.sin(math.radians(foot_pitch))
    ankle = ball - Vector((f.x * c - f.y * s, f.x * s + f.y * c))
    hip = yz(pose.point("pelvis", rest_pivot(thigh)))
    upper, lower = two_bone(hip, ankle, j0, j1, j2)
    pose.pitch(thigh, upper)
    pose.pitch(shank, lower)
    pose.pitch(foot, foot_pitch)
    pose.pitch(toes, toes_pitch)


def arm(pose, side, wrist, hand_pitch):
    upper_arm, forearm, hand, fingers = (side + n for n in ("upper_arm", "forearm", "hand", "fingers"))
    j0, j1, j2 = (yz(rest_pivot(n)) for n in (upper_arm, forearm, hand))
    shoulder = yz(pose.point("chest", rest_pivot(upper_arm)))
    upper, lower = two_bone(shoulder, wrist, j0, j1, j2)
    pose.pitch(upper_arm, upper)
    pose.pitch(forearm, lower)
    pose.pitch(hand, hand_pitch)
    pose.pitch(fingers, hand_pitch)


def hang(pose, side, swing=0.0, sway=0.0):
    """Arms hanging at the sides (from the vertical, as they are at rest), swinging `swing`°."""
    for part, pitch in HANG:
        pose.pitch(side + part, swing + pitch, rot("Y", sway))


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def trunk(pose, k, breathe=0.0, roll=0.0, yaw=0.0, look=0.0):
    """The trunk `k` of the way up (0 on all fours, 1 standing)."""
    turn = rot("Z", yaw) @ rot("Y", roll)
    pose.pitch("pelvis", TRUNK[0] * k, turn)
    pose.pitch("abdomen", TRUNK[1] * k + 0.5 * breathe, turn)
    pose.pitch("chest", TRUNK[2] * k + breathe, turn)
    pose.abs["battery"] = pose.abs["chest"]
    pose.pitch("neck", NECK * k, rot("Z", yaw + 0.5 * look) @ rot("Y", roll))
    pose.pitch("head", HEAD * k, rot("Z", yaw + look))


def place_hips(pose, hip):
    """Moves the pelvis so the left hip joint is at `hip` (y, z)."""
    now = yz(pose.point("pelvis", rest_pivot("l_thigh")))
    shift = hip - now
    pose.pelvis = pose.pelvis + Vector((0, shift.x, shift.y))


def upright(pose, breathe=0.0, roll=0.0, yaw=0.0, look=0.0, shift=0.0, bob=0.0):
    trunk(pose, 1, breathe, roll, yaw, look)
    place_hips(pose, HIP_UPRIGHT + Vector((0, bob)))
    pose.pelvis.x += shift


def rest_ball(side):
    return yz(rest_pivot(side + "toes"))


def clear():
    for n in PARTS:
        o = ob(n)
        o.animation_data_clear()
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = (1, 0, 0, 0)
    ob("pelvis").location = rest_pivot("pelvis")
    bpy.context.scene.timeline_markers.clear()


def rise(start):
    """Frames start…start+24: up from all fours."""
    n = round(CLIPS[0][1] * FPS)
    for i in range(0, n + 1, 2):
        t = i / n
        k = ease(t / 0.95)
        pose = Pose()
        trunk(pose, k)
        hip = yz(rest_pivot("l_thigh")).lerp(HIP_UPRIGHT, ease(t))
        place_hips(pose, hip)
        for side in ("l_", "r_"):
            leg(pose, side, rest_ball(side), FLAT * ease((t - 0.2) / 0.8), -FLAT * ease((t - 0.2) / 0.8))
            # The hands push off the ground for the first fifth, then come in to hang.
            wrist = yz(rest_pivot(side + "hand"))
            if t <= 0.2:
                arm(pose, side, wrist, 0)
            else:
                planted = Pose()
                planted.abs = dict(pose.abs)
                planted.pelvis = pose.pelvis
                arm(planted, side, wrist, 0)
                u = ease((t - 0.2) / 0.6)
                for part, extra in HANG:
                    a = planted.abs[side + part].to_quaternion().slerp(rot("X", extra).to_quaternion(), u)
                    pose.abs[side + part] = a.to_matrix().to_4x4()
        pose.key(start + i)
    return start + n


def stand(start):
    n = round(CLIPS[1][1] * FPS)
    for i in range(0, n + 1, 3):
        t = i / n
        w = 2 * math.pi * t
        # The head looks left (at a quarter), back, right (three quarters), back.
        look = 28 * math.sin(w) * ease(abs(math.sin(w)) * 1.6)
        pose = Pose()
        upright(pose, breathe=1.6 * math.sin(2 * w), roll=2.0 * math.sin(w), shift=0.025 * math.sin(w),
                look=look, bob=0.006 * math.sin(2 * w))
        for side, s in (("l_", 1), ("r_", -1)):
            leg(pose, side, rest_ball(side), FLAT, -FLAT)
            hang(pose, side, swing=2.5 * math.sin(w + s), sway=s * 2 * math.sin(w))
        pose.key(start + i)
    return start + n


def shuffle(start):
    c = SHUFFLE
    n = round(c["cycle"] * FPS)
    sweep = c["speed"] * c["duty"] * c["cycle"]
    for i in range(0, n + 1):
        t = i / n
        pose = Pose()
        w = 2 * math.pi * t
        upright(pose, roll=3.0 * math.sin(w), yaw=4.0 * math.sin(w), shift=0.03 * math.sin(w),
                bob=0.012 * math.cos(2 * w))
        for side, offset, s in (("l_", 0.0, 1), ("r_", 0.5, -1)):
            p = (t + offset) % 1
            ball = rest_ball(side)
            if p < c["duty"]:
                # Stance: the foot flat, sweeping back under the body.
                along = sweep * (0.5 - p / c["duty"])
                leg(pose, side, ball + Vector((along, 0)), FLAT, -FLAT)
            else:
                # Swing: lifted heel first and carried forward over an arc, coming down flat.
                q = (p - c["duty"]) / (1 - c["duty"])
                along = sweep * (-0.5 + ease(q))
                lift = c["clearance"] * math.sin(math.pi * q)
                heel = FLAT - 20 * math.sin(math.pi * min(q * 1.4, 1))
                leg(pose, side, ball + Vector((along, lift)), heel, -FLAT)
            # The arm swings against its leg.
            hang(pose, side, swing=-10 * s * math.sin(w), sway=0)
        pose.key(start + i)
    return start + n


def lower(start):
    n = round(CLIPS[3][1] * FPS)
    for i in range(0, n + 1, 2):
        t = i / n
        k = 1 - ease(t / 0.85)
        pose = Pose()
        trunk(pose, k)
        hip = HIP_UPRIGHT.lerp(yz(rest_pivot("l_thigh")), ease(t))
        place_hips(pose, hip)
        for side in ("l_", "r_"):
            f = FLAT * (1 - ease(t / 0.8))
            leg(pose, side, rest_ball(side), f, -f)
            # The hands reach forward and down for the ground, landing at the end.
            reach = Pose()
            reach.abs = dict(pose.abs)
            reach.pelvis = pose.pelvis
            arm(reach, side, yz(rest_pivot(side + "hand")), 0)
            u = ease((t - 0.25) / 0.75)
            for part, extra in HANG:
                a = rot("X", extra).to_quaternion().slerp(reach.abs[side + part].to_quaternion(), u)
                pose.abs[side + part] = a.to_matrix().to_4x4()
        pose.key(start + i)
    return start + n


def build():
    """Keys all four clips, a few frames apart, marked on the timeline."""
    scene = bpy.context.scene
    scene.render.fps = FPS
    edit = bpy.context.preferences.edit
    before = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    clear()
    frame = 1
    for name, make in (("rise", rise), ("stand", stand), ("shuffle", shuffle), ("lower", lower)):
        scene.timeline_markers.new(name, frame=frame)
        end = make(frame)
        scene.timeline_markers.new(name + "_end", frame=end)
        frame = end + 10
    edit.keyframe_new_interpolation_type = before
    scene.frame_start, scene.frame_end = 1, frame
    scene.frame_set(1)
    return frame


def sample():
    """Each clip's frames: per part the body-frame transform (3×4, row-major) from rest."""
    scene = bpy.context.scene
    marks = {m.name: m.frame for m in scene.timeline_markers}
    out = {"fps": FPS, "parts": PARTS, "clips": {}}
    for name, _ in CLIPS:
        frames = []
        for f in range(marks[name], marks[name + "_end"] + 1):
            scene.frame_set(f)
            row = []
            for n in PARTS:
                m = ob(n).matrix_world @ REST[n].inverted()
                row.append([round(m[r][c], 5) for r in range(3) for c in range(4)])
            frames.append(row)
        out["clips"][name] = frames
    return out


REST = {}


def remember_rest():
    """Each part's world matrix at rest (no keys applied)."""
    saved = {n: (ob(n).animation_data.action if ob(n).animation_data else None) for n in PARTS}
    for n in PARTS:
        if ob(n).animation_data:
            ob(n).animation_data.action = None
        ob(n).rotation_mode = "QUATERNION"
        ob(n).rotation_quaternion = (1, 0, 0, 0)
    ob("pelvis").location = rest_pivot("pelvis")
    bpy.context.view_layer.update()
    for n in PARTS:
        REST[n] = ob(n).matrix_world.copy()
    for n, a in saved.items():
        if a:
            ob(n).animation_data.action = a


def export(path):
    remember_rest()
    data = sample()
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"exported {path}: " + ", ".join(f"{k} {len(v)} frames" for k, v in data["clips"].items()))


if __name__ == "__main__" and bpy.app.background:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build()
    if argv[:1] == ["export"] and len(argv) == 2:
        export(argv[1])
