"""The things of the valley as small 3D models, seen by the isometric camera of the map. See build.sh.

Blender renders the light, material IDs, normals and cast shadow separately. pack.py turns them into pixel art.
Grid +x goes down-right on screen (Blender +X) and grid +y goes down-left (Blender -Y). A tile is 1 m and 32 pixels wide.
"""
import math
import os
import random
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector, noise

TILE = 32
# Keep model measurements, including the bearing and the tower pitch, in original units.
DENSITY = int(os.environ.get("VALLEY_DENSITY", 1))
DETAIL = DENSITY > 1
SCALE = 4  # rendered this many times larger, and then reduced by pack.py
ELEVATION = math.radians(30)
PX = TILE / math.sqrt(2)
PZ = PX * math.cos(ELEVATION)
MATERIALS = (
    "leaf pine trunk bramble berry thorn stone wall red straw wood window dark gold cloud rain storm flower white soil moss plum paint "
    "flame glow water meadow cliff linen iron ash ember"
).split()
OUT = Path(sys.argv[sys.argv.index("--") + 1])
KEY = Vector((0.35, 1.0, -1.35))
FLOOR = 16 / PZ


def mesh(name, material, build, smooth=False):
    build()
    thing = bpy.context.object
    thing.name = name
    thing["material"] = material
    if smooth:
        bpy.ops.object.shade_smooth()
    return thing


def box(material, x, y, z, w, d, h, turn=0.0):
    """A box that stands on z, with its middle at x, y."""
    thing = mesh("box", material, lambda: bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z + h / 2)))
    if DETAIL and min(w, d, h) >= 0.035:
        thing.data.transform(Matrix.Diagonal((w, d, h, 1)))
        bevel = thing.modifiers.new("Rim", "BEVEL")
        bevel.width = min(0.024, min(w, d, h) * 0.27)
        bevel.segments = 1
    else:
        thing.scale = (w, d, h)
    thing.rotation_euler.z = turn
    return thing


def ball(material, x, y, z, r, flat=1.0, rough=0.0, seed=0, detail=3):
    thing = mesh("ball", material, lambda: bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=detail, radius=r, location=(x, y, z)), True)
    thing.scale.z = flat
    if rough:
        for v in thing.data.vertices:
            v.co *= 1 + rough * noise.noise(v.co * (2.2 / r) + Vector((seed * 7.1, seed * 3.3, 1)))
    return thing


def cone(material, x, y, z, r, h, top=0.0, sides=12, turn=0.0):
    thing = mesh("cone", material, lambda: bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=r, radius2=top, depth=h, location=(x, y, z + h / 2)))
    thing.rotation_euler.z = turn
    return thing


def stick(material, a, b, r, end=None):
    a, b = Vector(a), Vector(b)
    line = b - a
    thing = mesh("stick", material, lambda: bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=r, radius2=r if end is None else end, depth=line.length, location=(a + b) / 2))
    thing.rotation_euler = line.to_track_quat("Z", "Y").to_euler()
    return thing


def solid(material, points, faces):
    data = bpy.data.meshes.new(material)
    data.from_pydata(points, [], faces)
    thing = bpy.data.objects.new(material, data)
    thing["material"] = material
    bpy.context.collection.objects.link(thing)
    return thing


def rings(material, rows, base=True):
    """Join horizontal rings, bottom to top, with a flat facet on each side."""
    n = len(rows[0])
    last = n * (len(rows) - 1)
    faces = [list(range(last, last + n))]
    if base:
        faces.insert(0, list(reversed(range(n))))
    for base in range(0, last, n):
        for i in range(n):
            a, b = base + i, base + (i + 1) % n
            faces.append((a, b, b + n, a + n))
    return solid(material, sum(rows, []), faces)


def at(across, near, z):
    """Horizontal offsets along the screen and towards the camera, in metres."""
    return Vector(((across + near) / math.sqrt(2), (across - near) / math.sqrt(2), z))


def resize(wide, high=None):
    """Make everything that stands in the scene wider and higher, from the point of the ground in the middle."""
    bpy.context.view_layer.update()
    scale = Matrix.Diagonal((wide, wide, high or wide, 1))
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            o.data.transform(scale @ o.matrix_world)
            o.matrix_world = Matrix.Identity(4)


def branch(material, points, radii):
    for a, b, r, end in zip(points, points[1:], radii, radii[1:]):
        stick(material, a, b, r, end)


def leaf(material, start, end, width):
    """Fold a pointed blade along its midrib."""
    a, b = Vector(start), Vector(end)
    side = (b - a).cross(Vector((0, 0, 1))).normalized() * width
    center = a.lerp(b, 0.52)
    ridge = center + Vector((0, 0, width * 0.85))
    solid(material, [a, center + side, b, center - side, ridge],
          [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (3, 2, 1, 0)])


def frond(material, base, tip, width):
    """A broad, drooping leaf with a raised spine and a curled lip."""
    side = (tip - base).cross(Vector((0, 0, 1))).normalized() * width
    rows = []
    for t, spread, arch in ((0, 0.1, 0), (0.49, 0.96, 0.35), (0.8, 0.86, 0.15), (1, 0.05, 0)):
        p = base.lerp(tip, t) + Vector((0, 0, width * arch))
        rows.append([p - side * spread, p + Vector((0, 0, width * spread * 0.48)), p + side * spread])
    solid(material, sum(rows, []), [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4, 6, 7)])


def tuft(x, y, z, size, material="moss"):
    for dx, dy, dz in ((-1, -0.4, 0.8), (0.2, 1, 1.1), (1, -0.15, 0.6)):
        leaf(material, (x, y, z), (x + dx * size, y + dy * size, z + dz * size), size * 0.46)


def pot(x, y, z, size):
    ball("leaf", x, y, z, size, 0.66, detail=2)
    for i, colour in enumerate(("flower", "gold", "flower")):
        center = Vector((x + (i - 1) * size * 0.65, y, z + size * (0.9 if i == 1 else 0.6)))
        if DETAIL and i != 1:
            blossom(center, colour, size * 0.48)
        else:
            ball(colour, *center, size * 0.4, detail=2)


def hip(material, z, radius, rise, top, stretch=0):
    def rim(r, height):
        return [(i * (r + stretch), j * r, height) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    if DETAIL and radius > 0.2 and material in ("straw", "paint", "plum", "red"):
        count = round((radius + stretch) * (21 if material == "straw" else 12))
        for i in range(1, count):
            u = i * 2 / count - 1
            stick(material, (u * (radius + stretch), -radius, z), (u * (top + stretch), -top, z + rise), 0.017, 0.009)
            stick(material, (radius + stretch, radius * u, z), (top + stretch, u * top, z + rise), 0.016, 0.008)
    return rings(material, [rim(radius - 0.025, z - 0.065), rim(radius, z), rim(top, z + rise)])


def crown(center, radius, seed, blossom=False):
    """A clump of foliage, broken into scallops along the sunlit edge."""
    colour = "flower" if blossom else "leaf"
    ball(colour, *center, radius, 0.82, 0.16, seed)
    for i in range(4):
        angle = seed + i * math.pi / 2
        offset = at(math.cos(angle) * 0.7, math.sin(angle) * 0.64, 0.25 if i % 2 else -0.12)
        ball("white" if blossom and i == 1 else colour, *(center + offset * radius), radius * 0.52, 0.89, 0.2, seed + i, 2)
    tuft(*(center + at(-0.16, 0.16, 0.65) * radius), radius * 0.56, "white" if blossom else "moss")
    if DETAIL:
        # Paired leaflets break the edge and catch the sun between neighbouring clumps.
        for i in range(7):
            angle = seed * 1.6 + i * math.tau / 7
            u, v = math.cos(angle), math.sin(angle)
            base = center + at(u * 0.61, v * 0.63, 0.58 if i % 2 else 0.48) * radius
            for side in (-1, 1):
                tip = base + at(0.58 * u + side * 0.3 * v, 0.58 * v - side * 0.3 * u, side * 0.13) * radius
                leaf(colour if side == 1 or i % 3 else ("white" if blossom else "moss"), base, tip, radius * 0.224)


def fruit(center, radius):
    ball("berry", *center, radius, 1.03, detail=2)
    if DETAIL:
        ball("white", *(center + at(-0.42, 0.53, 0.706) * radius), radius * 0.19, detail=2)
        stick("trunk", center + at(0, 0, radius * 0.84), center + at(-0.028, 0, radius * 1.42), 0.018)
    stem = center + at(0, 0, radius * 0.86)
    leaf("moss", stem, stem + at(radius * 1.3, 0, radius * 0.86), radius * 0.6)


def tree(seed, size=1.0, blossom=False):
    def point(u, v, h):
        return at(u, v, h) * size
    lean = -0.07 if seed % 2 else 0.055
    branch("trunk", [point(0, 0, 0), point(lean, 0, 0.33), point(-lean, 0, 0.85)],
           [0.116 * size, 0.082 * size, 0.05 * size])
    for side in (-1, 1):
        stick("trunk", point(lean, 0, 0.32), point(side * 0.31, 0, 0.73), size * 0.062, 0.03)
        stick("trunk", point(0, 0, 0.19), point(0.19 * side, 0.04, 0.02), 0.074 * size, 0.024)
        crown(point(side * 0.255, -0.025, 0.78 + side * lean), size * 0.247, seed + side, blossom)
    crown(point(-lean, -0.035, 1.055), size * 0.296, seed, blossom)
    crown(point(lean, 0.237, 0.777), size * 0.22, seed + 3, blossom)


def pine(seed):
    size = (1, 0.83, 1.16)[seed]
    cone("trunk", 0, 0, 0, 0.092, 0.67, 0.05, 8)
    for i in range(4):
        radius = (0.45 - i * 0.082) * size
        z = (0.37 + i * 0.27) * size
        def tier(r, h, drop=0):
            ring = []
            for j in range(14):
                angle = j * math.tau / 14 + i * 0.43 + seed
                d = radius * r * (0.78 if j % 2 else 1)
                ring.append((math.cos(angle) * d, math.sin(angle) * d, z + size * (h + (drop if j % 2 else 0))))
            return ring
        rings("pine", [tier(0.66, -0.06), tier(1, 0, 0.105), tier(0.56, 0.2, 0.03), tier(0.015, 0.52)])


def apple(size=1.0):
    """The great tree. A planted one is the same tree, smaller, with fruit that is not much smaller."""
    grown = size == 1
    branch("trunk", [at(0, 0, 0), at(0.06, 0, 0.63), at(-0.14, 0, 1.33), at(0, 0, 2)], [0.31, 0.2, 0.17, 0.09])
    for sign in (-1, 1):
        branch("trunk", [at(0, 0, 0.62), at(sign * 0.43, 0, 0.96), at(sign * 0.68, 0, 1.5)], [0.16, 0.116, 0.08])
        for i in range(2):
            stick("trunk", at(0, 0, 0.5), at(sign * (0.29 + i * 0.24), 0.35 - i * 0.34, 0.02), 0.157, 0.05)
        if grown:
            pot(*at(sign * 0.44, 0.19, 0.105), 0.145)
    if DETAIL:
        for side in (-1, 1):
            for i in range(3):
                branch("trunk", [at(side * (0.16 + 0.056 * i), 0.26, 0.16),
                                 at(side * 0.071 * i, 0.215, 0.59 + i * 0.02),
                                 at(side * (0.34 + 0.06 * i), 0.108, 0.98)], [0.025, 0.032, 0.008])
    for i, (u, v, z, r) in enumerate((
        (-0.69, -0.13, 1.45, 0.405), (0.67, -0.12, 1.38, 0.45), (-0.07, -0.5, 1.47, 0.57),
        (-0.45, -0.14, 1.91, 0.41), (0.39, 0, 1.88, 0.47), (0.01, -0.02, 2.19, 0.39),
        (-0.46, 0.36, 1.53, 0.375), (0.43, 0.44, 1.56, 0.34), (0.02, 0.57, 1.73, 0.36),
    )):
        crown(at(u, v, z), r, i)
    fruits = ((-0.91, 0.27, 1.49), (-0.58, 0.54, 1.96), (-0.46, 0.77, 1.43), (-0.09, 0.94, 1.7),
              (0.16, 0.49, 2.2), (0.46, 0.81, 1.51), (0.7, 0.42, 1.86), (0.89, 0.34, 1.22))
    for u, v, z in fruits if grown else fruits[::2] + fruits[5:6]:
        fruit(at(u, v, z), 0.117 if grown else 0.1 / size)
    if not grown:
        resize(size)


def bramble(seed):
    size = (1, 0.9, 0.8)[seed]
    lean = (-0.095, 0.105, 0)[seed]
    ball("bramble", 0, 0, 0.21 * size, 0.43 * size, 0.59, 0.12, seed)
    ball("bramble", *(at(lean, -0.04, 0.405) * size), 0.278 * size, 0.9, 0.13, seed)
    for side in (-1, 1):
        h = 0.32 - side * lean * 0.42
        ball("bramble", *(at(side * 0.245, 0.05, h) * size), 0.245 * size, 0.9, 0.14, seed + side)
        frond("bramble", at(lean, 0, 0.55) * size, at(side * 0.5, 0.16, h - 0.03) * size, 0.205 * size)
        frond("bramble", at(lean, 0, 0.59) * size, at(side * 0.21, 0.37, 0.23) * size, 0.18 * size)
        leaf("bramble", at(lean, 0, 0.48) * size, at(lean + side * 0.24, 0.03, 0.66 + lean * side) * size, 0.15 * size)
        leaf("leaf", at(0, 0.36, 0.04) * size, at(side * 0.4, 0.25, 0.14) * size, size * 0.16)
    berries = (
        ((-8, 5), (-4, 9), (-2, 4), (2, 6), (6, 3), (7, 8)),
        ((-7, 4), (-4, 7), (0, 3), (3, 9), (6, 5)),
        ((-5, 5), (-1, 8), (2, 3), (5, 6)),
    )
    # Align the small fruits to pixel corners, so they read as two by two.
    for u, h in berries[seed]:
        v = size * (0.52 - abs(u) * 0.017)
        ball("berry", *at(u / PX, v, (h + v * PX / 2) / PZ), 0.054, detail=2)
        if DETAIL:
            base = at(u / PX, v - 0.018, (h + v * PX / 2) / PZ + 0.038)
            leaf("bramble", base, base + at(0.1 if u > 0 else -0.1, 0.012, 0.09), 0.052)


def thorn(seed):
    size = (1, 0.81, 1.14)[seed]
    def point(u, h):
        return at(-u if seed == 1 else u, 0, h * size)
    branch("thorn", [point(0, 0), point(-0.07, 0.38), point(0.074, 0.68), point(-0.08, 1), point(0.06, 1.36)],
           [0.142, 0.088, 0.084, 0.06, 0.004])
    for side, z in ((-1, 0.34), (1, 0.56), (-1, 0.91)):
        reach = side * (0.46 - z * 0.14)
        elbow = point(reach, z + 0.18)
        branch("thorn", [point(0, z), elbow, point(reach * 0.89, z + 0.5)], [0.078, 0.057, 0.002])
        stick("red", elbow, point(reach * 1.52, z + 0.3), 0.065, 0)
        stick("thorn", point(0, z - 0.1), point(-side * 0.22, z + 0.02), 0.059, 0)


def rock(seed):
    r = random.Random(seed + 80)
    for i in range((3, 2, 1)[seed]):
        size = (0.30, 0.16, 0.115)[i] * (1, 0.9, 0.72)[seed]
        base = at((0, 0.235, -0.27)[i], (0, 0.12, 0.13)[i], 0)
        angles = [j * math.tau / 6 + r.random() * 0.4 + seed for j in range(6)]
        rings("stone", [[base + Vector((math.cos(a) * d + shift, math.sin(a) * d, z + r.uniform(0, 0.18))) * size
                         for a in angles] for z, d, shift in ((-0.12, 1, 0), (0.76, 0.9, 0), (1.22, 0.56, -0.21))])
        if i == 0:
            ball("moss", *(base + at(-0.09, 0, 1.32 * size)), size * 0.51, 0.38, 0.4, seed, 2)
            tuft(*(base + at(-0.08, 0, 1.29 * size)), 0.45 * size)


def boulder():
    # Split the front of each stone ring and join the lips with a recessed seam.
    rng = random.Random(84)
    shell, crack = [], []
    for z, r, u, gap in (
        (0, 0.365, 0.116, 0), (0.193, 0.575, 0.104, 0), (0.348, 0.62, 0.179, 0.008),
        (0.528, 0.637, 0.049, 0.039), (0.677, 0.599, 0.166, 0.052),
        (0.829, 0.493, -0.021, 0.044), (0.933, 0.303, 0.038, 0.029), (0.966, 0.123, -0.027, 0.004),
    ):
        near = math.sqrt(r * r - u * u)
        left, right = at(u - gap, near, z), at(u + gap, near, z)
        row = [right]
        for i in range(1, 10):
            a = i * math.tau / 10 + rng.uniform(-0.103, 0.103)
            d = r * rng.uniform(0.96, 1.05)
            row.append(at(d * math.sin(a), d * math.cos(a), z + rng.uniform(-0.032, 0.032)))
        shell.append(row + [left])
        crack.append([left, at(u, near - gap * 2, z - gap), right])
    for mat, rows in (("stone", shell), ("ash", crack)):
        n = len(rows[0])
        faces = [(i, i + 1, i + n + 1, i + n) for j in range(len(rows) - 1)
                 for i in range(j * n, (j + 1) * n - 1)]
        if mat == "stone":
            faces.extend([list(reversed(range(n))), list(range((len(rows) - 1) * n, len(rows) * n))])
        solid(mat, sum(rows, []), faces)
    ball("leaf", *at(-0.263, 0.143, 0.925), 0.241, 0.459, 0.21, 6, 2)
    ball("moss", *at(-0.183, 0.089, 0.97), 0.173, 0.437, 0.187, 2, 2)
    ball("leaf", *at(-0.403, 0.253, 0.851), 0.129, 0.618, 0.239, 1, 2)


def rubble():
    for i, (u, v, r) in enumerate(((-0.454, 0.065, 0.163), (-0.152, -0.049, 0.202),
                                    (0.274, -0.042, 0.179), (0.468, 0.156, 0.152), (0.129, 0.266, 0.109))):
        stone = ball("stone", *at(u, v, r * 0.59), r, 0.857, 0.35, i, 2)
        for face in stone.data.polygons:
            face.use_smooth = False
    # Jagged ends on the two beams, with a few roof tiles still overlapping.
    shape = [(-0.409, -0.07), (0.258, -0.07), (0.403, -0.026), (0.229, 0.011), (0.33, 0.078), (-0.409, 0.078)]
    for u, v, z, angle, tilt in ((-0.176, 0.138, 0.162, 1.128, 0.44), (-0.051, 0.225, 0.209, 0.153, -0.294)):
        beam = rings("wood", [[(x, y, h) for x, y in shape] for h in (0, 0.099)])
        beam.location = at(u, v, z)
        beam.rotation_euler = (0, tilt, angle)
    for i in range(3):
        tile = box("red", *at(0.03 + i * 0.133, -0.062, 0.32 - i * 0.037), 0.158, 0.277, 0.083, 0.404)
        tile.rotation_euler.x = 0.414
    stick("trunk", at(-0.369, 0.301, 0.079), at(-0.257, 0.062, 0.465), 0.063, 0.041)


def charred():
    for p in circle(6, 0.355, 0.024, 0.27):
        stick("ash", (0, 0, 0.273), p, 0.121, 0.039)
    # Turn the lip inwards and down so the charred core sits in shadow.
    profile = ((0.256, 0), (0.178, 0.223), (0.216, 0.47), (0.145, 0.495), (0.114, 0.307))
    rings("ash", [list(circle(9, r, z)) for r, z in profile])
    for side, h in ((-1, 0.58), (1, 0.459)):
        p = at(side * 0.327, 0.047, 0.261)
        branch("ash", [at(0, 0, 0.129), p, at(side * 0.346, 0.058, h)], [0.098, 0.059, 0.045])
        stick("ash", p, at(side * 0.393, 0, h - 0.088), 0.052, 0.013)
    ball("ash", *at(0.188, 0.239, 0.061), 0.092, 0.62, detail=2)


def flowers(seed):
    for i in range(3):
        x, y, z = at((i - 1) * 0.18, (0, 0.1, -0.07)[(i + seed) % 3], 0.2 + 0.11 * (i == 1))
        stick("pine", (x, y, 0), (x, y, z), 0.028)
        tuft(x, y, 0, 0.13, "leaf")
        if DETAIL:
            blossom(Vector((x, y, z)), ("flower", "gold", "white")[seed], 0.113)
        else:
            ball(("flower", "gold", "white")[seed], x, y, z, 0.085, 0.8, detail=2)
            ball("gold" if seed != 1 else "red", x, y, z + 0.06, 0.04, detail=2)


def grass(seed):
    for i in range(2 + seed):
        tuft(*at((i - 0.5 - seed / 2) * 0.21, 0.12 * (-1) ** i, 0), 0.17 + i * 0.02, "leaf")


def reed(seed):
    for i in range(2 + seed):
        u = (i - 0.5 - seed / 2) * 0.16
        h = (0.53, 0.72, 0.45)[i]
        end = at(u * 1.25, 0, h)
        stick("pine", at(u, 0, 0), end, 0.032)
        stick("wood", end, end + at(u * 0.12, 0, 0.2), 0.062, 0.048)
        ball("straw", *(end + at(u * 0.12, 0, 0.21)), 0.047, detail=2)
        for side in (-1, 1):
            leaf("leaf" if i == 1 else "pine", at(u, 0, 0), at(u + side * 0.22, 0.1, h * 0.8), 0.075)


def stone_back():
    box("stone", 0, 0, 0, 0.96, 0.96, 0.13)
    box("dark", 0, 0.36, 0.12, 0.86, 0.14, 0.96)
    box("dark", -0.36, 0, 0.12, 0.14, 0.86, 0.96)
    for i in range(3):
        box("plum", 0, 0.28, 0.13 + i * 0.31, 0.72, 0.04, 0.275)
        box("plum", -0.28, 0, 0.13 + i * 0.31, 0.04, 0.72, 0.275)


def stone_front():
    for p in (-0.38, 0.38):
        box("stone", p, p, 0.02, 0.18, 0.18, 1.06)
        for z in (0.02, 0.88):
            box("stone", p, p, z, 0.24, 0.24, 0.18)
            box("plum", p, p, z + 0.15, 0.245, 0.245, 0.064)
        tuft(p + 0.09, p - 0.09, 0.095, 0.145)
    box("stone", 0, 0, 1.08, 1.03, 1.03, 0.15)
    box("plum", 0, 0, 1.22, 0.92, 0.92, 0.07)
    hip("stone", 1.35, 0.43, 0.14, 0.24)
    box("gold", 0.41, -0.41, 1.1, 0.19, 0.19, 0.21)
    for x, y in ((-0.25, -0.31), (-0.28, -0.12), (0.31, 0.22)):
        ball("leaf", x, y, 1.39, 0.195, 0.54, 0.29, 3)
        tuft(x, y, 1.46, 0.13)


def sprout():
    ball("soil", 0, 0, 0, 0.29, 0.44, 0.26, 4)
    for side in (-1, 1):
        ball("trunk", *at(side * 0.18, 0.12, 0.05), 0.117, 0.71, detail=2)
        leaf("leaf", (0, 0, 0.36), at(side * 0.39, 0, 0.54 - side * 0.08), 0.17)
    stick("pine", (0, 0, 0.07), (0, 0, 0.44), 0.048)
    ball("gold", 0, 0, 0.49, 0.085, 1.3, detail=2)


def cloud(material, size):
    for i, (u, v, z, r) in enumerate((
        (0, 0, 0, 0.78), (-0.36, -0.1, 0.46, 0.49), (0.27, -0.19, 0.32, 0.47),
        (-0.79, 0, 0.17, 0.37), (0.78, 0, 0.09, 0.41), (-0.54, 0.31, 0.01, 0.39),
        (0.51, 0.33, -0.02, 0.39), (0.09, 0.44, -0.07, 0.46), (-0.22, 0.53, 0.24, 0.31),
    )):
        ball(material, *(at(u, v, z) * size), r * size, 0.6 if not i else 0.88, 0.065, i)


def circle(count, radius, z, turn=0):
    for i in range(count):
        angle = i * math.tau / count + turn
        yield Vector((math.cos(angle) * radius, math.sin(angle) * radius, z))


def stump():
    for p in circle(6, 0.374, 0.034):
        stick("trunk", (0, 0, 0.315), p, 0.147, 0.049)
    cone("trunk", 0, 0, 0, 0.28, 0.406, 0.212, 9)
    for i, mat in enumerate(("wood", "trunk", "straw")):
        r = (0.183, 0.12, 0.064)[i]
        cone(mat, 0, 0, 0.4 + i * 0.014, r, 0.018, r)
    stick("trunk", (0, 0, 0.14), (0.22, 0.12, 0.39), 0.109, 0.064)
    tuft(0.22, 0.12, 0.37, 0.181)


def log():
    stick("trunk", (-0.48, 0, 0.19), (0.48, 0, 0.19), 0.198)
    for i, mat in enumerate(("wood", "soil", "straw")):
        x = 0.48 + 0.013 * i
        stick(mat, (x, 0, 0.19), (x + 0.014, 0, 0.19), 0.162 - i * 0.05)
    stick("trunk", (-0.14, 0, 0.18), (-0.22, 0, 0.5), 0.104, 0.072)
    ball("moss", 0, 0.03, 0.354, 0.19, 0.36, 0.37, 4)
    tuft(0.05, 0, 0.39, 0.123)


def blaze(frame, small=False):
    # Draw curved volumes in three layers. Compensate for the camera elevation
    # so all three colours meet at the same point on the ground.
    scale = 0.47 if small else 1
    sway = (0, 1, 0, -1)[frame]
    lift = (1, 0, -1, 0)[frame]

    def tongue(mat, x, depth, radius, height, bend, tip, base=1):
        rows = []
        for t, offset, width in ((0, -x * 0.27, 0.59), (0.16, -x * 0.12, 0.97), (0.32, 0, 1),
                                 (0.52, bend * 0.57, 0.69), (0.72, bend, 0.4),
                                 (0.86, 0.63 * bend + 0.37 * tip, 0.27), (1, tip, 0.03)):
            center = at((x + offset) / PX, depth / PX, (base + t * height + depth / 2) / PZ)
            rows.append([(center + p) * scale for p in circle(10, radius * width / PX, 0)])
        rings(mat, rows)

    tongue("ember", 0, 0, 6, 21 + lift, 2.4 * sway - 0.8 * lift, 4.3 * lift - 1.2 * sway)
    for side in (-1, 1):
        tongue("ember", side * 6.5, 0.55, 3.4, 14.4 + side * (2.6 * sway - 1.4),
               side * 1.35, side * 1.9 + 1.3 * lift)
    tongue("flame", 0, 5.86, 5.28, 13.5 + 1.25 * sway, 1.33 * lift, 2.7 * sway - 0.75 * lift)
    for side in (-1, 1):
        tongue("flame", side * 4.5, 4.25, 2.77, 8.9 + side * (1.44 * sway - 0.82), side, side * 1.83)
    tongue("window", -0.24, 10, 3.36, 7 - lift, 0.74 * sway, -1.78 * lift, 2.14)


def mushrooms(seed, glow=False):
    size = 1.34 if glow else 1
    for i, (u, v, z, r) in enumerate(((-0.12, -0.04, 0.435, 0.21), (0.17, 0.07, 0.24, 0.147), (-0.265, 0.135, 0.17, 0.11))):
        if seed and i == 2:
            break
        u = -u if seed else u
        center = at(u, v, z) * size
        x, y, h = center
        r *= size
        cone("white" if glow else "linen", x, y, 0, r * 0.47, h, r * 0.29)
        ball("white", x, y, h - 0.03, r, 0.33, detail=2)
        profile = ((-0.03, 1.09), (0.46, 0.89), (0.78, 0.48), (0.88, 0.1))
        rings("glow" if glow else ("red", "straw")[seed],
              [[center + p for p in circle(12, r * w, r * t)] for t, w in profile])
        for spot in list(circle(4, r * 0.69, r * 0.608, 0.3)) + [Vector((0, 0, r * 0.86))]:
            ball("glow" if glow else "white", *(center + spot), r * 0.185, detail=2)
    tuft(0, -0.1, 0, 0.15, "pine")


def blossom(center, colour, r):
    if DETAIL:
        for i in range(5):
            angle = math.tau * i / 5
            offset = at(math.sin(angle), -0.5 * math.cos(angle), 0.77 * math.cos(angle))
            ball(colour, *(center + offset * r * 0.67), r * 0.49, detail=2)
        ball("gold" if colour != "gold" else "red", *(center + at(0, 0.36, 0.21) * r), r * 0.415, detail=2)
        return
    for p in circle(5, r * 0.57, 0):
        ball(colour, *(center + p), r * 0.536, 0.84, detail=2)
    ball("gold", *(center + at(0, 0.028, r * 0.49)), r * 0.47, detail=2)


def bloom(seed):
    for i, (u, v, h) in enumerate(((-0.31, -0.04, 0.29), (-0.105, -0.14, 0.401), (0.15, -0.14, 0.348),
                                    (0.319, 0.05, 0.26), (0.076, 0.17, 0.219), (-0.2, 0.161, 0.188))):
        base = at(-u if seed else u, v, 0.05)
        tuft(*base, 0.182, "leaf")
        center = base + at(0, 0, h - 0.05)
        stick("pine", base, center, 0.031)
        blossom(center, ("white" if i in (1, 4) else ("flower", "gold")[seed]), 0.121)


def distant_arch():
    """The tiny landmark on isle1 is separate from the fallen shelters in the valley."""
    for x in (-0.384, 0.384):
        box("stone", x, 0, 0, 0.36, 0.38, 0.156)
        cone("plum", x, 0, 0.143, 0.186, 0.07, 0.167, 8)
        for i in range(3):
            cone("stone", x, 0, 0.208 + i * 0.256, 0.155, 0.24, 0.138, 8, 0.22)
        box("stone", x, 0, 0.969, 0.369, 0.38, 0.129)
        ball("leaf", x - 0.058, -0.135, 0.969, 0.117, 0.63, 0.28, 2)
        tuft(x, -0.169, 0.085, 0.184)
    for i in range(9):
        a = math.pi * (i + 0.5) / 9
        block = box("stone", 0.381 * math.cos(a), 0, 0.99 + 0.38 * math.sin(a), 0.127, 0.331, 0.236)
        block.rotation_euler.y = math.pi / 2 - a
    box("gold", 0, -0.18, 1.41, 0.152, 0.058, 0.188)
    ball("moss", -0.18, 0, 1.568, 0.195, 0.46, 0.39, 3)
    tuft(-0.19, 0, 1.6, 0.15)


def lily(seed):
    for i, (u, v, r) in enumerate(((-0.091, 0, 0.305), (0.219, 0.1, 0.158))):
        center = at((-u if seed else u), v, 0.018 + i * 0.034)
        arc = list(circle(14, r, 0, 3.47 + seed))[:-1]
        top = [center] + [center + p for p in arc]
        rings("leaf" if i else "pine", [[p - at(0, 0, 0.024) for p in top], top])
        if not i:
            blossom(center + at(0, 0, 0.101), ("flower", "white")[seed], 0.157)


def duck(frame):
    ball("linen", *at(-0.035, 0, 0.071), 0.153, 0.63, detail=2)
    ball("white", *at(0.086, 0, 0.236 - 0.046 * frame), 0.102, detail=2)
    stick("gold", at(0.146, 0, 0.193 - 0.051 * frame), at(0.263, 0, 0.173 - 0.051 * frame), 0.061, 0.041)
    ball("dark", *at(2.5 / PX, 0.125, (5.5 - frame + 0.125 * PX / 2) / PZ), 0.036, detail=2)
    stick("linen", at(-0.101, 0, 0.089), at(-0.222, 0, 0.153 + frame * 0.052), 0.078, 0.009)
    ball("white", *at(-0.062, 0.084, 0.094), 0.104, 0.575, detail=2)


def isle(seed):
    radius = (1.324, 1.519, 1.88)[seed]
    rng = random.Random(107 + seed)
    rim = [p * rng.uniform(0.94, 1.08) for p in circle(14, radius, 0, 0.11)]
    def layer(z, scale, rough=0):
        return [p * scale + at(0, 0, z + rng.uniform(-rough, rough)) for p in rim]
    rings("cliff", [layer(-1.504, 0.127, 0.104), layer(-1.107, 0.48, 0.175),
                    layer(-0.67, 0.833, 0.147), layer(-0.303, 0.975), layer(-0.072, 1)])
    rings("meadow", [layer(-0.19, 1.009), layer(-0.056, 1.034), layer(0, 0.989)])
    for i, p in enumerate(rim):
        length = rng.uniform(0.487, 1.198)
        x, y, _ = p * 0.77
        cone("cliff", x, y, -length, 0.044, length - 0.195, radius * 0.217, 5, i)
        if i % 3 == seed:
            base = p * 1.011
            for j in range(3):
                ball("leaf", *(base - at(0, 0, 0.072 + j * 0.17)), 0.143 - j * 0.029, 1.18, detail=2)
    if seed == 0:
        tree(3, 1.076)
    elif seed == 1:
        distant_arch()
    else:
        # Follow the lip down in parallel ribbons; keep the foam off the rock.
        for i, u in enumerate((-0.24, -0.085, 0.075, 0.225)):
            line = [at(u, -1.72, -0.05), at(u - 0.14, -0.73, -0.052), at(u + 0.11, 0.32, -0.052),
                    at(u, 1.78, 0), at(u, 2.02, -0.17), at(u - 0.03, 2.071, -1.311 - 0.174 * (i % 3))]
            branch("water", line, [0.115] * 5 + [0.062])
            ball("white", *line[3], 0.127, 0.55, detail=2)
            ball("water", *(line[-1] - at(0, 0, 0.176)), 0.053, 1.27, detail=2)
        for u, z in ((-0.16, -0.44), (0.093, -0.72), (-0.12, -1.14)):
            stick("water", at(u, 2.147, z), at(u, 2.151, z - 0.31), 0.049)
        for side in (-1, 1):
            for j in range(2):
                pos = at(side * (0.64 + j * 0.396), -0.721 + j * 0.391, 0)
                cone("trunk", *pos, 0.072, 0.421, 0.05)
                for k in range(3):
                    cone("pine", *(pos + at(0, 0, 0.215 + k * 0.253)), 0.347 - k * 0.06, 0.591 - 0.164 * j, sides=8)
    for i in range(7):
        side = (-1) ** i
        pos = at(side * rng.uniform(0.352, 0.854) * radius, rng.uniform(-0.39, 0.449) * radius, 0.058)
        if i % 3 == 0:
            ball("stone", *pos, 0.192, 0.93, 0.49, i, 2)
        else:
            pot(*pos, 0.142)
    for side in (-1, 1):
        for i in range(3):
            pos = at(side * radius * (0.257 + i * 0.15), radius * (0.765 - i * 0.149), 0)
            tuft(*pos, 0.156, "leaf")
            if i == 1:
                blossom(pos + at(0, 0, 0.154), "white", 0.116)


def point(x, depth, height):
    """Design in 1x pixels: on screen a point lands at (x, depth / 2 - height)."""
    return at(x / PX, depth / PX, height / PZ)


def pod(material, rows, depth=1, ribs=0, offset=0, sides=20, base=True):
    """A fruit grown around a (height, radius, drift) profile, optionally fluted."""
    count = ribs * (6 if DETAIL else 4) if ribs else sides
    cross = []
    for i in range(count):
        a = math.tau * i / count + offset
        r = 1 + 0.055 * math.cos(a * ribs) if ribs else 1
        cross.append((r * math.sin(a), depth * r * math.cos(a)))
    return rings(material, [[point(x + u * radius, v * radius, h) for u, v in cross] for h, radius, x in rows], base)


def stem(material, knots):
    branch(material, [point(x, y, z) for x, y, z, r in knots], [r / PX for x, y, z, r in knots])


def blade(material, base, tip, width):
    """A folded blade with a paler midrib on the large sheets."""
    start, end = point(*base), point(*tip)
    frond(material, start, end, width / PX)
    if DETAIL:
        ridge = start.lerp(end, 0.49) + point(0, 0, width * 0.68)
        bend = start.lerp(end, 0.8) + point(0, 0, width * 0.49)
        branch("moss" if material in ("leaf", "pine", "paint") else "straw",
               [start, ridge, bend, end], [0.018, 0.018, 0.012, 0.003])


def shoot(x, y, z, size=1):
    for s in (-1, 1):
        leaf("leaf" if s < 0 else "moss", point(x, y, z),
             point(x + s * 5.9 * size, y - size, z + (4 + s) * size), 2.85 * size / PX)


def roots(x, y, size=1):
    for s in (-1, 1):
        blade("leaf", (x, y, 0.2), (x + s * size * 4, y - 2, size * 3), 2.2 * size)
    blossom(point(x - 0.6, y + 0.5, size * 2.2), "flower", size * 1.85 / PX)


def vent(x, z, skin):
    # A hollow where the stalk used to be, not a chimney.
    cone(skin, *point(x, 0, z - 2), 2.3 / PX, 2 / PZ, 3.1 / PX, 9)
    cone("dark", *point(x, 0, z), 2.05 / PX, 0.2 / PZ, 2.05 / PX, 9)


def hollow(x, depth, bark, lit=True):
    """A curled lip around an open door. Leave 14 pixels across and no sill."""
    def arch(r, d):
        a = [(r - 1.5, 0), (r, 3.2)]
        a += [(r * math.cos(i * math.pi / 12), 7 + 1.17 * r * math.sin(i * math.pi / 12)) for i in range(13)]
        a += [(-r, 3.2), (1.5 - r, 0)]
        return [point(x + u, depth + d, z) for u, z in a]

    rings(bark, [arch(9.1, -6), arch(9.1, -1), arch(8.6, 0), arch(7.1, 0.4), arch(6.95, -0.7)])
    rings("dark", [arch(7.1, -2), arch(7.1, -0.6)])
    if lit:
        # Light from within spills across the earth; the doorway stays open.
        for i, material in enumerate(("trunk", "wood", "window")):
            r = 6.1 - i * 0.97
            band = [(u * r, h) for u, h in ((-1, 1.7), (-0.86, 1.2), (-0.66, 0), (0.83, 0), (1, 1.7))]
            band += [(r * math.cos(j * math.pi / 10), 1.7 + (4 - i * 1.7) * math.sin(j * math.pi / 10))
                     for j in range(1, 11)]
            rings(material, [[point(x + u, depth + d, z) for u, z in band] for d in (-0.62, -0.5 + i * 0.08)])
    if DETAIL:
        for s in (-1, 1):
            for i in range(3):
                stem("wood", [(x + s * 8.2, depth + 0.12, 3 + 2 * i, 0.22),
                              (x + s * 7.6, depth + 0.32, 4 + 2 * i, 0.1)])


def shell(seed):
    if seed == 0:
        # Bottle gourd with a bent neck.
        pod("straw", [(0, 9, 0), (3, 12, 0), (10, 14, 0), (16, 12.8, 0), (21, 7.7, 0),
                      (23, 5.2, -0.6), (27, 6, -1.4), (30, 5.5, -2.4), (32, 2.3, -3)], 0.73, 9)
        blade("leaf", (-3, 0, 31), (9, 0, 29), 4)
        if DETAIL:
            for x, d, h, r in ((-10, 6.2, 16, 0.71), (-9, 6, 18, 0.46), (-12, 4.1, 14, 0.5),
                               (4, 7.5, 18, 0.59), (10, 5.9, 16, 0.77), (11, 5.5, 13, 0.4)):
                ball("linen", *point(x, d, h), r / PX)
            for s in (-1, 1):
                stem("wood", [(s * 3, 3, 23, 0.24), (s * 6.5, 6.4, 19, 0.31),
                              (s * 10, 6.9, 15, 0.37), (s * 11, 6.1, 9, 0.19)])
        vent(-3, 33, "pine")
    elif seed == 1:
        # The scales overlap like the cup of an acorn, not a tiled roof.
        pod("wood", [(0, 7.9, 0), (6, 11, 0), (15, 12, 0), (22, 11, 0)], 0.76)
        pod("trunk", [(17, 12.4, 0), (19, 14.3, 0), (23, 13, 0), (27, 8, 1), (28, 3.2, 1)], 0.8)
        for row, (radius, z, count) in enumerate(((12.4, 20, 13), (10, 23.6, 11), (6, 26, 8))):
            for i in range(count):
                a = (i + 0.5 * row) * math.tau / count
                ball("trunk", *point(radius * math.sin(a), radius * 0.8 * math.cos(a), z),
                     3.35 / PX, 0.86, detail=2)
        vent(2, 31, "wood")
        if DETAIL:
            for s in (-1, 1):
                for i in range(3):
                    stem("trunk", [(s * (9 + i), 4.4 - i, 8, 0.19), (s * (9.4 + i), 5.6 - i, 18, 0.38)])
    elif seed == 2:
        # Two wrinkled halves meet along a high off-centre seam.
        for s in (-1, 1):
            pod("wood" if s < 0 else "trunk",
                [(0, 5.8, s * 5), (6, 9, s * 6), (12, 9.7, s * 6.2), (19, 8, s * 5.6),
                 (23, 4.8, s * 4), (24, 2.3, s * 2.4)], 0.93, 7, 0.25 * s)
            for i in range(2 if DETAIL else 1):
                stem("trunk", [(s * (13 - i), 4.4 + 2 * i, 7, 0.65),
                               (s * (14 - 2 * i), 5 + 2 * i, 14, 0.87),
                               (s * (10 - i), 6.4 + i, 18, 0.96), (s * 9, 4.8 + i, 22, 0.4)])
        stem("straw", [(0, 9, 13, 1.16), (0, 8, 18, 1.35), (-1, 5, 23, 1.4), (0, 0, 25, 1.1)])
        vent(0, 26, "wood")
        blade("leaf", (-1, 0, 25), (-10, 0, 26), 3.1)
        if DETAIL:
            stem("dark", [(0, 0, 26, 0.51), (-1.5, 5, 23, 0.69), (0, 8, 21, 0.48),
                          (-0.7, 9, 17, 0.53), (0.3, 9, 15, 0.26)])
            for s in (-1, 1):
                stem("trunk", [(s * 3, 6.5, 22, 0.35), (s * 4, 8.2, 18, 0.54),
                               (s * 6, 8.8, 17, 0.43), (s * 6, 9.3, 14, 0.19)])
    elif seed == 3:
        pod("wall", [(0, 11, 0), (5, 12, 0), (14, 10, 0), (20, 9, 0)], 0.8)
        pod("linen", [(17, 10, 0), (18.6, 16.2, 0), (20, 17, 0)], 0.81)
        pod("red", [(19.8, 17, 0), (22, 17.25, 0), (27, 14, 0), (31.3, 8.5, 1), (33, 2.3, 2)], 0.81)
        for x, d, h, r in ((-10, 7, 26, 3), (0, 12, 25, 2.4), (15, 3, 24, 2.3),
                           (-4, 3, 32, 2.4), (-15, 0, 24, 1.85)):
            ball("linen", *point(x, d * 1.09, h + 0.42), r / PX, 0.94)
        vent(2, 33.7, "red")
        if DETAIL:
            for x, y, h in ((-6, 12.4, 23), (6, 12.4, 24), (-11, 7, 27), (7.4, 7, 30), (13.4, 8.1, 22)):
                ball("linen", *point(x, y, h), 0.049, 0.87)
            for i in range(-6, 7):
                a = i * math.pi / 14
                stem("wall", [(8 * math.sin(a), 8 * math.cos(a), 17, 0.34),
                              (16 * math.sin(a), 13 * math.cos(a), 18.65, 0.42)])
    else:
        pod("paint", [(0, 9, 0), (9, 13, 0), (17, 12.5, 0), (24, 9, 1),
                      (31, 6, 3), (35, 2.4, 6)], 0.8, 7)
        blade("leaf", (8, 6, 3), (13, 0, 26), 6)
        blade("moss", (-9, 7, 4), (-14, -2, 19), 5)
        blade("leaf", (6, 0, 34), (-4, -1, 31), 3.6)
        for i in range(3):
            ball("window", *point(2.5 - i, 5.7 + 1.8 * i, 29.5 - 4.8 * i), (1.6 + 0.33 * i) / PX)
        if DETAIL:
            stem("moss", [(5, 3, 33, 0.35), (0, 6, 29, 0.62), (-3, 8, 26, 0.75),
                          (-6, 8.6, 21, 0.77), (-7, 9.2, 12, 0.49)])
        vent(6, 36, "pine")


# The door of each house and its bark, and its windows: one for each of the three who live there. They climb on one side,
# as the seeds of the pod do: two of them over a door would be a face.
DOORS = ((-1, 12, "trunk"), (1, 10.8, "wood"), (0, 11, "wood"), (-1, 10.7, "trunk"), (-2, 12.2, "wood"))
WINDOWS = (
    ((12, 7.5, 13), (10, 9.5, 20), (4.5, 10.5, 25.5)),
    ((11.5, 8, 15), (10.5, 12, 25), (4, 12, 30.5)),
    ((12.6, 9.5, 14), (11, 10.5, 20.5), (5.5, 11, 25.5)),
    ((9.5, 8, 15), (11.5, 14, 26.5), (5, 14, 32.5)),
)
# Three live in a house, and the shell has room for them. The door keeps the size of a viva.
SHELL = 1.16


def house(seed):
    shell(seed)
    resize(SHELL)
    x, depth, bark = DOORS[seed]
    hollow(x, depth * SHELL, bark)
    for x, d, h in WINDOWS[seed] if seed < len(WINDOWS) else ():
        # A round hole with a rim of bark, that looks at who looks.
        for material, near, r in (("trunk", 0, 3), ("window", 0.9, 1.8)):
            stick(material, point(x * 0.8, d - 4, h - 1), point(x, d + near, h), r / PX)
    roots(-13.3, 10.6, 1.19)
    tuft(*point(13, 10, 0), 0.21, "moss")


def nest():
    # Two hollows at the back and one a little nearer: all three faces can be seen.
    for i, (x, d) in enumerate(((-6.6, -5), (6.6, -5), (0, 8))):
        earth = pod("wood", [(0, 6, 0), (1.5, 7.8, 0), (3, 7.1, 0), (2.9, 5.9, 0), (0.8, 5, 0)], sides=12)
        earth.location = point(x, d, 0)
        cup = pod("soil", [(3.02, 6, 0), (1.8, 5.3, 0), (1, 3.6, 0)], sides=12, base=False)
        cup.location = earth.location
        if DETAIL:
            for j in range(6):
                a = j * 2.4 + i
                ball("straw", *point(x + math.sin(a) * 6.6, d + math.cos(a) * 6.6, 2.98), 0.018, 0.49)
    for s in (-1, 1):
        roots(s * 10, 4, 0.8)
        blade("moss", (s * 6, 10, 0), (s * 12, 6, 1), 2.2)
    shoot(0, -10, 0.6, 0.72)


def lantern():
    stem("pine", [(0, 0, 0, 2), (-3, 0, 10, 1.6), (-5, 0, 20, 1.3), (-4, 0, 27, 1.3),
                  (-1, 0, 31, 1.2), (3, 0, 31, 1.1), (5, 0, 28, 1.1)])
    blade("leaf", (-4, 0, 20), (-11, 0, 25), 3.7)
    blade("moss", (-2, 0, 9), (5, -1, 12), 3)
    light = pod("window", [(14, 0.7, 5), (15, 3.3, 5), (19, 5.8, 5), (23, 5.7, 5),
                           (27, 4.4, 5), (28, 1.4, 5)], 0.87, 7)
    for face in light.data.polygons:
        face.use_smooth = True
    pod("flower", [(25, 5, 5), (27, 5.2, 5), (29.6, 1.8, 5)], 0.9, 6)
    for x in (-1, 1):
        blade("flower", (5, 2, 29), (5 + x * 5, 4, 23), 2.5)
    ball("gold", *point(5, 0, 14), 0.085, 1.45)
    roots(0, 1)
    # A lamp for a street, and not a tree: its light is smaller than who passes under it.
    resize(0.76)


def bead(x, d, z, r):
    pod("water", [(z, r * 0.42, x), (z + r * 0.6, r, x), (z + r * 1.25, r * 0.88, x),
                  (z + r * 2.68, r * 0.04, x)], 1, sides=12).location = point(0, d, 0)
    ball("white", *point(x - 0.37 * r, d + 0.61 * r, z + r * 1.37), r * 0.31 / PX)


def drop():
    bead(0, 0, 0, 2.9)


def dew():
    pod("stone", [(0, 7, 0), (1, 10, 0), (3.8, 11, 0), (4, 9, 0), (1, 8, 0)], 0.86, sides=12)
    pod("water", [(2, 8.4, 0), (3, 9.3, 0)], 0.86, sides=12)
    for x, y in ((-4, 1), (5, -2)):
        stick("white", point(x, y, 3.04), point(x + 3, y, 3.04), 0.018)
    stem("pine", [(-9, -4, 0, 2), (-12, -4, 9, 1.5), (-10, -4, 20, 1.4), (-7, -4, 22, 1)])
    blade("moss", (-10, -4, 20), (-16, -5, 25), 3.7)
    # A trough: the sides of the leaf turn up around a runnel of dew.
    rows = []
    stream = []
    for x, d, z, w in ((-11, -4, 21, 0.5), (-6, -3, 22, 6), (0, -1, 20, 4.6), (3, 0, 17, 1)):
        rows.append([point(x, d + t * w, z + abs(t) * w * 0.54) for t in (-1, -0.5, 0, 0.5, 1)])
        stream.append([point(x, d + t * w, z + w * 0.19) for t in (-0.31, 0.31)])
    for skin, strip in (("leaf", rows), ("water", stream)):
        n = len(strip[0])
        solid(skin, sum(strip, []), [(i, i + 1, i + n + 1, i + n) for i in range(n * 3) if i % n != n - 1])
    bead(3, 0, 10, 1.91)
    roots(-10, 3, 0.8)


def sunstone():
    for i, (x, d, r) in enumerate(((-8, 1, 3), (7, 2, 3.5), (4, 5, 2.6), (-5, 5, 2.5))):
        ball("trunk", *point(x, d, 1.7), r / PX, 0.8, 0.27, i, 1)
    pod("gold", [(0, 5.5, 0), (4, 8.4, 0), (10, 6.8, -1), (12.3, 3.9, -1)], 0.8, sides=7)
    # A little sun trapped in amber. The stage supplies its light.
    ball("window", *point(0, 5.5, 7), 0.116, 1.13)
    for i in range(7):
        a = i * math.tau / 7
        dx, dz = math.sin(a), math.cos(a)
        stem("window", [(dx * 3.8, 5.6, 7 + dz * 3.6, 0.7), (dx * 5.6, 5.2, 7 + dz * 5, 0.38)])
    for s in (-1, 1):
        tuft(*point(s * 8.5, -2, 0), 0.15)


def pile():
    """Apples that fell from the great tree: as large as the ones on it."""
    for i in range(7):
        a = i * math.tau / 7
        blade("leaf" if i % 2 else "moss", (0, 0, 0.2), (9.5 * math.sin(a), 8 * math.cos(a), 2.4), 3.4)
    for x, d, h in ((-3, -4, 3.2), (3, -4, 3.2), (-5.6, 2, 3), (0, 3.4, 3), (5.6, 2, 3), (0, -1, 7.4)):
        fruit(point(x, d, h), 2.7 / PX)


def leaves():
    """A low heap that the wind brought, or what is left of something that fell."""
    for j, (count, r, z) in enumerate(((7, 9.5, 0.8), (5, 6.5, 2.6))):
        ball("soil", *point(0, 0, z), 0.7 * r / PX, 0.36, 0.18, j, 2)
        for i in range(count):
            a = (i + j * 0.34) * math.tau / count
            blade(("wood", "trunk", "soil", "red")[i % 4], (0, 0, z + 1.6),
                  (r * math.sin(a), r * 0.82 * math.cos(a), z + 0.2 + i % 2 * 1.6), 3.1)
    blade("straw", (-3, 3, 3), (4, 4, 5.4), 2.6)
    stem("trunk", [(-1, 0, 4, 0.5), (3, -1, 7.6, 0.3)])


def porthole(x, depth, h, r, bark, inside):
    """A round window that looks at who looks, with a thick rim of bark."""
    def ring(radius, d):
        return [point(x + radius * math.cos(i * math.tau / 20), depth + d, h + radius * math.sin(i * math.tau / 20))
                for i in range(20)]
    rings(bark, [ring(r + 2, -5), ring(r + 2, 0), ring(r + 1.2, 0.8), ring(r, 0.8), ring(r, -0.4)])
    rings(inside, [ring(r, -2), ring(r, 0)])


def larder(full=False):
    """The pantry that the vivas build: a round basket on two feet. The stage shows `full` up to where the dew is."""
    for s in (-1, 1):
        stem("trunk", [(s * 7.5, 4, 5, 2), (s * 8.3, 5.5, 0, 1.7)])
        stem("trunk", [(s * 7, -4, 5, 1.8), (s * 7.5, -5, 0, 1.5)])
    pod("wood", [(3, 7, 0), (5.5, 10.8, 0), (10, 13, 0), (15, 13, 0), (20, 11, 0), (23, 8, 0)], 0.8)
    for h, r in ((6, 11.3), (10.5, 13.5), (16, 13.1)):
        pod("straw", [(h - 0.5, r - 0.6, 0), (h, r, 0), (h + 0.9, r, 0), (h + 1.4, r - 0.6, 0)], 0.8)
    if DETAIL:
        for i in range(-5, 6):
            a = i * math.pi / 12
            stem("trunk", [(13 * math.sin(a), 10.5 * math.cos(a), 9, 0.3), (13.1 * math.sin(a), 10.6 * math.cos(a), 15, 0.3)])
    porthole(0, 11.5, 12.5, 6.2, "trunk", "water" if full else "dark")
    if full:
        for x, h, r in ((-2.4, 14.6, 1.1), (2.3, 10, 0.75)):
            ball("white", *point(x, 11.6, h), r / PX, 1, detail=2)
    pod("pine", [(20.4, 13, 0), (22, 14, 0), (26.5, 10, 0), (29.5, 3, 0)], 0.72, 9)
    for i in range(9):
        a = math.tau * (i + 0.5) / 9
        blade("leaf" if i % 2 else "moss", (0, 0, 29.6), (15.6 * math.sin(a), 11.5 * math.cos(a), 20.6), 4.3)
    bead(0, 0, 29, 1.9)


def shrine(full=False):
    """The altar: a low table of stone that the years have rounded, with a bowl for the dew."""
    pod("stone", [(0, 12.4, 0), (1.6, 13, 0), (3.2, 12.2, 0), (3.6, 9, 0)], 0.72, sides=14)
    pod("stone", [(3, 8.4, 0), (5.4, 6.4, 0), (10, 6, 0), (13, 8.6, 0)], 0.74, sides=14)
    pod("stone", [(12.4, 11, 0), (13.4, 14, 0), (15.8, 14.4, 0), (17, 13.2, 0)], 0.72, sides=14)
    pod("plum", [(4.6, 7.4, 0), (5.2, 7.9, 0), (5.8, 7.2, 0)], 0.74, sides=14)
    pod("wood", [(16.6, 5, 0), (19.6, 8, 0), (20.4, 8, 0), (20.4, 6.8, 0)], 0.8, sides=18)
    pod("water" if full else "dark", [(19, 6, 0), (20.6, 6.5, 0)], 0.8, sides=18)
    # A drop is cut in its foot, and shines while there is dew in the bowl.
    drop = [(0, 11.4), (1.1, 9.2), (1.7, 7.6), (1.1, 6.3), (0, 5.9), (-1.1, 6.3), (-1.7, 7.6), (-1.1, 9.2)]
    rings("water" if full else "dark", [[point(x, d, h) for x, h in reversed(drop)] for d in (3, 6.6)])
    for x, d, size in ((-9.5, 6, 0.16), (10.5, 4, 0.13), (-6, 8.4, 0.11)):
        ball("moss", *point(x, d, 16.4), size, 0.5, 0.3)
        blade("leaf", (x, d, 16), (x * 1.16, d + 2, 11.6), 2)
    roots(-10.5, 7, 0.8)


def cairn():
    for i, (x, z, r) in enumerate(((0, 2, 8), (1, 6.5, 6.1), (-0.5, 10.8, 4.8), (0.6, 14, 3.3))):
        ball("stone", *point(x, 0, z), r / PX, 0.43 + i * 0.06, 0.22, i, 2)
    shoot(0, 0, 15)
    roots(-6, 3, 0.67)


def compost():
    # One heap of earth, with what is still to rot in it.
    ball("trunk", *point(0, 0, 0), 8.6 / PX, 0.62, 0.3, 1, 2)
    for i, (x, d, h, skin) in enumerate(((-5, 4, 2.6, "straw"), (3.5, 5, 3, "moss"), (-1, 3, 5, "wood"), (5, 1, 3.6, "red"))):
        blade(skin, (x - 2, d, h), (x + 2.4, d + 1, h - 0.6 + i % 2), 2)
        if DETAIL:
            ball("straw", *point(x + 1.4, d + 1.6, h - 1.3), 0.03, detail=1)
    shoot(0, -2, 5, 0.86)


def bridge(along):
    def path(u, v, h):
        return (u, v, h / PZ) if along == "x" else (v, -u, h / PZ)

    profile = [(-0.39, 3.6), (-0.34, 3.1), (0, 3.9), (0.34, 3.1), (0.39, 3.6), (0.34, 0), (-0.34, 0)]
    rings("leaf", [[path(u, v, h) for v, h in reversed(profile)] for u in (-0.505, 0.505)])
    for s in (-1, 1):
        stick("pine", path(-0.5, s * 0.39, 3.6), path(0.5, s * 0.39, 3.6), 0.049)
        for i in range(-2, 2):
            u = i * 0.237
            stick("pine", path(u, 0, 3.89), path(u + 0.192, s * 0.35, 3.2), 0.038, 0.021)
            if DETAIL:
                stick("moss", path(u + 0.12, 0.21 * s, 3.5), path(u + 0.12, s * 0.31, 3.31), 0.012)
    stick("straw", path(-0.5, 0, 3.94), path(0.5, 0, 3.94), 0.053)


def gate():
    for s in (-1, 1):
        stem("pine", [(s * 11, 0, 0, 3.5), (s * 12, 0, 12, 2.2), (s * 10, 0, 21, 2.1),
                      (s * 7, 0, 26, 2.3), (0, 0, 30, 1.8)])
        stem("leaf", [(s * 13, 0, 0, 1), (s * 10, 2, 11, 1.25), (s * 12, 1, 20, 1.3),
                      (s * 9, 0, 27, 1.4), (-s * 4, 1, 32, 0.8)])
        for x, z in ((12, 11), (10, 21), (5, 29)):
            blade("moss" if z == 21 else "leaf", (s * x, 0, z), (s * (x + 6), -3, z + 5), 3.5)
        roots(s * 11, 3)
    shoot(0, 0, 31)
    blossom(point(0, 1, 30), "flower", 0.21)
    ball("window", *point(0, 0, 24), 0.128, 1.47)


# A shelter holds one on each floor, and is as wide as its tile. The height of a floor is known by the stage.
SLIM = 0.86


def floor_back():
    pod("pine", [(0, 13, 0), (2, 14, 0), (2.4, 12, 0)], 0.84, sides=12)
    pod("straw", [(2, 11.5, 0), (2.6, 11.5, 0)], 0.83)
    for i in range(-3, 4):
        stem("dark", [(i * 2.9, -11 + abs(i) * 2, 1, 2.5), (i * 3, -11 + abs(i) * 2, 16, 2.5)])
    for side in (-1, 1):
        stem("pine", [(11 * side, 0, 0, 2), (8 * side, -4, 11, 2), (2 * side, -9, 16, 1.5)])
        ball("window", *point(side * 8.3, -2, 9), 0.066, 1.45)
    resize(SLIM, 1)


def floor_front():
    # The same plait crosses the seam at the foot and head of each storey.
    for s in (-1, 1):
        for j, material in enumerate(("pine", "leaf", "moss")):
            knots = []
            for i in range(9):
                a = i * math.pi / 4 + j * math.tau / 3
                knots.append((s * (12.6 + 1.57 * math.cos(a)), 1.55 * math.sin(a), i * 2, 1.45))
            stem(material, knots)
        blade("leaf", (s * 13, 0, 8), (s * 18, -1, 14), 2.8)
        roots(s * 12.7, 2.4, 0.88)
    resize(SLIM, 1)


def cap():
    pod("pine", [(1.8, 13.8, 0), (5.4, 15.7, 0), (10, 11, 0), (13, 4, 0)], 0.6, 9)
    for i in range(10):
        a = math.tau * i / 10
        x, d = math.sin(a), math.cos(a)
        blade("leaf" if i % 2 else "moss", (0, 0, 13), (19.8 * x, 11 * d, 3.8), 5)
        if i % 2 == 0:
            ball("gold", *point(15 * x, 9 * d, 3.6), 0.078, 1.28)
    stem("pine", [(0, 0, 11, 1.6), (0, 0, 16, 1)])
    shoot(0, 0, 15, 1.18)
    ball("window", *point(0, 0, 17), 0.105, 1.4)
    resize(SLIM, 0.92)


def ruin(seed):
    # Pieces of the surviving stone shelters, including the purple course and corner boss.
    box("stone", 0, 0, 0, 0.95, 0.95, 0.13)
    for i, p in enumerate((-0.38, 0.38)):
        height = ((0.78, 0.21), (0.16, 0.96), (0.3, 0.25))[seed][i]
        box("stone", p, p, 0.06, 0.24, 0.24, 0.16)
        box("plum", p, p, 0.17, 0.245, 0.245, 0.064)
        box("stone", p, p, 0.2, 0.18, 0.18, height)
        tuft(p, p, height + 0.15, 0.138)
        for j in range(((2, 1), (0, 2), (1, 0))[seed][i]):
            box("plum", p * 0.77, 0.13, 0.13 + j * 0.3, 0.13, 0.5, 0.274)
    slope = (0.48, -0.64, -0.18)[seed]
    for material, z, width, thick in (("stone", 0, 0.86, 0.15), ("plum", 0.15, 0.82, 0.054), ("stone", 0.2, 0.64, 0.09)):
        slab = box(material, 0, -0.051, 0.145 + abs(slope) * 0.54 + z, width, width * 0.76, thick, -0.15)
        slab.rotation_euler.y = slope
    box("gold", 0.327, -0.31, 0.112, 0.148, 0.148, 0.16, 0.31)
    for j in range(3):
        ball("leaf", *point(-4 + 3 * j, 1, 8 + 11 * abs(slope) - slope * (j - 1) * 4), 0.142, 0.67, 0.33, j)
    roots(-7, 7, 0.85)
    tuft(0.37, -0.23, 0.16, 0.19)


def boat(wreck=False):
    # Each end of the half walnut curls upwards. The split one holds a pool.
    def lip(r, h):
        row = []
        for i in range(24):
            a = i * math.tau / 24
            u, v = math.sin(a), math.cos(a)
            z = h + 4.4 * u ** 4
            if wreck:
                z = max(0, z - 2.3 * (1 + u) - (3 if i == 2 else 0))
            row.append(point(15 * u * r, (7.8 * v + 4 * u) * r, z))
        return row

    rings("trunk", [lip(0.52, -0.7), lip(0.91, 2.4), lip(1, 6.3)])
    rings("wood", [lip(1, 5.9), lip(1.02, 7.3), lip(0.89, 7.4), lip(0.86, 6.2)], base=False)
    rings("dark", [lip(0.68, 3.4), lip(0.9, 6.7)])
    def grain(u, scale, height):
        h = height + 4.4 * u ** 4 - (2.3 * (1 + u) if wreck else 0)
        return point(u * 15, (7.8 * math.sqrt(1 - u * u) + 4 * u) * scale, max(0, h))

    for i in range(-4, 5, 1 if DETAIL else 2):
        stick("wood", grain(i * 0.13, 0.64, 1.8), grain(i * 0.21, 1, 5.9), 0.025, 0.044)
        if DETAIL:
            stick("trunk", grain(i * 0.16 + 0.06, 0.96, 2.8), grain(i * 0.2 + 0.07, 1.05, 5.4), 0.023, 0.008)
    if wreck:
        ball("water", *point(4, 0, 4.9), 0.31, 0.17)
        stem("dark", [(-5, 6.4, 6.7, 1.55), (-2, 8.3, 3, 1.35), (-4, 7, 1, 0.6)])
        stem("trunk", [(-11, -3, 7, 0.85), (-7, -5, 12, 0.75), (-5, -4, 10, 0.37)])
    else:
        for x in (-6, 4):
            blade("moss", (x - 5, x * 0.25, 6.9), (x + 4, x * 0.25, 6.9), 4.9)


def ship(frame):
    boat()
    for s in (-1, 1):
        for d in (-1, 1):
            stem("pine", [(11 * s, 5 * d + 3 * s, 8, 0.7), (13 * s, 7 * d, 26, 0.64)])
        ball("window", *point(s * 11, 5 + 3 * s, 8), 0.074, 1.38)
    pod("berry", [(16, 3, 0), (21, 10, 0), (29, 15, 0), (37, 14, 0), (42, 10.8, 0),
                  (44, 5, 0), (42, 0.4, 0)], 0.94, 8)
    for i in range(8):
        a = (i + 0.5) * math.tau / 8
        stem("straw", [(math.sin(a) * r, math.cos(a) * r * 0.94, z, w)
                       for z, r, w in ((16, 3, 0.6), (21, 9.6, 1), (29, 14.4, 1.25), (37, 13.4, 1.3),
                                        (42, 10.5, 0.93), (44, 4.3, 0.48))])
    for x, d, h, r in ((-9, 9, 39, 2.5), (-5, 9, 41, 1.2)):
        ball("linen", *point(x, d, h), r / PX, 0.61)
    stem("trunk", [(0, 0, 42, 1.6), (1, 0, 47, 1), (3, 0, 49, 0.68)])
    blade("leaf", (1, 0, 46), (-12, -1, 49 - frame * 3), 4.1)
    blade("moss", (1, 0, 46), (8, 1, 46 + frame * 3), 3.1)


def jetty():
    for i, (x, y, r) in enumerate(((-9, -2, 6.5), (0, -7, 6), (9, 0, 6.5), (-1, 6, 7.3))):
        pod("stone", [(-1, 0.83 * r, 0), (1.6, r, 0), (2.8, 0.74 * r, 0)],
            0.79, offset=i * 0.68, sides=7).location = point(x, y, (0.9, 0, 0.5, 1.1)[i])
    tuft(*point(-10, -7, 2), 0.15)
    ball("moss", *point(-8, -6, 2), 0.14, 0.53, 0.3)
    blossom(point(8, -5, 3), "white", 0.11)


def mill(old=False):
    skin, husk, leaf_skin = ("wood", "trunk", "soil") if old else ("straw", "paint", "leaf")
    pod(skin, [(0, 10, 0), (8, 13, 0), (18, 12, 1), (24, 9, 2), (31, 9, 3),
               (42, 13, 3), (51, 15, 1), (58, 11, 1), (63, 2, 4)], 0.8, 9)
    for i in range(8):
        a = math.tau * i / 8
        u, v = math.sin(a), math.cos(a)
        if abs(u) > 0.65 or v < 0:
            blade(husk, (u * 10, v * 8, 0), (u * 15, v * 11, 19 if not old else 11), 4.6)
        if not old or i % 3:
            blade(leaf_skin, (3, 0, 34), (2 + u * 19, v * 14, 26 + (i % 2) * 3 - 5 * old), 6)
        blade(husk if i % 2 else leaf_skin, (4, 0, 63), (2 + 17 * u, 13 * v, 48 + i % 2 * 5), 6.4)
    if old:
        tuft(*point(4, 0, 61), 0.18, "trunk")
    else:
        shoot(4, 0, 62, 1.1)
    hollow(-1, 12.4, "trunk", not old)
    roots(-12, 5, 1.12)
    if old:
        stem("dark", [(8, 9, 43, 1.4), (5, 10, 36, 1), (8, 8, 33, 1), (4, 9, 29, 0.8)])
        tuft(*point(9, 2, 18), 0.21, "trunk")
    else:
        # A leaf hopper feeding into the waist of the pod.
        blade("leaf", (9, 2, 18), (20, -1, 28), 6)
        blade("moss", (9, 3, 18), (13, 2, 28), 4)
        bead(15, 3, 23, 2.1)
        ball("window", *point(4, 8, 23), 0.118)
    stick("trunk", point(0, 6, 50), point(-5, 13, 50.5), 0.24)


def blades(frame, old=False):
    # Six scooped petals turn by a quarter petal per frame. Their bearing stays at (-5, -44).
    axle = at(-0.38, 0.925, 0)
    right, up = at(0.925, 0.38, 0), Vector((0, 0, 1))
    for i in range(6):
        a = (i + frame / 4) * math.tau / 6
        out = right * math.cos(a) - up * math.sin(a)
        side = right * math.sin(a) + up * math.cos(a)

        def petal(r, w=0, h=0):
            return (out * r + side * w + axle * h) / PX

        if old and i in (1, 4, 5):
            stick("trunk", petal(0), petal(9 + i, 1), 0.073, 0.022)
            continue
        size = 0.72 if old and i == 0 else 1
        rows = []
        for r, w, offset, arch in ((1, 1.5, 0, 0), (11, 3.6, 0.6, 0.6), (19, 6.7, 2, 2),
                                   (25, 7.5, 4, 2.2), (30, 5, 4.6, 1), (32, 0.2, 4.2, 0)):
            rows.append([petal(r * size, (offset + w * t) * size, arch - t * 2.6 - abs(t) * arch)
                         for t in (-1, 0, 1)])
        for j in range(5):
            colour = ("wood" if j < 3 else "trunk") if old else ("gold" if not j else "linen" if j < 3 else "flower")
            solid(colour, rows[j] + rows[j + 1], [(0, 3, 4, 1), (1, 4, 5, 2)])
        if DETAIL:
            branch("trunk" if old else "straw", [row[1] + axle * 0.012 for row in rows],
                   [0.035, 0.039, 0.032, 0.024, 0.018, 0.005])
    for material, h, r in (("trunk", 1, 7), ("wood" if old else "gold", 2.8, 5.7)):
        stick(material, -axle * 0.054, axle * h / PX, r / PX)
    ball("dark" if old else "window", *(axle * 0.13), 0.137)
    if DETAIL:
        for i in range(12):
            a = (i + frame * 0.5) * math.tau / 12
            pollen = (right * math.cos(a) - up * math.sin(a)) * 0.19 + axle * 0.12
            ball("trunk" if old else "straw", *pollen, 0.041, detail=2)


def facing(x, y, towards=0):
    """Plane of the animal's expression. The third coordinate brings a feature forward."""
    return at(x, y * 0.5 + towards * math.cos(ELEVATION), -y * math.cos(ELEVATION) + towards * 0.5) / PX


def feather(material, start, end, width):
    along = end - start
    side = facing(0, 0, 1).cross(along).normalized() * width / PX
    lift = facing(0, 0, width * 0.43)
    outline = [start, start + along * 0.42 + side, start + along * 0.76 + side * 0.83,
               end, start + along * 0.71 - side, start + along * 0.31 - side * 0.81]
    center = start + along * 0.54
    solid(material, outline + [center + lift, center - lift],
          [(i, (i + 1) % 6, 6) for i in range(6)] + [((i + 1) % 6, i, 7) for i in range(6)])
    if DETAIL:
        branch("ash", [start, center + lift, end], [0.013, 0.014, 0.002])


def claws(foot, reach):
    for i in (-1, 0, 1):
        tip = foot + facing(i * 2.9, reach - abs(i), 1)
        branch("straw", [foot, tip, tip + facing(-1.35, 1.86)], [0.052, 0.042, 0.008])


def crow_face(center, dead=False):
    def p(x, y, z):
        return center + facing(x, y, z)
    ball("ash", *center, 7.7 / PX, 0.95)
    if not dead:
        for i in (0, 1):
            feather("ash", p(-2, -4, 0), p(i * 3 + 1, -10 + i, 0), 2)
    # Two hooked mandibles and the bright red gape between them.
    for skin, contour, depth in (
        ("ash", [(-4, 0), (-9, -0.2), (-13, 3), (-10, 7), (-4, 6)], 6),
        ("berry", [(-5.1, 0.8), (-11, 3.5), (-8, 5.7), (-5.5, 5.6)], 7),
        ("iron", [(-4.6, 0), (-8, -1), (-13, 3.2), (-12.5, 5), (-10.5, 3), (-5, 2)], 7.6),
    ):
        rows = [[p(x, y, z) for x, y in contour] for z in (2, depth)]
        rings(skin, rows)
    if dead:
        for s in (-1, 1):
            stick("linen", p(-3, -1.1 + s * 1.4, 7.8), p(0, -1.1 - s * 1.4, 7.8), 0.032)
        return
    ball("dark", *p(-1.6, -1, 6.2), 3.73 / PX)
    ball("gold", *p(-1.6, -1, 8.1), 2.98 / PX)
    ball("ash", *p(-2.3, -0.5, 10.8), 1.62 / PX)
    ball("white", *p(-2.75, -0.68, 12.4), 0.77 / PX)
    stick("ash", p(-5, -1.6, 11.1), p(2, -4.9, 11.1), 0.064, 0.042)


def crow(frame):
    # Left wing is far, right wing is near. The wrist leads the fanned tips.
    dive = frame == 4
    wrist, fan = (
        ((10, -8), [(21, -14), (18, -19), (14, -21), (9, -21), (5, -17)]),
        ((11, -3), [(23, 2), (23, -3), (21, -8), (18, -12), (14, -13)]),
        ((10, 5), [(20, 6), (20, 11), (18, 15), (14, 17), (10, 14)]),
        ((10, -2), [(22, -3), (22, 2), (20, 6), (17, 9), (13, 8)]),
        ((9, -8), [(15, -15), (14, -20), (11, -25), (7, -23), (4, -18)]),
    )[frame]
    for s in (-1, 1):
        def wing(x, y, z):
            return facing(s * x * 0.94 - min(y, 0) * 0.29, y + s * x * 0.22, s * 5 + z)
        arm, joint = wing(1, -2, 0), wing(*wrist, 0)
        stick("ash", arm, joint, 0.167, 0.2)
        for i, (x, y) in enumerate(fan):
            start = joint.lerp(arm, abs(i - 2) * 0.14)
            feather("ash", start, wing(x, y, i * 0.72), 2.43)
        for i, (x, y) in enumerate(fan[::2]):
            end = wing(x, y, 3.3).lerp(joint, 0.56)
            feather("storm", arm + facing(0, 0, 2), end, 2.75)
    for i in (-1, 0, 1):
        feather("ash", facing(2, -2, -3), facing(14 + i * 2, -11 + i * 3, -4), 2.84)
    ball("ash", *facing(2, -1), 9.25 / PX, 0.85)
    ball("storm", *facing(1.5, 3, 3), 6.3 / PX, 0.79)
    for s in (-1, 1):
        if dive:
            foot = facing(-1 + s * 5, 14, 5)
            stick("straw", facing(2 + s * 3, 3, 1), foot, 0.072, 0.051)
            claws(foot, 3.9)
        else:
            stick("straw", facing(2 + s * 2, 6, 0), facing(4 + s * 2, 8, 0), 0.052, 0.04)
    crow_face(facing(-6, 4 if dive else 1, 7))


def crow_dead():
    for x, d, r in ((-8, 5, 4), (-14, 7, 1.3), (-6, 8, 1.6)):
        ball("berry", *point(x, d, 0.15), r / PX, 0.083)
    for i in (-1, 0, 1):
        feather("ash", point(3, 0, 4), point(18 - abs(i), i * 4, 2 + i), 2.4)
    ball("ash", *point(1, 0, 5.6), 9.1 / PX, 0.77)
    ball("storm", *point(2, 1, 9.7), 6.6 / PX, 0.79)
    for s in (-1, 1):
        ankle = point(3 + s * 4, -1, 16)
        stick("straw", point(2 + s * 3, 0, 10), ankle, 0.056)
        claws(ankle, -3)
        feather("storm", point(11 * s, s * 10, 0.9), point(19 * s, 12 * s - 3, 0.2), 1.84)
    crow_face(point(-8, 0, 5.9), True)


def golden_fruit():
    for s in (-1, 1):
        ball("gold", *facing(s * 1.27, 0, 0), 2.84 / PX, 1.14)
    stick("trunk", facing(0, -1, 2), facing(-1, -5, 1), 0.031)
    leaf("moss", facing(0, -3, 1), facing(4, -5.2, 1), 0.082)
    ball("window", *facing(-1.8, -1.2, 2.65), 0.066)


def serpent(tongue):
    # An S looped over a bough. (0,0) is the branch, not the head.
    path = [(-5, 4), (-4, 0), (0, -1), (3, 1), (3, 4), (-2, 7), (-3, 10), (-1, 12), (2, 13)]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        p, q = facing(*a), facing(*b)
        r = min(2.15, 0.64 + i * 0.54) / PX
        stick("leaf", p, q, r, r + 0.009)
        ball("leaf", *q, r + 0.008)
        if i in (2, 4, 6):
            stick("gold", p.lerp(q, 0.17), p.lerp(q, 0.55), r + 0.013)
    ball("gold", *facing(1.2, 16, 1.9), 0.196, 0.66)
    ball("leaf", *facing(1.6, 14.3, 2.1), 0.244, 0.76)
    for x in (-1.8, 3.5):
        ball("window", *facing(x, 13.7, 6.9), 0.09)
        stick("ash", facing(x - 0.2, 12.6, 9), facing(x - 0.2, 14.9, 9), 0.036)
    stick("pine", facing(-1.8, 16, 7), facing(2, 16, 7), 0.024)
    if tongue:
        start, tip = facing(0, 16.7, 7), facing(-0.9, 21, 7)
        stick("flower", start, tip, 0.035)
        for s in (-1, 1):
            stick("flower", tip, tip + facing(s * 1.7, 1.85), 0.033, 0.007)


def husk():
    def shell(r, h, edge=False):
        return [p + point(0, 0, (i % 3) * 1.52 if edge else 0)
                for i, p in enumerate(circle(13, r / PX, h / PZ))]
    rings("ash", [shell(4.5, 0), shell(6, 3), shell(6, 3.6, True),
                  shell(4.8, 3.6, True), shell(4.1, 1.9)])
    rings("dark", [shell(4.25, 3.75), shell(4.55, 4.05)])
    for i in range(3):
        ball("ash", *point(6 + i * 1.3, (-1) ** i * 3, 0.33), 0.054 - 0.009 * i, detail=1)
    stem("trunk", [(-4, -2, 4, 0.44), (-5, -1, 9, 0.5), (-7, 0, 8, 0.33)])


# name: (build, width, height, ground) where ground is the row of the point that stands on the tile.
THINGS = {
    **{f"house{i}": (lambda i=i: house(i), 72, 64, 50) for i in range(3)},
    **{f"oak{i}": (lambda i=i: tree(i + 1, (0.95, 1.15, 0.8)[i]), 48, 56, 46) for i in range(3)},
    **{f"pine{i}": (lambda i=i: pine(i), 40, 56, 46) for i in range(3)},
    **{f"bramble{i}": (lambda i=i: bramble(i), 40, 32, 22) for i in range(3)},
    **{f"thorn{i}": (lambda i=i: thorn(i), 56, 56, 46) for i in range(3)},
    **{f"rock{i}": (lambda i=i: rock(i), 40, 32, 20) for i in range(3)},
    **{f"flower{i}": (lambda i=i: flowers(i), 32, 32, 20) for i in range(3)},
    **{f"grass{i}": (lambda i=i: grass(i), 32, 32, 20) for i in range(2)},
    **{f"reed{i}": (lambda i=i: reed(i), 32, 40, 30) for i in range(2)},
    "apple": (apple, 96, 96, 78),
    "orchard": (lambda: apple(0.62), 64, 56, 46),
    "sprout": (sprout, 32, 32, 20),
    "floorBack": (floor_back, 64, 48, 34),
    "floorFront": (floor_front, 48, 48, 34),
    "cap": (cap, 56, 64, 44),
    "stoneBack": (stone_back, 64, 56, 42),
    "stoneFront": (stone_front, 48, 56, 42),
    "bridgeX": (lambda: bridge("x"), 48, 48, 30),
    "bridgeY": (lambda: bridge("y"), 48, 48, 30),
    "gate": (gate, 56, 64, 52),
    "cloud": (lambda: cloud("cloud", 1.0), 96, 64, 38),
    "rain": (lambda: cloud("rain", 1.0), 96, 64, 38),
    "storm": (lambda: cloud("storm", 1.75), 160, 96, 58),
}

# Pack additions below the original sheet so its coordinates stay valid.
EXTRA = {
    "lantern": (lantern, 56, 56, 43),
    "nest": (nest, 56, 44, 28),
    "dew": (dew, 64, 64, 48),
    "cairn": (cairn, 48, 48, 33),
    "pantry": (pile, 48, 36, 24),
    "leaves": (leaves, 48, 40, 27),
    "stump": (stump, 40, 36, 23),
    "log": (log, 48, 40, 26),
    "sunstone": (sunstone, 48, 40, 27),
    **{f"mushroom{i}": (lambda i=i: mushrooms(i), 40, 36, 25) for i in range(2)},
    **{f"glow{i}": (lambda i=i: mushrooms(i, True), 48, 42, 30) for i in range(2)},
    **{f"ruin{i}": (lambda i=i: ruin(i), 64, 64, 48) for i in range(3)},
    "mill": (mill, 96, 104, 82),
    **{f"blades{i}": (lambda i=i: blades(i), 80, 80, 40) for i in range(4)},
    "boat": (boat, 64, 48, 30),
    **{f"lily{i}": (lambda i=i: lily(i), 40, 32, 18) for i in range(2)},
    **{f"duck{i}": (lambda i=i: duck(i), 24, 24, 15) for i in range(2)},
    **{f"isle{i}": (lambda i=i: isle(i), 112, 128, 55) for i in range(3)},
    "drop": (drop, 20, 20, 13),
    **{f"bloom{i}": (lambda i=i: bloom(i), 48, 36, 23) for i in range(2)},
    **{f"house{i}": (lambda i=i: house(i), 72, 72, 56) for i in (3, 4)},
    "oak3": (lambda: tree(4, 1.075, blossom=True), 48, 56, 46),
}
REPAIRS = {
    "millOld": (lambda: mill(old=True), 96, 104, 82),
    "bladesOld": (lambda: blades(0, old=True), 80, 80, 40),
    "boatOld": (lambda: boat(wreck=True), 64, 48, 30),
    **{f"ship{i}": (lambda i=i: ship(i), 64, 80, 62) for i in range(2)},
    "jetty": (jetty, 56, 48, 32),
    "compost": (compost, 32, 32, 21),
    "larder": (larder, 64, 56, 44),
    "larderFull": (lambda: larder(True), 64, 56, 44),
    "shrine": (shrine, 64, 48, 32),
    "shrineFull": (lambda: shrine(True), 64, 48, 32),
}
POWERS = {
    "boulder": (boulder, 56, 48, 35),
    "rubble": (rubble, 48, 36, 24),
    **{f"flame{i}": (lambda i=i: blaze(i), 40, 40, 32) for i in range(4)},
    **{f"spark{i}": (lambda i=i: blaze(1 + 2 * i, True), 24, 24, 18) for i in range(2)},
    "charred": (charred, 40, 36, 25),
}
GARDEN = {
    **{f"crow{i}": (lambda i=i: crow(i), 64, 80, 44) for i in range(4)},
    "crowDive": (lambda: crow(4), 64, 80, 44),
    "crowDead": (crow_dead, 64, 48, 30),
    "fruit": (golden_fruit, 24, 24, 12),
    **{f"serpent{i}": (lambda i=i: serpent(i), 28, 40, 9) for i in range(2)},
    "husk": (husk, 32, 32, 18),
}
PARTS = {}
for part, additions in enumerate((EXTRA, REPAIRS, POWERS, GARDEN), 1):
    THINGS.update(additions)
    PARTS.update(dict.fromkeys(additions, part))


def gpu():
    cycles = bpy.context.preferences.addons.get("cycles")
    if not cycles:
        return False
    prefs = cycles.preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        devices = prefs.get_devices_for_type(backend)
        for device in devices:
            device.use = device.type == backend and device.meets_driver_requirement
        for device in devices:
            if device.use:
                print("Cycles:", backend, device.name, flush=True)
                return True
    return False


def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    if gpu():
        s.render.engine = "CYCLES"
        s.cycles.device = "GPU"
        s.cycles.seed = 17
        s.cycles.use_adaptive_sampling = False
        s.cycles.use_denoising = False
        s.cycles.max_bounces = 3
        s.cycles.diffuse_bounces = 3
        s.render.use_persistent_data = True
    else:
        s.render.engine = "BLENDER_EEVEE"
        print("Using EEVEE", flush=True)
    s.render.dither_intensity = 0
    s.render.film_transparent = True
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.render.image_settings.color_depth = "8"
    s.view_settings.look = "None"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.24
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    s.world = world
    for direction, energy in ((KEY, 2.65), ((-0.25, -1, -0.45), 0.72)):
        light = bpy.data.lights.new("Sun", "SUN")
        light.energy, light.angle = energy, math.radians(10)
        sun = bpy.data.objects.new("Sun", light)
        sun.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
        s.collection.objects.link(sun)
    return s


def camera(s, width, height, ground):
    data = bpy.data.cameras.new("Cam")
    data.type, data.sensor_fit, data.ortho_scale, data.clip_end = "ORTHO", "HORIZONTAL", width / PX, 100
    cam = bpy.data.objects.new("Cam", data)
    s.collection.objects.link(cam)
    look = Vector((-math.cos(ELEVATION), math.cos(ELEVATION), -math.sqrt(2) * math.sin(ELEVATION))).normalized()
    target = Vector((0, 0, (ground - height / 2) / PZ))
    cam.matrix_world = Matrix.Translation(target - look * 30) @ look.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    s.camera = cam
    s.render.resolution_x, s.render.resolution_y = width * SCALE * DENSITY, height * SCALE * DENSITY


def material(kind, value):
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfDiffuse" if kind == "light" else "ShaderNodeEmission")
    shader.inputs["Color"].default_value = (value, value, value, 1)
    if kind == "normal":
        view = nodes.new("ShaderNodeVectorTransform")
        view.vector_type, view.convert_from, view.convert_to = "NORMAL", "WORLD", "CAMERA"
        links.new(nodes.new("ShaderNodeNewGeometry").outputs["Normal"], view.inputs[0])
        encode = nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        encode.inputs[1].default_value = encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        links.new(view.outputs[0], encode.inputs[0])
        links.new(encode.outputs[0], shader.inputs["Color"])
    links.new(shader.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
    return mat


def render(s, name, kind, samples):
    if s.render.engine == "CYCLES":
        s.cycles.samples = samples
    else:
        s.eevee.taa_render_samples = min(samples, 16)
    s.view_settings.view_transform = "Standard" if kind == "light" else "Raw"
    s.render.filter_size = 1.0 if kind == "light" else 0.01
    s.render.filepath = str(OUT / f"{name}.{kind}.png")
    bpy.ops.render.render(write_still=True)


def shadow(s, name):
    # Rasterize the sun's projection of the entire model onto z=0. Compress
    # height, not the footprint, to keep the shadow local even for tall trees.
    if name == "floorBack":
        floor_front()
        first_floor = set(s.objects)
        cap()
        for o in set(s.objects) - first_floor:
            o.location.z += FLOOR
    elif name == "stoneBack":
        stone_front()
    s.view_layers[0].update()
    length = {"apple": 0.28, "floorBack": 0.34, "mill": 0.31, "millOld": 0.31}.get(name, 0.56)
    project = Matrix.Identity(4)
    project[0][2], project[1][2] = KEY.x * length / -KEY.z, KEY.y * length / -KEY.z
    project[2][2] = 0
    white = material("id", 1)
    for o in s.objects:
        if o.type == "MESH":
            o.modifiers.clear()
            o.data.transform(project @ o.matrix_world)
            o.matrix_world = Matrix.Identity(4)
            o.data.materials.clear()
            o.data.materials.append(white)
    render(s, name, "shade", 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = set(sys.argv[sys.argv.index("--") + 2 :]) or set(THINGS)
    if chosen - THINGS.keys():
        raise ValueError(f"Unknown sprites: {chosen - THINGS.keys()}")
    s = scene()
    plain = material("light", 0.63)
    normals = material("normal", 0)
    ids = {m: material("id", (i + 1) / 32) for i, m in enumerate(MATERIALS)}
    for name, (build, width, height, ground) in THINGS.items():
        if name in GARDEN:
            casts = name in ("crowDead", "husk")
        else:
            casts = name not in ("drop", "boatOld", "larderFull", "shrineFull") and not name.startswith(
                ("cloud", "rain", "storm", "cap", "floorFront", "stoneFront", "bridge", "blades", "isle",
                 "ship", "flame", "spark")
            )
        passes = ["txt", "light.png", "id.png", "normal.png"] + (["shade.png"] if casts else [])
        if name not in chosen and all((OUT / f"{name}.{ext}").is_file() for ext in passes):
            continue
        build()
        camera(s, width, height, ground)
        things = [o for o in s.objects if o.type == "MESH"]
        for o in things:
            o.data.materials.append(plain)
        if casts and s.render.engine == "CYCLES":
            ground_plane = box("soil", 0, 0, -0.1, 8, 8, 0.099)
            ground_plane.visible_camera = False
            ground_plane.data.materials.append(material("light", 0.36))
        render(s, name, "light", 48)
        for o in things:
            o.data.materials[0] = ids[o["material"]]
        render(s, name, "id", 1)
        for o in things:
            o.data.materials[0] = normals
        render(s, name, "normal", 1)
        if casts:
            if s.render.engine == "CYCLES":
                bpy.data.objects.remove(ground_plane, do_unlink=True)
            shadow(s, name)
        (OUT / f"{name}.txt").write_text(f"{width * DENSITY} {height * DENSITY} {ground * DENSITY} {int(casts)}")
        for o in list(s.objects):
            if o.type != "LIGHT":
                bpy.data.objects.remove(o, do_unlink=True)
    (OUT / "layout").write_text("".join(f"{PARTS.get(name, 0)} {name}\n" for name in THINGS))


main()
