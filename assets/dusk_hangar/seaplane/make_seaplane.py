"""Builds bush_seaplane.gltf, two plainer versions for far away (-lod1, -lod2), seaplane.json and the textures (CC0 1.0). Two steps, from this folder:

    blender -b --factory-startup -P make_seaplane.py     # mesh
    python3 make_seaplane.py                             # textures (Pillow, numpy) and materials

A six-seat bush plane on floats, an invented aircraft a little smaller than the DHC-2 and not connected with any manufacturer. Sizes that a person meets are real ones: door 1.3 m high,
seat 0.45 m wide, head room for 1.75 m on the float deck. Metres, nose toward -y, z up, z = 0 at the keel of the floats.

Whatever moves is a node of its own with its origin on the hinge. Node extras: move = {kind, axis, angle} turns by angle (rad) x k about
the axis, k = 1 being trailing edge down (flap, aileron, elevator) or to the right (rudders); spin = {axis, rpm} for the propeller.
seaplane.json lists the same with sizes, lights, the waterline and simple shapes for collisions. -lod2 has the propeller only.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPAN, CHORD, WING_LE, WING_Z, DIHEDRAL = 12.6, 1.55, -1.15, 2.90, 0.026
AXIS = 1.80  # height of the engine axis
NOSE = 0.22  # the engine, drawn with its lip at y = -3.55, sits this much further back
# Windows and doors in the side view (y0, y1, z0, z1, corner radius)
WINDOWS = [(-1.14, -0.42, 2.03, 2.68, 0.07), (-0.24, 0.50, 2.03, 2.67, 0.07), (0.70, 1.12, 2.16, 2.60, 0.10)]
QUARTER = [(-1.80, 2.36), (-1.27, 2.36), (-1.27, 2.72), (-1.36, 2.72)]
DOORS = [(-1.24, -0.34, 1.40, 2.75, 0.10), (-0.32, 0.60, 1.40, 2.74, 0.10)]
# Texture: 2048 px, PX px per metre; the side views start at Y0
SIZE, PX, Y0 = 2048, 232.0, -3.70
ROWS = {"right": 0, "left": 664, "wing": 1328, "float": 1692, "flat": 1896}
SIDE_TOP = 3.92
DRAFT = 0.375  # waterline above the keel, below the centre of gravity, at 1.5 t in fresh water
TRIM = 0.8    # nose up when at rest on the water, degrees
STEP = -0.37   # y of the step: 10.7 degrees behind the vertical through the centre of gravity (NACA TN 716 tested 7 to 17)
CG = -0.70    # y of the centre of gravity
FLAP, AILERON, HINGE = (0.62, 3.40), (3.40, 5.74), WING_LE + CHORD - 0.36
RUDDER_Z, ELEVATOR_X, ELEVATOR_Y = (2.50, 3.60), (0.20, 1.98), 4.04
FLAT = ["white", "red", "navy", "gold", "metal", "black"]


def side_uv(y, z, left):
    u = (y - Y0) * PX
    if left:
        u = SIZE - u
    return u / SIZE, (ROWS["left" if left else "right"] + (SIDE_TOP - z) * PX) / SIZE


def pchip(x, y, q):
    """Monotone cubic through (x, y)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1)
    t = (q - x[i]) / h[i]
    return (2 * t**3 - 3 * t**2 + 1) * y[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i] + (3 * t**2 - 2 * t**3) * y[i + 1] + (t**3 - t**2) * h[i] * m[i + 1]


# Fuselage: y, half width, bottom, top, squareness (2 = ellipse)
BODY = np.array([
    (-2.40, 0.560, 1.250, 2.350, 2.2), (-2.33, 0.588, 1.218, 2.388, 2.25), (-2.20, 0.603, 1.207, 2.402, 2.4), (-2.02, 0.612, 1.203, 2.405, 2.7), (-1.97, 0.614, 1.202, 2.420, 2.8),
    (-1.30, 0.625, 1.200, 2.835, 3.8), (-1.18, 0.625, 1.200, 2.862, 4.0), (0.00, 0.625, 1.200, 2.880, 4.0), (0.90, 0.610, 1.212, 2.845, 3.8),
    (1.40, 0.570, 1.245, 2.780, 3.6), (2.20, 0.440, 1.345, 2.640, 3.2), (3.10, 0.285, 1.500, 2.480, 2.8), (3.90, 0.145, 1.690, 2.350, 2.4), (4.22, 0.060, 1.800, 2.300, 2.0)])


def body_ring(y, n=56, inset=0.0):
    w, zb, zt, k = (pchip(BODY[:, 0], BODY[:, i], y) for i in range(1, 5))
    w, zb, zt = w - inset, zb + inset, zt - inset
    a = np.arange(n) / n * 2 * np.pi + np.pi / 2
    c, s = np.cos(a), np.sin(a)
    return [(w * np.sign(q) * abs(q) ** (2 / k) if abs(q) > 1e-9 else 0.0, y, (zb + zt) / 2 + (zt - zb) / 2 * np.sign(r) * abs(r) ** (2 / k) if abs(r) > 1e-9 else (zb + zt) / 2)
            for q, r in zip(c, s)]


def airfoil(chord, thick, camber=0.02, n=14):
    """Closed section, trailing edge first, over the top: (along the chord, up)"""
    t = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    h = 5 * thick * (0.2969 * np.sqrt(t) - 0.126 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1036 * t**4)
    c = np.where(t < 0.4, camber / 0.16 * (0.8 * t - t**2), camber / 0.36 * (0.2 + 0.8 * t - t**2))
    up = [(x, y) for x, y in zip(t, c + h)][::-1]
    return [(x * chord, y * chord) for x, y in up + [(x, y) for x, y in zip(t, c - h)][1:-1]]


# Fin and rudder: height, leading edge, trailing edge
FIN = [(1.78, 4.17, 4.36), (1.87, 4.10, 4.45), (2.25, 3.90, 4.50), (2.38, 3.20, 4.51), (2.50, 2.75, 4.52), (2.58, 3.08, 4.535), (2.72, 3.36, 4.55), (2.95, 3.54, 4.56), (3.25, 3.67, 4.55), (3.48, 3.79, 4.51),
       (3.63, 3.91, 4.44), (3.71, 4.02, 4.36), (3.75, 4.12, 4.27)]


def rudder_y(z):
    return 4.02 + (z - 1.70) * 0.039


def unit(*v):
    return [round(float(q), 5) for q in np.array(v) / np.linalg.norm(v)]


def moving():
    """Node name -> hinge point and what it does"""
    m = {"prop": {"pivot": (0, -3.63 + NOSE, AXIS), "spin": {"axis": unit(0, -1, 0), "rpm": 2000}, "radius": 1.18}}
    for s, side in ((1, "L"), (-1, "R")):
        for name, (a, b), low, angle in (("flap", FLAP, 0.045, 0.61), ("aileron", AILERON, 0.0, 0.35)):
            x = (a + b) / 2
            m[f"{name}_{side}"] = {"pivot": (s * x, HINGE, WING_Z + x * DIHEDRAL + 0.04 - low), "move": {"kind": name, "axis": unit(-1, 0, -s * DIHEDRAL), "angle": angle}}
        m[f"elevator_{side}"] = {"pivot": (s * sum(ELEVATOR_X) / 2, ELEVATOR_Y, 2.36), "move": {"kind": "elevator", "axis": unit(-1, 0, 0), "angle": 0.38}}
        m[f"water_rudder_{side}"] = {"pivot": (s * 1.27, 3.05, 0.60), "move": {"kind": "rudder", "axis": unit(0, 0, 1), "angle": 0.44}}
    z = sum(RUDDER_Z) / 2
    m["rudder"] = {"pivot": (0, rudder_y(z), z), "move": {"kind": "rudder", "axis": unit(0, 0.039, 1), "angle": 0.44}}
    return m


def build(LOD=0):
    import bpy
    from mathutils import Matrix, Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    mats = {}

    def mat(name):
        if name not in mats:
            mats[name] = bpy.data.materials.new(name)
        return mats[name]

    parts = []  # (object, uv kind, smoothing angle, node)
    node = ["body"]

    def few(n):
        return n if LOD == 0 else max(6, n // 2) if LOD == 1 else max(4, n // 4)

    def add(verts, faces, material, uv="flat:white", smooth=35.0, keep=True):
        me = bpy.data.meshes.new("m")
        me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
        me.validate()
        ob = bpy.data.objects.new("o", me)
        scene.collection.objects.link(ob)
        me.materials.append(mat(material))
        if keep:
            parts.append([ob, uv, smooth, node[0]])
        return ob

    def loft(rings, material, uv="flat:white", caps=True, smooth=35.0, keep=True, flip=False):
        n = len(rings[0])
        v = [p for r in rings for p in r]
        f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(rings) - 1) for j in range(n)]
        if caps:
            f += [tuple(range(n))[::-1], tuple((len(rings) - 1) * n + j for j in range(n))]
        if flip:
            f = [q[::-1] for q in f]
        return add(v, f, material, uv, smooth, keep)

    def turned(profile, material, uv="flat:white", n=40, smooth=35.0, z=AXIS):
        """Surface around the engine axis from (y, radius)"""
        return loft([[(r * np.cos(a), y, z + r * np.sin(a)) for a in np.arange(few(n)) / few(n) * 2 * np.pi] for y, r in profile], material, uv, False, smooth, flip=False)

    def rod(a, b, r, material, uv="flat:white", flat=1.0, n=10, r2=None):
        """Tube from a to b; flat < 1: thinner across the wind (its long side lies along y)"""
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        ref = Vector((0, 1, 0)) if abs(d.y) < 0.9 else Vector((0, 0, 1))
        e = (ref - d * ref.dot(d)).normalized()
        g = d.cross(e)
        r2 = r if r2 is None else r2
        n = few(n)
        return loft([[p + e * (np.cos(t) * q) + g * (np.sin(t) * q * flat) for t in np.arange(n) / n * 2 * np.pi] for p, q in ((a, r), (b, r2))], material, uv, True, 50.0)

    def box(c, s, material, uv="flat:white", bevel=0.0, rot=None):
        x, y, z = (q / 2 for q in s)
        v = [Vector(p) for p in ((-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z))]
        if rot:
            m = Matrix.Rotation(rot[1], 3, rot[0])
            v = [m @ p for p in v]
        ob = add([p + Vector(c) for p in v], [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], material, uv)
        if bevel and LOD == 0:
            b = ob.modifiers.new("b", "BEVEL")
            b.width, b.segments = bevel, 2
        return ob

    def ball(c, r, material, scale=(1, 1, 1), uv="flat:white"):
        n, k = few(14), (8, 5, 4)[LOD]
        rings = [[(c[0] + scale[0] * r * np.sin(p) * np.cos(a), c[1] + scale[1] * r * np.sin(p) * np.sin(a), c[2] - scale[2] * r * np.cos(p)) for a in np.arange(n) / n * 2 * np.pi]
                 for p in np.linspace(0.12, np.pi - 0.12, k)]
        return loft(rings, material, uv, True, 60.0)

    def rounded(y0, y1, z0, z1, r, k=5):
        out = []
        for cy, cz, a0 in ((y1 - r, z1 - r, 0), (y0 + r, z1 - r, 90), (y0 + r, z0 + r, 180), (y1 - r, z0 + r, 270)):
            out += [(cy + r * np.cos(np.radians(a0 + 90 * i / k)), cz + r * np.sin(np.radians(a0 + 90 * i / k))) for i in range(k + 1)]
        return out

    def cut(ob, cutters, operation="DIFFERENCE"):
        import bmesh
        for c in cutters:
            # Consistent outward faces whatever way round the outline runs
            bm = bmesh.new()
            bm.from_mesh(c.data)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(c.data)
            bm.free()
            b = ob.modifiers.new("c", "BOOLEAN")
            b.operation, b.object, b.solver, b.material_mode = operation, c, "EXACT", "TRANSFER"

    def block(outline, x0, x1):
        """Solid between x0 and x1 from an outline in (y, z)"""
        cutters.append(loft([[(x, y, z) for y, z in outline] for x in sorted((x0, x1))], "airframe", keep=False))
        return cutters[-1]

    def surface(name, make, outline, x0, x1, gap=0.007):
        """Cut a moving surface out of the shape that make() lofts: returns the block to take away from the fixed part"""
        node[0] = name
        cut(make(), [block(outline(gap), x0 + gap / 2, x1 - gap / 2)], "INTERSECT")
        node[0] = "body"
        return block(outline(0.0), x0, x1)

    # ---- Fuselage: a shell with real window openings, from far away only painted ones
    ys = np.unique(np.concatenate([[-2.40, -2.36, -2.33, -2.27, -2.20, -2.11, -2.02, -1.97], np.linspace(-1.80, -1.30, 4), [-1.18], np.linspace(-0.6, 0.9, 4), np.linspace(1.15, 4.22, 16)]))
    if LOD:
        ys = ([-2.40, -2.33, -2.20, -1.97, -1.62, -1.30, -1.18, 0.0, 0.9, 1.4, 2.2, 3.1, 3.9, 4.22], [-2.40, -1.97, -1.24, 0.9, 2.2, 4.22])[LOD - 1]
    body = loft([body_ring(y, (56, 28, 12)[LOD]) for y in ys], "airframe", "side", True, 40.0, flip=True)
    body.data.materials.append(mat("cabin" if LOD == 0 else "window"))
    if LOD:
        for f in body.data.polygons:
            f.material_index = int(-1.97 < f.center.y < -1.2 and f.center.z > 2.42 and f.normal.y < -0.25)
    else:
        sol = body.modifiers.new("s", "SOLIDIFY")
        sol.thickness, sol.offset, sol.material_offset = 0.028, -1, 1
    cutters = []
    if LOD == 0:
        for prof in [rounded(*w) for w in WINDOWS] + [QUARTER]:
            for s in (-1, 1):
                cutters.append(loft([[(x, y, z) for y, z in prof] for x in sorted((s * 0.30, s * 0.80))], "seal", keep=False))
        for s in (-1, 1):  # windscreen, two panes
            prof = [(s * 0.028, 2.445), (s * 0.50, 2.445), (s * 0.47, 2.66), (s * 0.40, 2.765), (s * 0.028, 2.785)]
            cutters.append(loft([[(x, y, z) for x, z in prof] for y in (-2.30, -1.22)], "seal", keep=False))
        cut(body, cutters)
        # Panes: one skin just under the shell, seen only in the openings
        loft([body_ring(y, inset=0.012) for y in ys if -2.03 < y < 1.3], "glass", caps=False, flip=True)

        box((0, -0.45, 1.41), (0.94, 2.86, 0.04), "cabin")
        loft([body_ring(y, inset=0.03) for y in (1.225, 1.255)], "cabin")
        box((0, -1.73, 2.11), (0.92, 0.22, 0.40), "dark", bevel=0.03)
        for x in (-0.28, 0.28):
            for y, col in ((-0.72, "leather"), (0.28, "leather")):
                box((x, y, 1.74), (0.45, 0.46, 0.13), col, bevel=0.04)
                box((x, y + 0.24, 2.05), (0.43, 0.11, 0.58), col, bevel=0.04, rot=("X", -0.14))
                box((x, y + 0.30, 2.42), (0.24, 0.08, 0.15), col, bevel=0.03)
                box((x, y, 1.52), (0.34, 0.34, 0.32), "dark")
            rod((x, -1.70, 2.10), (x, -1.42, 2.12), 0.015, "dark")
            rod((x - 0.15, -1.41, 2.18), (x + 0.15, -1.41, 2.18), 0.016, "dark")
            rod((x, -1.41, 2.10), (x, -1.41, 2.18), 0.016, "dark")

    # ---- Engine, cowling, propeller
    first = len(parts)
    outer = [(-3.555, 0.440), (-3.556, 0.462), (-3.540, 0.488), (-3.505, 0.514), (-3.450, 0.538), (-3.370, 0.560), (-3.260, 0.579), (-3.120, 0.593), (-2.960, 0.602), (-2.790, 0.606), (-2.62, 0.604)]
    lining = [(-2.62, 0.588), (-3.00, 0.584), (-3.30, 0.556), (-3.42, 0.490), (-3.47, 0.432), (-3.52, 0.424)]
    if LOD:
        outer, lining = [outer[i] for i in ((1, 3, 5, 7, 10), (1, 4, 10))[LOD - 1]], [lining[0], lining[3]] if LOD == 1 else [(-2.62, 0.5), (-3.40, 0.45)]
    seg = (56, 28, 12)[LOD]
    rings = []
    for y, q in outer + lining + outer[:1]:  # round in front, on its way to the squarer cabin behind
        k = 2 + 0.25 * np.clip((y + 3.4) / 0.8, 0, 1)
        rings.append([(q * np.sign(np.cos(a)) * abs(np.cos(a)) ** (2 / k), y, AXIS + q * np.sign(np.sin(a)) * abs(np.sin(a)) ** (2 / k)) for a in np.arange(seg) / seg * 2 * np.pi])
    cowl = loft(rings, "airframe", "side", False, 40.0)
    cowl.data.materials.append(mat("dark"))
    for f in cowl.data.polygons:  # the inside is dark
        f.material_index = int(len(outer) <= f.index // seg + 1 < len(outer) + len(lining) - 1)
    # Cooling flaps, a little open, on both sides below the middle
    for s in (-1, 1) if LOD == 0 else ():
        for k in range(4):
            a0 = np.radians(-62 + 21 * k)
            ring = lambda q, y: [(s * q * np.cos(a), y, AXIS + q * np.sin(a)) for a in np.linspace(a0, a0 + np.radians(19.5), 5)]
            loft([ring(0.609, -2.80) + ring(0.603, -2.80)[::-1], ring(0.652, -2.59) + ring(0.645, -2.59)[::-1]], "airframe", "side", True, 30.0)
    # Nine-cylinder radial engine. The baffle right behind the cylinders closes the view into the cowling
    turned([(-3.035, 0.02), (-3.035, 0.574)], "dark")
    turned([(-3.50, 0.02), (-3.50, 0.085), (-3.47, 0.105), (-3.40, 0.120), (-3.33, 0.150), (-3.30, 0.185), (-3.27, 0.200), (-3.27, 0.215), (-3.245, 0.215), (-3.245, 0.200), (-3.03, 0.200)], "case", n=36)
    for k in range(18 if LOD == 0 else 0):  # flange bolts
        a = k * 2 * np.pi / 18
        rod((0.19 * np.cos(a), -3.285, AXIS + 0.19 * np.sin(a)), (0.19 * np.cos(a), -3.262, AXIS + 0.19 * np.sin(a)), 0.009, "metal", n=6)
    # Ignition ring with a lead to each cylinder
    if LOD == 0:
        loft([[((0.232 + 0.012 * np.cos(q)) * np.cos(a), -3.262 + 0.012 * np.sin(q), AXIS + (0.232 + 0.012 * np.cos(q)) * np.sin(a)) for q in np.arange(8) / 8 * 2 * np.pi] for a in np.linspace(0, 2 * np.pi, 37)], "metal", caps=False)
    for k in range(9 if LOD < 2 else 0):
        a = np.pi / 2 + k * 2 * np.pi / 9
        d, e = np.array((np.cos(a), 0, np.sin(a))), np.array((0, 1.0, 0))
        c, g = np.array((0, -3.14, AXIS)), np.cross(d, e)
        if LOD:
            rod(c + d * 0.19, c + d * 0.50, 0.078, "engine", n=12)
            continue
        prof = [(0.19, 0.060), (0.235, 0.060)]  # barrel, then the head with deeper fins
        for i in range(9):
            q = 0.240 + i * 0.024
            w = 0.074 if i < 5 else 0.086
            prof += [(q, 0.060), (q + 0.003, w), (q + 0.010, w), (q + 0.013, 0.060)]
        prof += [(0.470, 0.074), (0.500, 0.062), (0.505, 0.004)]
        loft([[c + d * q + (e * np.cos(s) + g * np.sin(s)) * w for s in np.arange(16) / 16 * 2 * np.pi] for q, w in prof], "engine", caps=False)
        for s in (-1, 1):
            # Push rod tubes, rocker covers
            rod(c + d * 0.185 - e * 0.115 + g * s * 0.030, c + d * 0.462 - e * 0.085 + g * s * 0.056, 0.0085, "dark", n=8)
            rod(c + d * 0.452 - e * 0.088 + g * s * 0.058, c + d * 0.510 - e * 0.020 + g * s * 0.058, 0.027, "case", n=10)
        rod(c + d * 0.232 - e * 0.122, c + d * 0.400 - e * 0.088, 0.005, "tip", n=6)
        rod(c + d * 0.400 - e * 0.094, c + d * 0.400 - e * 0.060, 0.011, "metal", n=8)
    for s in (-1, 1) if LOD == 0 else ():  # magnetos on the nose case
        rod((s * 0.075, -3.40, AXIS + 0.115), (s * 0.075, -3.29, AXIS + 0.155), 0.036, "case", n=12)
    node[0] = "prop"
    turned([(-3.815, 0.004), (-3.808, 0.030), (-3.785, 0.052), (-3.715, 0.060), (-3.710, 0.078), (-3.555, 0.078), (-3.55, 0.055), (-3.48, 0.055)], "metal", "flat:metal", 24)
    for k in range(3):
        a = np.radians(78 + 120 * k)
        d, e, g = np.array((np.cos(a), 0, np.sin(a))), np.array((0, 1.0, 0)), np.array((-np.sin(a), 0, np.cos(a)))
        hub = np.array((0, -3.63, AXIS))
        if LOD == 0:
            loft([[hub + d * r + (g * np.cos(t) + e * np.sin(t)) * w for t in np.arange(16) / 16 * 2 * np.pi] for r, w in ((0.05, 0.058), (0.115, 0.058), (0.12, 0.066), (0.145, 0.066), (0.15, 0.052), (0.175, 0.046))], "metal")
        for lo, hi, name in ((0.07, 1.04, "dark"), (1.04, 1.18, "tip")):
            rings = []
            for r in np.linspace(lo, hi, (12, 5, 3)[LOD] if name == "dark" else (6, 3, 2)[LOD]):
                ch = float(pchip([0.07, 0.20, 0.45, 0.80, 1.08, 1.15, 1.18], [0.07, 0.09, 0.165, 0.170, 0.130, 0.085, 0.030], np.array([r]))[0])
                th = ch * float(np.interp(r, [0.07, 0.2, 0.45, 1.18], [0.95, 0.55, 0.16, 0.07]))
                tw = np.radians(np.interp(r, [0.07, 0.3, 1.18], [52, 44, 16]))
                rings.append([np.array((0, -3.63, AXIS)) + d * r + (g * np.cos(tw) + e * np.sin(tw)) * (np.cos(t) * ch / 2) + (e * np.cos(tw) - g * np.sin(tw)) * (np.sin(t) * th / 2) for t in np.arange((14, 6, 4)[LOD]) / (14, 6, 4)[LOD] * 2 * np.pi])
            loft(rings, name, smooth=60.0)
    node[0] = "body"
    # Exhaust, oil cooler scoop
    rod((0.36, -2.75, 1.34), (0.42, -2.42, 1.16), 0.055, "dark", n=14)
    rod((0.42, -2.42, 1.16), (0.44, -2.08, 1.09), 0.055, "dark", n=14)
    box((0, -2.75, 1.17), (0.26, 0.46, 0.13), "airframe", "flat:navy", 0.04)

    for ob, *_ in parts[first:]:
        for v in ob.data.vertices:
            v.co.y += NOSE

    # ---- Wing with round tips, struts
    def wing_ring(x):
        tip = max(0.0, (abs(x) - (SPAN / 2 - 0.55)) / 0.55)
        ch = CHORD * (0.34 + 0.66 * np.sqrt(max(0.0, 1 - tip**2.4)))
        le = WING_LE + (CHORD - ch) * 0.42
        z = WING_Z + abs(x) * DIHEDRAL
        return [(x, le + c, z + h) for c, h in airfoil(ch, 0.14 * (1 - 0.45 * tip**2), n=(14, 7, 4)[LOD])]
    half = [0.0, 0.62, 1.6, 2.6, 3.6, 4.7] + [SPAN / 2 - 0.55 * q for q in (1.0, 0.75, 0.5, 0.32, 0.18, 0.08, 0.02, 0.0)]
    if LOD:
        half = [[0.0, 0.62, 3.4], [0.0]][LOD - 1] + [SPAN / 2 - 0.55 * q for q in ((1.0, 0.5, 0.18, 0.0) if LOD == 1 else (1.0, 0.3, 0.0))]
    make = lambda: loft([wing_ring(x) for x in sorted({s * h for h in half for s in (-1, 1)})], "airframe", "wing", smooth=40.0, flip=True)
    if LOD < 2:
        behind = lambda g: [(HINGE + g, 2.6), (3.0, 2.6), (3.0, 3.4), (HINGE + g, 3.4)]
        gone = [surface(f"{name}_{side}", make, behind, *sorted((s * a, s * b))) for s, side in ((1, "L"), (-1, "R")) for name, (a, b) in (("flap", FLAP), ("aileron", AILERON))]
        cut(make(), gone)
    else:
        make()
    for s in (-1, 1):
        top = (s * 2.95, WING_LE + 0.62, WING_Z + 2.95 * DIHEDRAL - 0.05)
        rod((s * 0.55, -0.38, 1.32), top, 0.075, "airframe", "flat:white", 0.42, 14)
        box((s * 2.95, WING_LE + 0.62, top[2] - 0.01), (0.12, 0.34, 0.07), "airframe", "flat:white", 0.025)
        for x in (3.95, 5.35) if LOD == 0 else ():  # aileron hinges
            box((s * x, WING_LE + CHORD - 0.40, WING_Z + x * DIHEDRAL - 0.065), (0.02, 0.22, 0.05), "airframe", "flat:white")
        if LOD == 0:
            rod((s * 4.4, WING_LE + 0.10, WING_Z + 0.05), (s * 4.4, WING_LE + 0.06, WING_Z - 0.10), 0.010, "metal", "flat:metal", n=6)
            rod((s * 4.4, WING_LE + 0.07, WING_Z - 0.09), (s * 4.4, WING_LE - 0.22, WING_Z - 0.09), 0.009, "metal", "flat:metal", n=6)
        z = WING_Z + 0.02 + (SPAN / 2) * DIHEDRAL
        ball((s * (SPAN / 2 + 0.005), WING_LE + 0.72, z), 0.035, "light_red" if s > 0 else "light_green", (1, 1.6, 1))
    node[0] = "rudder" if LOD < 2 else "body"
    ball((0, 4.57, 3.02), 0.030, "light_white")
    node[0] = "body"
    ball((0, 4.20, 3.775), 0.038, "light_red", (1, 1, 1.2))
    if LOD == 0:
        rod((0, 0.95, 2.84), (0, 1.12, 3.16), 0.010, "dark", n=6, r2=0.004)

    # ---- Tail
    def fin_ring(z, le, te):
        return [(h, le + c, z) for c, h in airfoil(te - le, min(0.10, 0.11 / (te - le)), 0.0, n=(14, 7, 4)[LOD])]
    make = lambda: loft([fin_ring(*f) for f in (FIN, FIN[::2], [FIN[i] for i in (0, 2, 4, 8, 12)])[LOD]], "airframe", "side", smooth=45.0)
    if LOD < 2:
        lo, hi = RUDDER_Z
        cut(make(), [surface("rudder", make, lambda g: [(rudder_y(lo) + g, lo + g / 2), (5.0, lo + g / 2), (5.0, hi - g / 2), (rudder_y(hi) + g, hi - g / 2)], -0.3, 0.3, 0.007)])
    else:
        make()

    def stab_ring(x):
        q = max(0.0, (abs(x) - 1.75) / 0.40)
        e = 1 - np.sqrt(max(0.0, 1 - q**2.4))
        le, te = 3.50 + 0.10 * abs(x) + 0.34 * e, 4.42 - 0.03 * abs(x) - 0.22 * e
        return [(x, le + c, 2.36 + h) for c, h in airfoil(te - le, 0.085, 0.0, n=(14, 7, 4)[LOD])]
    half = ((0, 0.6, 1.2, 1.75, 1.88, 1.99, 2.07, 2.12, 2.15), (0, 1.75, 1.99, 2.12, 2.15), (0, 1.75, 2.15))[LOD]
    make = lambda: loft([stab_ring(x) for x in sorted({s * h for h in half for s in (-1, 1)})], "airframe", "stab", smooth=45.0, flip=True)
    if LOD < 2:
        behind = lambda g: [(ELEVATOR_Y + g, 2.2), (5.0, 2.2), (5.0, 2.5), (ELEVATOR_Y + g, 2.5)]
        cut(make(), [surface(f"elevator_{side}", make, behind, *sorted((s * ELEVATOR_X[0], s * ELEVATOR_X[1]))) for s, side in ((1, "L"), (-1, "R"))])
    else:
        make()

    # ---- Floats: y, half width, keel, chine, deck
    hull = [(-3.42, 0.05, 0.52, 0.545, 0.61), (-3.30, 0.13, 0.40, 0.46, 0.655), (-3.05, 0.225, 0.235, 0.35, 0.695), (-2.60, 0.315, 0.09, 0.255, 0.725), (-2.00, 0.365, 0.02, 0.205, 0.74), (-1.00, 0.385, 0.0, 0.19, 0.745),
            (STEP, 0.385, 0.0, 0.19, 0.745), (STEP + 0.02, 0.384, 0.06, 0.21, 0.745), (0.308, 0.375, 0.117, 0.252, 0.742), (0.986, 0.341, 0.183, 0.30, 0.732), (1.664, 0.284, 0.265, 0.356, 0.713),
            (2.342, 0.214, 0.361, 0.425, 0.685), (3.02, 0.110, 0.482, 0.512, 0.635)]
    if LOD == 2:
        hull = [hull[i] for i in (0, 2, 4, 6, 7, 9, 12)]
    for s in (-1, 1):
        cx = s * 1.27
        rings = []
        for y, w, k, c, d in hull:
            e = min(0.05, w * 0.35)
            r = [(0, k), (w * 0.5, k + (c - k) * 0.46), (w, c), (w, d - 0.05 - e * 0.4), (w - e * 0.35, d - 0.05 + e * 0.1), (w - e, d - 0.045 + e * 0.3), (w * 0.4, d - 0.006), (0, d)]
            if LOD:
                r = [r[0], (w, c), (w - e / 2, d - 0.045), r[-1]]
            r = r + [(-a, b) for a, b in r[-2:0:-1]]
            rings.append([(cx + a, y, b) for a, b in r])
        loft(rings, "airframe", "float", smooth=28.0)
        ball((cx, -3.44, 0.565), 0.085, "dark", (0.85, 1.1, 0.8))
        # Water rudder, cleats, hatches, a dark non-slip strip where people step
        node[0] = f"water_rudder_{'L' if s > 0 else 'R'}" if LOD < 2 else "body"
        box((cx, 3.16, 0.42), (0.022, 0.24, 0.40), "metal", "flat:metal", 0.008)
        node[0] = "body"
        if LOD == 0:
            rod((cx, 3.02, 0.60), (cx, 3.18, 0.62), 0.018, "metal", "flat:metal")
        for y in (-2.55, -0.15, 2.30) if LOD == 0 else ():
            z = 0.765 if y < 1 else 0.715
            box((cx, y, z), (0.035, 0.05, 0.05), "metal", "flat:metal")
            box((cx, y, z + 0.03), (0.035, 0.20, 0.025), "metal", "flat:metal", 0.008)
        box((cx, -0.62, 0.742), (0.40, 1.15, 0.014), "dark")
        # Struts, step ladder to the door
        for (y0, y1) in ((-1.62, -1.50), (0.62, 0.78)):
            rod((s * 0.46, y0, 1.25), (cx - s * 0.04, y1, 0.72), 0.055, "airframe", "flat:white", 0.45, 14)
        rod((s * 0.46, 0.62, 1.25), (cx - s * 0.04, -1.40, 0.73), 0.030, "airframe", "flat:white", 0.6, 10)
        if LOD:
            continue
        rod((-s * 0.44, 0.63, 1.25), (cx - s * 0.10, 0.76, 0.72), 0.007, "metal", "flat:metal", n=6)
        rod((-s * 0.44, -1.61, 1.25), (cx - s * 0.10, -1.50, 0.72), 0.007, "metal", "flat:metal", n=6)
        for y in (-0.93, -0.61):
            rod((s * 0.60, y, 1.36), (s * 0.99, y, 0.74), 0.014, "metal", "flat:metal", n=8)
        for q in (0.25, 0.62):
            rod((s * (0.60 + 0.39 * q), -0.93, 1.36 - 0.62 * q), (s * (0.60 + 0.39 * q), -0.61, 1.36 - 0.62 * q), 0.018, "metal", "flat:metal", n=8)
        # Door handles, grab handle by the windscreen
        for y in (-0.44, 0.50):
            box((s * 0.637, y, 1.90), (0.022, 0.13, 0.028), "metal", "flat:metal", 0.007)
        rod((s * 0.632, -1.30, 1.80), (s * 0.632, -1.30, 2.12), 0.012, "metal", "flat:metal", n=8)
    for y in (-1.50, 0.78):
        rod((-1.27, y, 0.66), (1.27, y, 0.66), 0.045, "airframe", "flat:white", 0.55, 12)

    # ---- Apply, map, join, export
    for o in cutters:
        o.hide_render = True
    dg = bpy.context.evaluated_depsgraph_get()
    done = {}
    for ob, uv, smooth, where in parts:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces, ngon_method="BEAUTY")
        bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
        if ob is not body and uv != "glass" and me.materials[0].name != "glass":
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        layer = bm.loops.layers.uv.verify()
        kind, _, colour = uv.partition(":")
        for f in bm.faces:
            f.smooth = True
            left = f.calc_center_median().x < 0
            for lp in f.loops:
                x, y, z = lp.vert.co
                if kind == "side":
                    u, v = side_uv(y, z, left)
                elif kind == "wing":
                    u, v = (4 + abs(x) * PX * 0.98) / SIZE, (ROWS["wing"] + 2 + (y - WING_LE) * PX * 0.98) / SIZE
                elif kind == "stab":
                    u, v = (1500 + abs(x) * PX) / SIZE, (ROWS["wing"] + 20 + (y - 3.45) * PX) / SIZE
                elif kind == "float":
                    u, v = (20 + (y + 3.5) * PX) / SIZE, (ROWS["float"] + 8 + (0.78 - z) * PX) / SIZE
                else:
                    u, v = (FLAT.index(colour) * 160 + 80) / SIZE, (ROWS["flat"] + 76) / SIZE
                lp[layer].uv = (u, 1 - v)
        for e in bm.edges:
            e.smooth = bool(len(e.link_faces) == 2 and e.calc_face_angle(4.0) < np.radians(smooth))
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new("p", me)
        scene.collection.objects.link(o)
        done.setdefault(where, []).append(o)
    for o in [p[0] for p in parts] + cutters:
        bpy.data.objects.remove(o)
    root = bpy.data.objects.new("bush_seaplane", None)
    scene.collection.objects.link(root)
    hinge = {k: v["pivot"] for k, v in moving().items()}
    for name, group in done.items():
        bpy.ops.object.select_all(action="DESELECT")
        for o in group:
            o.select_set(True)
        bpy.context.view_layer.objects.active = group[0]
        if len(group) > 1:
            bpy.ops.object.join()
        o = group[0]
        o.name = o.data.name = name
        c = Vector(hinge.get(name, (0, 0, 0)))
        o.data.transform(Matrix.Translation(-c))
        o.location, o.parent = c, root
    file = "bush_seaplane" + (f"-lod{LOD}" if LOD else "") + ".gltf"
    bpy.ops.export_scene.gltf(filepath=os.path.join(HERE, file), export_format="GLTF_SEPARATE", export_materials="EXPORT", export_yup=True, export_animations=False, export_tangents=False)


def finish():
    import json
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    K = 2  # drawn at twice the size
    N = SIZE * K
    col = {"white": (236, 233, 224), "red": (176, 30, 26), "navy": (22, 32, 66), "gold": (206, 150, 40), "metal": (188, 192, 198), "black": (26, 27, 30), "window": (34, 42, 48)}
    diff = Image.new("RGB", (N, N), col["white"])
    line = Image.new("L", (N, N), 0)   # panel gaps
    rough = Image.new("L", (N, N), 70)
    metal = Image.new("L", (N, N), 0)
    d, g, ro, me = (ImageDraw.Draw(i) for i in (diff, line, rough, metal))
    y_ = np.linspace(-3.7, 4.7, 200)
    # Stripe: along the cowling, then up toward the tail
    low = pchip([-3.7, -2.4, 0.4, 2.0, 3.4, 4.7], [1.60, 1.60, 1.62, 1.77, 2.00, 2.28], y_)
    font = next((ImageFont.truetype(p, int(0.34 * PX * K)) for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf") if os.path.exists(p)), None)
    for left in (False, True):
        P = lambda y, z: tuple(c * N for c in side_uv(y, z, left))
        row = ROWS["left" if left else "right"]
        clip = Image.new("RGB", (N, 660 * K), col["white"])
        c = ImageDraw.Draw(clip)
        Q = lambda y, z: (P(y, z)[0], P(y, z)[1] - row * K)
        band = lambda a, b, name: c.polygon([Q(y, z + a) for y, z in zip(y_, low)] + [Q(y, z + b) for y, z in zip(y_[::-1], low[::-1])], fill=col[name])
        c.polygon([Q(y, z) for y, z in zip(y_, low)] + [Q(4.7, 0.9), Q(-3.7, 0.9)], fill=col["navy"])
        band(0.0, 0.16, "red")
        band(0.185, 0.215, "gold")
        # The stripes run on to the nose, only the lip is red; matt black in front of the windscreen, red top of the fin
        c.rectangle([min(Q(-3.70, 0)[0], Q(-3.20, 0)[0]), 0, max(Q(-3.70, 0)[0], Q(-3.20, 0)[0]), 660 * K], fill=col["red"])
        c.polygon([Q(-2.39, 2.33), Q(-2.04, 2.33), Q(-2.04, 2.45), Q(-2.39, 2.45)], fill=col["black"])
        c.polygon([Q(3.2, 3.36), Q(4.7, 3.30), Q(4.7, 4.0), Q(3.2, 4.0)], fill=col["red"])
        c.polygon([Q(3.2, 3.32), Q(4.7, 3.26), Q(4.7, 3.30), Q(3.2, 3.36)], fill=col["gold"])
        # Windows for the plain versions: a little inside the real openings, so the close one never shows them
        for y0, y1, z0, z1, q in WINDOWS:
            a, b = Q(y0 + 0.02, z1 - 0.02), Q(y1 - 0.02, z0 + 0.02)
            c.rounded_rectangle([min(a[0], b[0]), a[1], max(a[0], b[0]), b[1]], q * PX * K, fill=col["window"])
        c.polygon([Q(-1.74, 2.38), Q(-1.29, 2.38), Q(-1.29, 2.70), Q(-1.36, 2.70)], fill=col["window"])
        if font:
            c.text(Q(2.02, 2.33), "N307LT", font=font, fill=col["navy"], anchor="mm")
        diff.paste(clip, (0, row * K))
        for y0, y1, z0, z1, r in DOORS:
            a, b = P(y0, z1), P(y1, z0)
            g.rounded_rectangle([min(a[0], b[0]), a[1], max(a[0], b[0]), b[1]], r * PX * K, outline=255, width=3 * K)
        g.line([P(-2.405, 1.0), P(-2.405, 2.6)], fill=230, width=3 * K)  # rear edge of the cowling
        for y in (-2.02, 1.32, 1.95, 2.60, 3.25):
            g.line([P(y, 1.0), P(y, 2.95)], fill=150, width=K)
        g.line([P(-2.0, 1.36), P(1.4, 1.36)], fill=130, width=K)
        g.line([P(4.30, 2.52), P(4.32, 2.95)], fill=200, width=2 * K)      # trim tab
        for z in (1.62, 1.72, 1.82, 1.92, 2.02):                          # louvres behind the engine
            a, b = P(-2.26, z), P(-2.10, z)
            d.line([a, b], fill=col["black"], width=5 * K)
            g.line([a, b], fill=255, width=5 * K)
    # Wing (span along u, chord along v) and stabiliser
    W = lambda x, y: ((4 + x * PX * 0.98) * K, (ROWS["wing"] + 2 + (y - WING_LE) * PX * 0.98) * K)
    d.rectangle([W(5.45, WING_LE - 0.01), W(6.40, WING_LE + CHORD)], fill=col["red"])
    d.rectangle([W(5.38, WING_LE - 0.01), W(5.45, WING_LE + CHORD)], fill=col["gold"])
    for y in (0.22, 0.66):
        g.line([W(0, WING_LE + y), W(5.75, WING_LE + y)], fill=110, width=K)
    for x in np.arange(0.62, 5.8, 0.56):
        g.line([W(x, WING_LE + 0.02), W(x, WING_LE + CHORD - 0.36)], fill=90, width=K)
    for x in (1.10, 1.62):  # fuel caps
        a = W(x, WING_LE + 0.45)
        g.ellipse([a[0] - 14 * K, a[1] - 14 * K, a[0] + 14 * K, a[1] + 14 * K], outline=220, width=2 * K)
    T = lambda x, y: ((1500 + x * PX) * K, (ROWS["wing"] + 20 + (y - 3.45) * PX) * K)
    d.rectangle([T(1.72, 3.4), T(2.3, 4.6)], fill=col["red"])
    d.rectangle([T(1.67, 3.4), T(1.72, 4.6)], fill=col["gold"])
    # Floats: bare metal, dark bottom, a red line
    F = lambda y, z: ((20 + (y + 3.5) * PX) * K, (ROWS["float"] + 8 + (0.78 - z) * PX) * K)
    top, bot = F(-3.6, 0.80), F(3.4, -0.03)
    box = [max(0, top[0]), top[1], bot[0], bot[1]]
    d.rectangle(box, fill=col["metal"])
    ro.rectangle(box, fill=96)
    me.rectangle(box, fill=215)
    f = [(-3.6, 0.50), (-3.0, 0.42), (-2.2, 0.36), (0.6, 0.36), (3.4, 0.50)]
    for a, b, name in ((0.0, 0.18, "navy"), (0.18, 0.215, "red")):
        poly = [F(y, z + a) for y, z in f] + [F(y, z + b) for y, z in f[::-1]]
        d.polygon(poly, fill=col[name])
        ro.polygon(poly, fill=75)
        me.polygon(poly, fill=0)
    for y in np.arange(-2.9, 3.0, 0.55):
        g.line([F(y, 0), F(y, 0.75)], fill=120, width=K)
    # Plain colours
    for i, name in enumerate(FLAT):
        r = [i * 160 * K, ROWS["flat"] * K, (i + 1) * 160 * K, N]
        d.rectangle(r, fill=col[name])
        if name == "metal":
            ro.rectangle(r, fill=90)
            me.rectangle(r, fill=235)
        g.rectangle(r, fill=0)
    small = lambda im: im.resize((SIZE, SIZE), Image.LANCZOS)
    L = np.asarray(small(line)).astype(np.float32) / 255
    rng = np.random.default_rng(7)
    cloud = lambda n: np.asarray(Image.fromarray((rng.random((n, n)) * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.BICUBIC)).astype(np.float32) / 255 - 0.5
    wear = cloud(24) * 0.6 + cloud(96) * 0.4
    D = np.asarray(small(diff)).astype(np.float32) * (1 - 0.62 * L[..., None]) * (1 + 0.05 * wear[..., None])
    Image.fromarray(D.clip(0, 255).astype(np.uint8)).save(os.path.join(HERE, "seaplane_diff.png"), optimize=True)
    orm = np.stack([255 * (1 - 0.55 * L), np.asarray(small(rough)) + 40 * wear + 60 * L, np.asarray(small(metal)).astype(np.float32)], -1)
    Image.fromarray(orm.clip(0, 255).astype(np.uint8)).save(os.path.join(HERE, "seaplane_orm.png"), optimize=True)
    h = -np.asarray(small(line.filter(ImageFilter.GaussianBlur(K * 0.7)))).astype(np.float32) / 255 * 1.6
    gy, gx = np.gradient(h)
    n = np.stack([-gx, gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(os.path.join(HERE, "seaplane_nor_gl.png"), optimize=True)

    plain = lambda c, m, r, **k: {"pbrMetallicRoughness": {"baseColorFactor": [*c, 1.0], "metallicFactor": m, "roughnessFactor": r}, **k}
    defs = {
        "airframe": {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}}, "normalTexture": {"index": 1}, "occlusionTexture": {"index": 2, "strength": 0.9}},
        "glass": {"alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.08, 0.10, 0.38], "metallicFactor": 0.0, "roughnessFactor": 0.04}},
        "metal": plain((0.78, 0.80, 0.83), 1.0, 0.28), "dark": plain((0.045, 0.048, 0.055), 0.3, 0.5), "engine": plain((0.075, 0.077, 0.08), 0.5, 0.5), "case": plain((0.21, 0.225, 0.235), 0.3, 0.45), "seal": plain((0.02, 0.02, 0.022), 0.0, 0.7),
        "window": plain((0.012, 0.018, 0.022), 0.0, 0.08), "cabin": plain((0.30, 0.29, 0.27), 0.0, 0.85), "leather": plain((0.24, 0.105, 0.045), 0.0, 0.6), "tip": plain((0.75, 0.42, 0.03), 0.0, 0.45),
        "light_red": plain((1, 0.05, 0.03), 0, 0.2, emissiveFactor=[1, 0.04, 0.02], extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}}),
        "light_green": plain((0.03, 1, 0.2), 0, 0.2, emissiveFactor=[0.02, 1, 0.2], extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}}),
        "light_white": plain((1, 1, 1), 0, 0.2, emissiveFactor=[1, 1, 1], extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}})}
    for k in ("diff", "nor_gl", "orm"):  # for the plain versions
        Image.open(os.path.join(HERE, f"seaplane_{k}.png")).resize((512, 512), Image.LANCZOS).save(os.path.join(HERE, f"seaplane_{k}_small.png"), optimize=True)
    # glTF axes: x left, y up, z forward
    turn = lambda v: [round(float(q), 5) for q in (v[0], v[2], -v[1])]
    nodes = {n: {k: ({**v, "axis": turn(v["axis"])} if isinstance(v, dict) else turn(v) if k == "pivot" else v) for k, v in m.items()} for n, m in moving().items()}
    count = []
    for lod in range(3):
        p = os.path.join(HERE, "bush_seaplane" + (f"-lod{lod}" if lod else "") + ".gltf")
        t = json.load(open(p))
        t["images"] = [{"uri": f"seaplane_{k}{'_small' if lod else ''}.png"} for k in ("diff", "nor_gl", "orm")]
        t["samplers"] = [{"magFilter": 9729, "minFilter": 9987}]
        t["textures"] = [{"source": i, "sampler": 0} for i in range(3)]
        t["materials"] = [{"name": m["name"], **defs[m["name"]]} for m in t["materials"]]
        t["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        t["asset"] = {"version": "2.0", "generator": "make_seaplane.py (CC0 1.0)"}
        for n in t["nodes"]:
            extras = {k: v for k, v in nodes.get(n["name"], {}).items() if k in ("move", "spin")}
            if extras:
                n["extras"] = extras
        json.dump(t, open(p, "w"), indent=1)
        count.append(sum(t["accessors"][q["indices"]]["count"] // 3 for m in t["meshes"] for q in m["primitives"]))
        print(os.path.basename(p), count[-1], "triangles,", len(t["nodes"]) - 1, "nodes,", len(t["materials"]), "materials")
    tip = WING_Z + 0.02 + SPAN / 2 * DIHEDRAL
    box = lambda a, b: {"type": "box", "center": turn([(p + q) / 2 for p, q in zip(a, b)]), "size": [round(b[0] - a[0], 4), round(b[2] - a[2], 4), round(b[1] - a[1], 4)]}
    rod = lambda a, b, r: {"type": "capsule", "a": turn(a), "b": turn(b), "radius": r}
    shapes = [box((-0.60, -2.20, 1.22), (0.60, 1.30, 2.36)), box((-0.60, -1.60, 2.36), (0.60, 1.30, 2.85)), rod((0, -2.75, AXIS), (0, -2.20, AXIS), 0.59), rod((0, 1.30, 2.02), (0, 3.60, 2.05), 0.36),
              box((-0.05, 3.30, 2.35), (0.05, 4.55, 3.72)), box((-2.15, 3.65, 2.31), (2.15, 4.40, 2.41))]
    for s in (-1, 1):
        for a, b in ((0, 3.2), (3.2, SPAN / 2)):  # the wing rises toward the tip
            m = WING_Z + (a + b) / 2 * DIHEDRAL
            shapes.append(box((min(s * a, s * b), WING_LE, m - 0.09), (max(s * a, s * b), WING_LE + CHORD - 0.12, m + 0.17)))
        shapes += [box((s * 1.27 - 0.37, -2.70, 0.03), (s * 1.27 + 0.37, STEP, 0.74)), box((s * 1.27 - 0.35, STEP, 0.13), (s * 1.27 + 0.35, 1.30, 0.73)), box((s * 1.27 - 0.22, 1.30, 0.31), (s * 1.27 + 0.22, 3.02, 0.70)), rod((s * 1.27, -2.70, 0.50), (s * 1.27, -3.35, 0.56), 0.16),
                   rod((s * 0.55, -0.38, 1.32), (s * 2.95, WING_LE + 0.62, WING_Z), 0.05)]
        shapes += [rod((s * 0.46, a, 1.25), (s * 1.23, b, 0.72), 0.05) for a, b in ((-1.62, -1.50), (0.62, 0.78))]
    shapes += [rod((-1.27, y, 0.66), (1.27, y, 0.66), 0.045) for y in (-1.50, 0.78)]
    for k in range(3):
        a = np.radians(78 + 120 * k)
        shapes.append(rod((0, -3.63 + NOSE, AXIS), (1.12 * np.cos(a), -3.63 + NOSE, AXIS + 1.12 * np.sin(a)), 0.06))
    steady = lambda p, c: {"pos": turn(p), "color": c, "kind": "steady"}
    info = {"generator": "make_seaplane.py", "frame": "glTF: x left, y up, z forward, metres. Origin on the keel of the floats", "lod": [{"file": "bush_seaplane" + (f"-lod{i}" if i else "") + ".gltf", "triangles": n} for i, n in enumerate(count)],
            "span": SPAN, "waterline": DRAFT, "trimDeg": TRIM, "centreOfGravity": turn((0, CG, 1.75)), "nodes": nodes,
            "lights": {"light_nav_L": steady((SPAN / 2 + 0.005, WING_LE + 0.72, tip), [1, 0, 0]), "light_nav_R": steady((-SPAN / 2 - 0.005, WING_LE + 0.72, tip), [0, 1, 0.25]), "light_nav_tail": steady((0, 4.57, 3.02), [1, 1, 1]),
                       "light_beacon_top": {"pos": turn((0, 4.20, 3.775)), "color": [1, 0, 0], "kind": "beacon"}},
            "colliders": shapes}
    json.dump(info, open(os.path.join(HERE, "seaplane.json"), "w"), indent=1)


try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
if IN_BLENDER:
    for lod in range(3):
        build(lod)
else:
    finish()
