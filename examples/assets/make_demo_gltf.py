# Writes render/examples/assets/demo.gltf: a small self-contained glTF (base64 buffers and image) that exercises the loader.
import base64, io, json, math, struct, sys
from PIL import Image
out = sys.argv[1]
bin_ = bytearray(); views = []; accs = []
def add(data, fmt, count, typ, comp, target=None, minmax=None):
    while len(bin_) % 4: bin_.append(0)
    off = len(bin_); bin_.extend(struct.pack('<' + fmt * 1, *data) if False else struct.pack('<%d%s' % (len(data), fmt), *data))
    v = {"buffer": 0, "byteOffset": off, "byteLength": len(bin_) - off}
    if target: v["target"] = target
    views.append(v)
    a = {"bufferView": len(views) - 1, "componentType": comp, "count": count, "type": typ}
    if minmax: a["min"], a["max"] = minmax
    accs.append(a); return len(accs) - 1
F, U16 = 5126, 5123
def mesh_acc(pos, nrm, uv, idx, col=None):
    n = len(pos); flat = lambda l: [x for v in l for x in v]
    mn = [min(p[i] for p in pos) for i in range(3)]; mx = [max(p[i] for p in pos) for i in range(3)]
    at = {"POSITION": add(flat(pos), 'f', n, "VEC3", F, 34962, (mn, mx))}
    if nrm: at["NORMAL"] = add(flat(nrm), 'f', n, "VEC3", F, 34962)
    if uv: at["TEXCOORD_0"] = add(flat(uv), 'f', n, "VEC2", F, 34962)
    if col: at["COLOR_0"] = add(flat(col), 'f', n, "VEC4", F, 34962)
    return at, add(idx, 'H', len(idx), "SCALAR", U16, 34963)
# cube (glTF Y-up), 1 m
P, N, T, I = [], [], [], []
for ax in range(3):
    for s in (1, -1):
        n = [0, 0, 0]; n[ax] = s
        u = [0, 0, 0]; u[(ax + 1) % 3] = 1
        v = [0, 0, 0]; v[(ax + 2) % 3] = 1
        if s < 0: u = [-x for x in u]
        b = len(P)
        for (a, c) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append([0.5 * (n[i] + a * u[i] + c * v[i]) for i in range(3)]); N.append(n); T.append([(a + 1) / 2, (1 - c) / 2])
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
cube = mesh_acc(P, N, T, I)
# ground 20 m, vertex colours
gp = [[-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4]]
ground = mesh_acc(gp, [[0, 1, 0]] * 4, [[0, 0], [4, 0], [4, 4], [0, 4]], [0, 2, 1, 0, 3, 2], [[0.75, 0.78, 0.82, 1], [0.85, 0.72, 0.62, 1], [0.7, 0.82, 0.7, 1], [0.78, 0.72, 0.85, 1]])
# pyramid without normals (loader computes them)
pp = [[-0.6, 0, -0.6], [0.6, 0, -0.6], [0.6, 0, 0.6], [-0.6, 0, 0.6], [0, 1.2, 0]]
pyr = mesh_acc(pp, None, None, [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4, 0, 2, 1, 0, 3, 2])
im = Image.new('RGB', (64, 64))
for y in range(64):
    for x in range(64): im.putpixel((x, y), (230, 120, 40) if (x // 16 + y // 16) % 2 else (240, 235, 220))
buf = io.BytesIO(); im.save(buf, 'PNG')
def prim(m, mat): return {"attributes": m[0], "indices": m[1], "material": mat}
def quat_y(deg): r = math.radians(deg) / 2; return [0, math.sin(r), 0, math.cos(r)]
def quat_x(deg): r = math.radians(deg) / 2; return [math.sin(r), 0, 0, math.cos(r)]
doc = {
  "asset": {"version": "2.0", "generator": "trilit demo"},
  "extensionsUsed": ["KHR_lights_punctual", "KHR_materials_unlit"],
  "extensions": {"KHR_lights_punctual": {"lights": [
      {"type": "spot", "color": [1.0, 0.9, 0.75], "intensity": 40000, "range": 14, "spot": {"innerConeAngle": 0.25, "outerConeAngle": 0.45}},
      {"type": "point", "color": [0.3, 0.6, 1.0], "intensity": 5000}]}},
  "scene": 0, "scenes": [{"nodes": [0, 1, 2, 3, 5, 6, 7]}],
  "nodes": [
    {"name": "ground", "mesh": 1},
    {"name": "crate a", "mesh": 0, "translation": [-1.5, 0.5, 0]},
    {"name": "crate b", "mesh": 0, "translation": [0, 0.5, -1.5], "rotation": quat_y(30)},
    {"name": "stack", "translation": [1.5, 0, 0.5], "rotation": quat_y(-20), "children": [4]},
    {"name": "crate c", "mesh": 0, "translation": [0, 0.5, 0], "scale": [1, 1, 1]},
    {"name": "glass", "mesh": 2, "translation": [0, 0, 1.6]},
    {"name": "spot", "translation": [3.5, 5, 3.5], "rotation": None, "extensions": {"KHR_lights_punctual": {"light": 0}}},
    {"name": "lamp", "translation": [-2.5, 1.2, -2.0], "extensions": {"KHR_lights_punctual": {"light": 1}}}],
  "meshes": [
    {"name": "crate", "primitives": [prim(cube, 0)]},
    {"name": "ground", "primitives": [prim(ground, 1)]},
    {"name": "pyramid", "primitives": [prim(pyr, 2)]}],
  "materials": [
    {"name": "checker", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}},
    {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0}},
    {"name": "glass", "alphaMode": "BLEND", "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [0.4, 0.8, 1.0, 0.45], "metallicFactor": 0.0}, "emissiveFactor": [0.02, 0.05, 0.08]}],
  "textures": [{"source": 0}],
  "images": [{"uri": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}],
  "buffers": [{"byteLength": len(bin_), "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(bin_)).decode()}],
  "bufferViews": views, "accessors": accs}
# spot aims from (3.5, 5, 3.5) at the origin: rotate -Z toward the target
d = [-3.5, -5, -3.5]; l = math.sqrt(sum(x * x for x in d)); d = [x / l for x in d]
# quaternion from (0,0,-1) to d
a = [0, 0, -1]; c = [a[1]*d[2]-a[2]*d[1], a[2]*d[0]-a[0]*d[2], a[0]*d[1]-a[1]*d[0]]; w = 1 + sum(a[i]*d[i] for i in range(3))
q = c + [w]; ql = math.sqrt(sum(x * x for x in q)); doc["nodes"][6]["rotation"] = [x / ql for x in q]
json.dump(doc, open(out, 'w'), separators=(',', ':'))
