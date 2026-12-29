// Draws an existing three.js scene with 3lit. three.js keeps the scene (loading, positions, cameras); only
// `renderer.render(scene, camera)` is replaced. Written on 3lit.js alone, and it does not import three.js,
// so it works with whichever version the project has.
//
//   import { ThreeRenderer } from './three-3lit.js';
//   const r = await ThreeRenderer.create(canvas, { scene });   // canvas: a new one, not that of a WebGLRenderer
//   r.render(scene, camera);                                  // each frame
//
// Taken over: Mesh and InstancedMesh, LOD, visibility, standard/physical/phong/lambert/basic materials with their
// maps, vertex and instance colours, directional, hemisphere, ambient, point and spot lights, fog, a colour as background.
// Left out, listed in `report`: ShaderMaterial, onBeforeCompile changes, points, lines, sprites, skeletons, morph targets.
// `describe(material, out, mesh)` lets a project translate those materials itself (return false = do not draw, true = draw a ShaderMaterial as `out` says).
import { Renderer } from './3lit.js';

const lin = (c, k = 1) => [c.r * k, c.g * k, c.b * k];
const HIDDEN = new Float32Array(16), WHITE = [1, 1, 1];
function mul(a, b, out, o) { // out = a · b, columns first
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) out[o + c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
}
const det = (e) => e[0] * (e[5] * e[10] - e[6] * e[9]) - e[4] * (e[1] * e[10] - e[2] * e[9]) + e[8] * (e[1] * e[6] - e[2] * e[5]);
const layerOf = (m) => { const p = m.polygonOffset ? -m.polygonOffsetFactor : 0; return p >= 5 ? 4 : p >= 3 ? 3 : p >= 2 ? 2 : p > 0 ? 1 : 0; };

export class ThreeRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} [o] options of `Renderer.create`, and:
   * @param {object} [o.scene] scene whose sun gives the size of the shadows
   * @param {(material: object, out: object, mesh: object) => (void|boolean)} [o.describe]
   * @param {(scene: object, env: object) => void} [o.environment] last word on what goes to `setEnvironment` (sky colours)
   * @param {number} [o.environmentMs] shortest time between two updates of light and sky (default 500)
   */
  static async create(canvas, o = {}) {
    let shadow = o.shadow;
    if (!shadow && o.scene) o.scene.traverse((l) => { if (l.isDirectionalLight && l.castShadow && !shadow) shadow = { on: true, near: Math.max(10, l.shadow.camera.right), depth: Math.max(100, l.shadow.camera.far) }; });
    return new ThreeRenderer(await Renderer.create(canvas, { ...o, up: 'y', shadow }), o);
  }
  constructor(r, o) {
    this.r = r; this.o = o; this.frame = 0;
    this.items = new Map();  // Object3D → its places in the batches
    this.images = new Map(); // texture source → { id, version }
    this.mats = new Map();   // material → { sig, frame }
    this.report = {};
    this.at = []; this.mx = [];
    this.tintAt = []; this.tints = [];
    this.envKey = ''; this.envAt = -1e9; this.lightKey = '';
    this.syncMs = 0;
  }
  get canvas() { return this.r.canvas; }
  skip(why, o) { const k = `${why}: ${o.name || o.type}`; this.report[k] = (this.report[k] ?? 0) + 1; }

  image(t) {
    if (!t?.image || t.isCompressedTexture || t.isCubeTexture || t.isRenderTargetTexture) return undefined;
    const img = t.image, key = t.source ?? img, had = this.images.get(key);
    if (had && had.version === t.version) return had.id;
    let src = img;
    const w = img.width, h = img.height;
    if (!w || !h || (typeof HTMLImageElement !== 'undefined' && img instanceof HTMLImageElement && !img.complete)) return undefined;
    if (img.data) {
      if (!(img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray) || img.data.length !== w * h * 4) { this.skip('texture format', t); return undefined; }
    } else if (Math.max(w, h) > 4096) {
      const s = 4096 / Math.max(w, h); src = new OffscreenCanvas(Math.round(w * s), Math.round(h * s)); src.getContext('2d').drawImage(img, 0, 0, src.width, src.height);
    }
    let id;
    try { id = this.r.addImage(src); } catch (e) { this.skip(`texture (${e.message ?? e})`, t); return undefined; }
    if (had) this.r.removeImage(had.id);
    this.images.set(key, { id, version: t.version });
    return id;
  }

  /** What a material is in 3lit, or null = not drawn. Colour and opacity of plain meshes go into the tint of the instance instead, so that they can change every frame */
  material(m, o) {
    const pbr = m.isMeshStandardMaterial, d = {
      color: o.isInstancedMesh && m.color ? lin(m.color) : WHITE, opacity: o.isInstancedMesh && m.transparent ? m.opacity : 1, transparent: !!m.transparent, additive: m.blending === 2, alphaTest: m.alphaTest || 0,
      doubleSided: m.side === 2, unlit: !!m.isMeshBasicMaterial, emissive: m.emissive ? lin(m.emissive, m.emissiveIntensity ?? 1) : [0, 0, 0],
      roughness: pbr ? Math.max(0.04, m.roughness) : 0, metalness: pbr ? m.metalness : 0, map: this.image(m.map), layer: layerOf(m), castShadow: o.castShadow, receiveShadow: o.receiveShadow,
    };
    if (pbr) { d.normalMap = this.image(m.normalMap); d.normalScale = m.normalScale?.x ?? 1; d.aoMap = this.image(m.aoMap); d.roughnessMetalnessMap = this.image(m.roughnessMap ?? m.metalnessMap); }
    d.emissiveMap = this.image(m.emissiveMap);
    const say = this.o.describe?.(m, d, o);
    if (say === false) return null;
    if (m.isShaderMaterial && say !== true) { this.skip('ShaderMaterial', o); return null; }
    return d;
  }
  /** Changes when the material has to be uploaded again. Worked out once a frame for each material */
  sig(m) {
    let s = this.mats.get(m);
    if (!s) this.mats.set(m, s = { frame: -1, sig: '', full: '', tint: [NaN, 0, 0, 0], tinted: 0 });
    if (s.frame !== this.frame) {
      s.frame = this.frame; const c = m.color, e = m.emissive, t = m.map, k = m.emissiveIntensity ?? 1, q = (v) => Math.round(v * 200);
      const a = m.transparent ? m.opacity : 1, r = c ? c.r : 1, g = c ? c.g : 1, b = c ? c.b : 1, T = s.tint;
      if (T[0] !== r || T[1] !== g || T[2] !== b || T[3] !== a) { s.tint = [r, g, b, a]; s.tinted++; }
      s.sig = `${m.version},${e ? `${q(e.r * k)},${q(e.g * k)},${q(e.b * k)}` : ''},${t ? `${t.id}.${t.image ? t.version : -1}` : ''}`;
      s.full = `${s.sig},${q(r)},${q(g)},${q(b)},${q(a)}`;
      s.shown = m.visible !== false && m.colorWrite !== false && !(m.transparent && m.opacity <= 0.001);
    }
    return s;
  }

  arrays(g, m, start, count, flip) {
    const P = g.attributes.position, U = g.attributes.uv, C = m.vertexColors ? g.attributes.color : null;
    let N = g.attributes.normal;
    if (!N) { const c = g.clone(); c.computeVertexNormals(); N = c.attributes.normal; }
    const total = g.index ? g.index.count : P.count, end = Math.min(total, start + count), n = end - start - ((end - start) % 3);
    if (n < 3) return null;
    // Only the vertices this piece uses: pieces of one large geometry do not each upload all of it
    const map = new Int32Array(P.count).fill(-1), from = [], indices = new Uint32Array(n);
    for (let i = 0; i < n; i++) { const v = g.index ? g.index.getX(start + i) : start + i; if (map[v] < 0) { map[v] = from.length; from.push(v); } indices[i] = map[v]; }
    if (flip) for (let i = 0; i < n; i += 3) { const t = indices[i + 1]; indices[i + 1] = indices[i + 2]; indices[i + 2] = t; }
    const k = from.length, positions = new Float32Array(k * 3), normals = new Float32Array(k * 3);
    for (let i = 0; i < k; i++) { const v = from[i], j = i * 3; positions[j] = P.getX(v); positions[j + 1] = P.getY(v); positions[j + 2] = P.getZ(v); normals[j] = N.getX(v); normals[j + 1] = N.getY(v); normals[j + 2] = N.getZ(v); }
    let uvs, colors;
    if (U) {
      const t = m.map ?? m.normalMap ?? m.emissiveMap; uvs = new Float32Array(k * 2);
      if (t?.matrixAutoUpdate) t.updateMatrix();
      const x = t?.matrix.elements;
      for (let i = 0; i < k; i++) {
        let u = U.getX(from[i]), v = U.getY(from[i]);
        if (x) [u, v] = [x[0] * u + x[3] * v + x[6], x[1] * u + x[4] * v + x[7]];
        uvs[i * 2] = u; uvs[i * 2 + 1] = t?.flipY ? 1 - v : v; // 3lit: v = 0 is the first row of the image
      }
    }
    if (C) { colors = new Float32Array(k * 4); for (let i = 0; i < k; i++) { const v = from[i]; colors.set([C.getX(v), C.getY(v), C.getZ(v), C.itemSize > 3 ? C.getW(v) : 1], i * 4); } }
    return { positions, normals, uvs, colors, indices };
  }

  /** The pieces of a mesh: one for each material */
  pieces(o) {
    const g = o.geometry, all = g.index ? g.index.count : g.attributes.position.count, s = g.drawRange.start, e = Math.min(all, s + g.drawRange.count);
    if (!Array.isArray(o.material)) return [{ m: o.material, start: s, count: e - s }];
    return g.groups.map((q) => { const a = Math.max(s, q.start), b = Math.min(e, q.start + q.count); return { m: o.material[q.materialIndex], start: a, count: b - a }; }).filter((q) => q.m && q.count > 2);
  }
  key(o) { // cheap test whether an object still is what was uploaded
    const g = o.geometry, p = g.attributes.position;
    let k = `${g.id},${p.version ?? p.data?.version},${g.index?.version},${g.drawRange.start},${g.drawRange.count},${+o.castShadow}${+o.receiveShadow}`;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) if (m) { const s = this.sig(m); k += `|${m.id},${s.shown ? (o.isInstancedMesh ? s.full : s.sig) : '-'}`; }
    return k;
  }

  /** Upload objects that are new or have changed; equal pieces share one mesh with many instances */
  upload(list) {
    const batches = new Map();
    for (const o of list) {
      const it = { key: this.key(o), places: [], frame: this.frame, last: new Float32Array(16), shown: true, inst: !!o.isInstancedMesh };
      this.items.set(o, it);
      const world = o.matrixWorld.elements, flip = det(world) < 0;
      it.last.set(world);
      for (const q of this.pieces(o)) {
        if (!this.sig(q.m).shown) continue;
        const k = it.inst ? `i${o.id},${q.m.id},${q.start}` : `${o.geometry.id},${q.m.id},${q.start},${q.count},${flip},${+o.castShadow}${+o.receiveShadow}`;
        let b = batches.get(k);
        if (!b) batches.set(k, b = { o, q, flip, on: [] });
        b.on.push([o, it]);
      }
    }
    for (const { o, q, flip, on } of batches.values()) {
      const material = this.material(q.m, o);
      const geo = material && this.arrays(o.geometry, q.m, q.start, q.count, flip);
      if (!geo) continue;
      let matrices, instanceColors;
      const it = on[0][1], look = this.sig(q.m);
      if (it.inst) {
        const cap = o.instanceMatrix.count; matrices = this.instances(o, cap);
        if (o.instanceColor) instanceColors = Float32Array.from({ length: cap * 3 }, (_, i) => o.instanceColor.array[i] ?? 1);
        it.version = o.instanceMatrix.version; it.count = o.count; it.colors = o.instanceColor?.version;
      } else { matrices = new Float32Array(on.length * 16); on.forEach(([x], i) => matrices.set(x.matrixWorld.elements, i * 16)); }
      let mesh;
      try { mesh = this.r.addMesh({ name: o.name || o.parent?.name || o.type, ...geo, material, matrices, instanceColors, lod: this.o.lod }); } catch (e) { this.skip(String(e.message ?? e), o); continue; }
      const batch = { mesh, left: on.length };
      on.forEach(([, i], n) => { i.places.push({ batch, n, look, tinted: look.tinted }); if (!it.inst) { this.tintAt.push(mesh, n); this.tints.push(look.tint); } });
    }
  }
  instances(o, cap) {
    const out = new Float32Array(cap * 16), a = o.instanceMatrix.array, w = o.matrixWorld.elements, one = new Float32Array(16);
    for (let i = 0; i < Math.min(o.count, cap); i++) { for (let k = 0; k < 16; k++) one[k] = a[i * 16 + k]; mul(w, one, out, i * 16); }
    return out;
  }
  drop(o, it) {
    for (const { batch, n } of it.places) if (--batch.left <= 0) this.r.removeMesh(batch.mesh); else this.r.setMatrix(batch.mesh, HIDDEN, n);
    this.items.delete(o);
  }

  /** Bring 3lit up to date with the scene as `camera` sees it. `render` does this itself */
  sync(scene, camera) {
    const t0 = performance.now(), f = ++this.frame, fresh = [], at = this.at, mx = this.mx, L = this.lights = { sun: null, sky: [0, 0, 0], ground: [0, 0, 0], small: [] };
    at.length = mx.length = 0;
    if (scene.matrixWorldAutoUpdate !== false) scene.updateMatrixWorld();
    if (!camera.parent && camera.matrixWorldAutoUpdate !== false) camera.updateMatrixWorld();
    const visit = (o) => {
      if (!o.visible) return;
      if (o.layers.test(camera.layers)) {
        if (o.isMesh) this.see(o, f, fresh);
        else if (o.isLight) this.light(o, L);
        else if (o.isLOD) { if (o.autoUpdate) o.update(camera); }
        else if ((o.isPoints || o.isLine || o.isSprite) && !this.items.has(o)) { this.skip('points, lines, sprites', o); this.items.set(o, { places: [], still: true }); }
      }
      for (const c of o.children) visit(c);
    };
    visit(scene);
    for (const [o, it] of this.items) if (it.shown && !it.still && it.frame !== f) { // gone or hidden
      let root = o; while (root.parent) root = root.parent;
      if (root !== scene) { this.drop(o, it); continue; }
      it.shown = false;
      if (it.inst) for (const p of it.places) this.r.setMatrices(p.batch.mesh, new Float32Array(o.instanceMatrix.count * 16));
      else for (const p of it.places) { at.push(p.batch.mesh, p.n); mx.push(HIDDEN); }
    }
    if (fresh.length) this.upload(fresh);
    if (at.length) { const a = new Float32Array(mx.length * 16); mx.forEach((m, i) => a.set(m, i * 16)); this.r.setMatricesOf(at, a); }
    if (this.tintAt.length) { this.r.setTintsOf(this.tintAt, new Float32Array(this.tints.flat())); this.tintAt.length = this.tints.length = 0; }
    this.environment(scene, L);
    this.syncMs = performance.now() - t0;
  }
  see(o, f, fresh) {
    let it = this.items.get(o);
    if (it?.still) return;
    if (it && it.key !== this.key(o)) { this.drop(o, it); it = null; }
    if (!it) {
      const why = !o.geometry?.attributes?.position ? 'no positions' : o.isSkinnedMesh ? 'skeleton' : o.morphTargetInfluences?.length ? 'morph targets' : o.geometry.isInstancedBufferGeometry ? 'instances placed by a shader' : null;
      if (why) { this.skip(why, o); this.items.set(o, { places: [], still: true }); return; }
      fresh.push(o); return;
    }
    it.frame = f;
    if (!it.inst) for (const p of it.places) if (p.tinted !== p.look.tinted) { p.tinted = p.look.tinted; this.tintAt.push(p.batch.mesh, p.n); this.tints.push(p.look.tint); }
    const w = o.matrixWorld.elements;
    let same = it.shown;
    if (same) for (let k = 0; k < 16; k++) if (Math.fround(w[k]) !== it.last[k]) { same = false; break; }
    if (it.inst) {
      if (o.instanceColor && it.colors !== o.instanceColor.version) { it.colors = o.instanceColor.version; for (const p of it.places) this.r.setInstanceColors(p.batch.mesh, o.instanceColor.array); }
      if (same && it.version === o.instanceMatrix.version && it.count === o.count) return;
      it.version = o.instanceMatrix.version; it.count = o.count; it.shown = true; it.last.set(w);
      const a = this.instances(o, o.instanceMatrix.count);
      for (const p of it.places) this.r.setMatrices(p.batch.mesh, a);
    } else if (!same) {
      it.last.set(w); it.shown = true;
      for (const p of it.places) { this.at.push(p.batch.mesh, p.n); this.mx.push(it.last); }
    }
  }
  light(l, L) {
    if (!(l.intensity > 0)) return;
    if (l.isDirectionalLight) { if (!L.sun || l.intensity > L.sun.intensity) L.sun = l; }
    else if (l.isHemisphereLight) for (let i = 0; i < 3; i++) { L.sky[i] += lin(l.color, l.intensity)[i]; L.ground[i] += lin(l.groundColor, l.intensity)[i]; }
    else if (l.isAmbientLight) for (let i = 0; i < 3; i++) { L.sky[i] += lin(l.color, l.intensity)[i]; L.ground[i] += lin(l.color, l.intensity)[i]; }
    else if (l.isPointLight || l.isSpotLight) {
      const p = l.matrixWorld.elements, d = { position: [p[12], p[13], p[14]], color: lin(l.color), intensity: l.intensity, range: l.distance || 50 };
      if (l.isSpotLight) { const t = l.target.matrixWorld.elements; d.direction = [t[12] - p[12], t[13] - p[13], t[14] - p[14]]; d.outer = l.angle; d.inner = l.angle * (1 - l.penumbra); d.castShadow = l.castShadow; }
      L.small.push(d);
    }
  }
  environment(scene, L) {
    const key = JSON.stringify(L.small);
    if (key !== this.lightKey) { this.lightKey = key; this.r.setLights(L.small); }
    const now = performance.now();
    if (now - this.envAt < (this.o.environmentMs ?? 500)) return;
    const e = { skyLight: L.sky, groundLight: L.ground, sun: [0, 0, 0], fog: null }, F = scene.fog, B = scene.background;
    if (L.sun) { const a = L.sun.matrixWorld.elements, b = L.sun.target.matrixWorld.elements, d = [a[12] - b[12], a[13] - b[13], a[14] - b[14]], n = Math.hypot(...d) || 1; e.sunDir = d.map((v) => v / n); e.sun = lin(L.sun.color, L.sun.intensity); }
    if (F) e.fog = F.isFogExp2 ? { color: lin(F.color), density: F.density } : { color: lin(F.color), near: F.near, far: F.far };
    if (B?.isColor) { e.zenith = e.horizon = lin(B); e.sunVisible = 0; }
    this.o.environment?.(scene, e);
    const k = JSON.stringify(e, (_, v) => (typeof v === 'number' ? +v.toPrecision(3) : v));
    if (k !== this.envKey) { this.envKey = k; this.envAt = now; this.r.setEnvironment(e); }
  }

  /** Instead of `WebGLRenderer.render(scene, camera)` */
  render(scene, camera) {
    this.sync(scene, camera);
    const e = camera.matrixWorld.elements, s = this.lights.sun?.target.matrixWorld.elements;
    this.r.render({ position: [e[12], e[13], e[14]], direction: [-e[8], -e[9], -e[10]], up: [e[4], e[5], e[6]], fovY: (2 * Math.atan(Math.tan((camera.fov * Math.PI) / 360) / camera.zoom)), aspect: camera.aspect, near: camera.near, focus: s ? [s[12], s[13], s[14]] : undefined });
  }
  setSize(w, h, pixelRatio) { this.r.resize(w, h, pixelRatio); }
  dispose() { this.r.dispose(); this.items.clear(); this.images.clear(); }
}
