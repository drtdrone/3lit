// 3lit for the browser: JavaScript API over the WebAssembly core (WebGPU). No other library is needed.
// For an existing three.js scene use three-3lit.js, which is written on this API alone.
//
//   import { Renderer } from './3lit.js';
//   const r = await Renderer.create(canvas);                      // Y-up like three.js; { up: 'z' } for Z-up
//   const img = r.addImage(imageOrCanvas);
//   const box = r.addMesh({ positions, normals, uvs, indices, material: { color: [1, 1, 1], map: img } });
//   r.setMatrix(box, matrix);                                     // 16 numbers, column by column
//   r.setEnvironment({ sunDir: [0.4, 0.8, 0.3], fog: { color: [0.6, 0.7, 0.8], density: 0.0002 } });
//   requestAnimationFrame(function loop() { r.render({ position, target }); requestAnimationFrame(loop); });
//
// Units are metres, colours linear RGB, angles radians.
import init, { Core } from '../pkg/trilit_web.js';

let ready = null;
/** Can this browser run 3lit? Ask before choosing between it and a WebGL fallback. */
export async function supported() { try { return !!(await navigator.gpu?.requestAdapter()); } catch { return false; } }

const F0 = new Float32Array(0), IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const f32 = (a) => (a == null ? F0 : a instanceof Float32Array ? a : new Float32Array(a));

/** What `loadGltf` gives. Pass it to setMatrix, setMatrices, setTint and removeMesh like a mesh number */
export class Model {
  constructor(o) { Object.assign(this, o); }
  /** @type {string[]} */ names; /** @type {number[]} lowest corner of the bounds, before any matrix */ min; /** @type {number[]} */ max;
  /** @type {string[]} what the file has and 3lit left out */ warnings; /** @type {number} */ copies;
}

export class Renderer {
  /**
   * @param {HTMLCanvasElement} canvas without a 2D or WebGL context
   * @param {object} [o]
   * @param {'y'|'z'} [o.up] axis that points up in everything given to this renderer (default 'y')
   * @param {'auto'|'low'|'medium'|'high'|'native'} [o.quality]
   * @param {boolean} [o.msaa] instead of what the quality has (Apple GPUs, phones and tablets: off)
   * @param {number} [o.scale] 0.5..1, resolution of the scene
   * @param {number} [o.pixelRatio]
   * @param {{on?: boolean, near?: number, mid?: number, depth?: number}} [o.shadow] half widths [m] of the sharp and the wide sun shadow, and how deep it reaches
   * @param {number} [o.shadowSize] pixels
   * @param {{pbr?: boolean, skyReflections?: boolean, lightClusters?: boolean, shadows?: boolean, frontToBack?: boolean, materialPipelines?: boolean, plainMaterials?: boolean}} [o.features] switch parts of the renderer off (all on), which a slow GPU may thank you for
   * @param {string[][]} [o.wgslPatches] for trying out shader changes: pairs of text in shader.wgsl and what to put there
   * @param {string|URL} [o.wasm] where the .wasm lies, if not beside its script
   */
  static async create(canvas, o = {}) {
    if (!(await supported())) throw new Error('3lit needs WebGPU, which this browser does not offer');
    await (ready ??= init(o.wasm ? { module_or_path: o.wasm } : undefined));
    const dpr = o.pixelRatio ?? globalThis.devicePixelRatio ?? 1;
    const w = Math.max(1, Math.round((canvas.clientWidth || canvas.width) * dpr)), h = Math.max(1, Math.round((canvas.clientHeight || canvas.height) * dpr));
    canvas.width = w; canvas.height = h;
    const { up, quality, msaa, scale, shadow, shadowSize, features, wgslPatches } = o;
    return new Renderer(canvas, await Core.create(canvas, w, h, dpr, JSON.stringify({ up, quality, msaa, scale, shadow, shadowSize, features, wgslPatches })), dpr, scale ?? 1);
  }
  constructor(canvas, core, dpr, scale) { this.canvas = canvas; this.core = core; this.pixelRatio = dpr; this.scale = scale; this.cam = new Float32Array(15); }

  /**
   * Image for materials. Rows run from top to bottom, and texture coordinate v = 0 is the top.
   * @param {ImageBitmap|HTMLImageElement|HTMLCanvasElement|OffscreenCanvas|{width: number, height: number, data: Uint8Array|Uint8ClampedArray}} src
   * @returns {number} image number, good for any number of meshes
   */
  addImage(src) {
    let { width: w, height: h, data } = src;
    if (!data) {
      const c = new OffscreenCanvas(w, h), g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(src, 0, 0); data = g.getImageData(0, 0, w, h).data;
    }
    return this.core.add_image(w, h, new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  }
  /** Meshes that use the image keep it */
  removeImage(id) { this.core.remove_image(id); }

  /**
   * @typedef {object} Material all optional
   * @property {number[]} color base colour (white)
   * @property {number} opacity with `transparent`
   * @property {boolean} transparent @property {boolean} additive @property {number} alphaTest @property {boolean} doubleSided
   * @property {boolean} unlit shows its colour whatever the light
   * @property {number} roughness 0 or left out = matt without highlights @property {number} metalness
   * @property {number[]} emissive
   * @property {number} map @property {number} normalMap @property {number} normalScale @property {number} aoMap @property {number} emissiveMap
   * @property {number} roughnessMetalnessMap green = roughness, blue = metalness, as in glTF
   * @property {boolean} castShadow @property {boolean} receiveShadow (both true) @property {boolean} shadowOnly is not seen, only its shadow
   * @property {number} layer 0..4: of faces in one plane the higher one shows
   *
   * @param {object} m
   * @param {ArrayLike<number>} m.positions @param {ArrayLike<number>} m.normals
   * @param {ArrayLike<number>} [m.uvs] @param {ArrayLike<number>} [m.colors] four numbers per vertex
   * @param {ArrayLike<number>} [m.indices] triangles, counterclockwise seen from the front
   * @param {Material} [m.material]
   * @param {ArrayLike<number>} [m.matrices] one per instance (default: one at the origin) @param {ArrayLike<number>} [m.instanceColors] three numbers each
   * @param {boolean} [m.lod] make simpler versions for the distance (default true; takes time for large meshes)
   * @param {string} [m.name] for error messages
   * @returns {number} mesh number
   */
  addMesh(m) {
    const pos = f32(m.positions);
    const idx = m.indices ? (m.indices instanceof Uint32Array ? m.indices : new Uint32Array(m.indices)) : Uint32Array.from({ length: pos.length / 3 }, (_, i) => i);
    return this.core.add_mesh(m.name ?? '', pos, f32(m.normals), f32(m.uvs), f32(m.colors), idx, m.matrices ? f32(m.matrices) : IDENTITY, f32(m.instanceColors), JSON.stringify(m.material ?? {}), m.lod !== false);
  }
  removeMesh(mesh) { if (mesh instanceof Model) this.core.remove_model(mesh.id); else this.core.remove_mesh(mesh); }

  /**
   * Load a .glb, with its images and materials and with its nodes in place. A .gltf works if it names no other files; web/gltf2glb.mjs packs one that does.
   * Skeletons, animations, lights and cameras in the file are left out (see `warnings`).
   * @param {string|URL|Response|Blob|ArrayBuffer|Uint8Array} src address or contents
   * @param {{matrices?: ArrayLike<number>, lod?: boolean, name?: string}} [o] matrices = one for each copy (default: one copy at the origin)
   * @returns {Promise<Model>}
   */
  async loadGltf(src, o = {}) {
    let data = src;
    if (typeof src === 'string' || src instanceof URL) { data = await fetch(src); }
    if (data instanceof Response) { if (!data.ok) throw new Error(`loadGltf ${data.url}: ${data.status} ${data.statusText}`); data = await data.arrayBuffer(); }
    else if (data instanceof Blob) data = await data.arrayBuffer();
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    const name = o.name ?? src.name ?? (typeof src === 'string' || src instanceof URL ? String(src).split(/[?#]/)[0].split('/').pop() : 'model');
    return new Model(JSON.parse(this.core.add_model(name, bytes, o.matrices ? f32(o.matrices) : IDENTITY, o.lod !== false)));
  }

  /** Move one instance. A matrix of zeros hides it */
  setMatrix(mesh, matrix, instance = 0) { this.setMatrices(mesh, matrix, instance); }
  /** Move the instances from `first` on */
  setMatrices(mesh, matrices, first = 0) { if (mesh instanceof Model) this.core.set_model_matrices(mesh.id, first, f32(matrices)); else this.core.set_matrices(mesh, first, f32(matrices)); }
  /** Move single instances of many meshes in one call, the fastest way: `at` = mesh, instance, mesh, instance, … and one matrix for each pair */
  setMatricesOf(at, matrices) { this.core.set_matrices_of(at instanceof Uint32Array ? at : new Uint32Array(at), f32(matrices)); }
  /** Colour and opacity of one instance, times those of the material: the way to animate them. Opacity needs `transparent` */
  setTint(mesh, color, opacity = 1, instance = 0) { if (mesh instanceof Model) this.core.set_model_tint(mesh.id, instance, new Float32Array([...color, opacity])); else this.core.set_tints_of(new Uint32Array([mesh, instance]), new Float32Array([...color, opacity])); }
  /** The same for many: `at` = mesh, instance, … and four numbers (red, green, blue, opacity) for each pair */
  setTintsOf(at, rgba) { this.core.set_tints_of(at instanceof Uint32Array ? at : new Uint32Array(at), f32(rgba)); }
  setInstanceColors(mesh, colors, first = 0) { this.core.set_colors(mesh, first, f32(colors)); }

  /**
   * Sun, sky and fog; what is left out stays. Costs some milliseconds: call it when something changed, not every frame.
   * @param {{sunDir?: number[], sun?: number[], skyLight?: number[], groundLight?: number[], zenith?: number[], horizon?: number[], sunDisc?: number[], sunVisible?: number, cloud?: number[],
   *   macroLow?: number[], macroHigh?: number[], fog?: null|{color: number[], density: number}|{color: number[], near: number, far: number}}} e sunDir points toward the sun
   */
  setEnvironment(e) { this.core.set_environment(JSON.stringify(e)); }

  /** @param {{position: number[], color: number[], intensity: number, range: number, direction?: number[], inner?: number, outer?: number, castShadow?: boolean}[]} lights with `direction` = spot light */
  setLights(lights) {
    const a = new Float32Array(lights.length * 16);
    lights.forEach((l, i) => { const o = i * 16; a.set(l.position, o); a.set(l.color, o + 3); a[o + 6] = l.intensity; a[o + 7] = l.range;
      if (l.direction) { a[o + 8] = 1; a.set(l.direction, o + 9); a[o + 12] = l.inner ?? 0; a[o + 13] = l.outer ?? 0.5; a[o + 14] = l.castShadow ? 1 : 0; } });
    this.core.set_lights(a);
  }

  /**
   * Draw a frame; call it from requestAnimationFrame.
   * @param {{position: number[], target?: number[], direction?: number[], up?: number[], fovY?: number, near?: number, aspect?: number, focus?: number[]}} c
   *   fovY in radians (default 1), focus = where the sharp shadows are centred (default: the camera)
   */
  render(c) {
    const a = this.cam, p = c.position, d = c.direction ?? [c.target[0] - p[0], c.target[1] - p[1], c.target[2] - p[2]];
    a.set(p, 0); a.set(d, 3); a.set(c.up ?? [0, 1, 0], 6); a.set(c.focus ?? p, 9);
    a[12] = c.fovY ?? 1; a[13] = c.aspect ?? this.canvas.width / this.canvas.height; a[14] = c.near ?? 0.1;
    this.core.render(a);
  }
  /** Size in CSS pixels */
  resize(width, height, pixelRatio = this.pixelRatio) {
    const w = Math.max(1, Math.round(width * pixelRatio)), h = Math.max(1, Math.round(height * pixelRatio));
    if (pixelRatio !== this.pixelRatio) { this.pixelRatio = pixelRatio; this.core.set_scale(this.scale, pixelRatio); }
    if (w === this.canvas.width && h === this.canvas.height) return;
    this.canvas.width = w; this.canvas.height = h; this.core.resize(w, h);
  }
  setScale(scale) { this.scale = scale; this.core.set_scale(scale, this.pixelRatio); }

  /** GPU milliseconds of each pass */
  get passes() { return JSON.parse(this.core.passes()); }
  get info() { return this.core.info(); }
  get stats() { const [gpuMs, draws, shadowDraws, meshes, pieces] = this.core.stats(); return { gpuMs, draws, shadowDraws, meshes, pieces }; }
  /** Resolves when the GPU has finished what was drawn so far. For measuring, not for every frame */
  finished() { return this.core.finished(); }
  dispose() { this.core.free(); this.core = null; }
}
