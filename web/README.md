# 3lit in the browser

The renderer of this repository as WebAssembly, drawing with WebGPU. There are two ways to use it.

| | File | three.js | For |
|---|---|---|---|
| 3lit alone | [`js/3lit.js`](js/3lit.js) | not needed | new projects |
| Drawing a three.js scene | [`js/three-3lit.js`](js/three-3lit.js) | keeps the scene: loading, positions, cameras | projects that already use three.js |

The second is written on the first, so a project can begin with its three.js scene and add things with the
3lit API to the same picture ([how](#drawing-a-threejs-scene)).

This is an early version. It covers meshes, materials, lights, sky, fog and shadows; see [Limits](#limits).

## Build

```bash
node web/build.mjs
```

writes `web/pkg/`. Serve `js/` and `pkg/` side by side; nothing else is needed at run time (2.5 MB, less when the server compresses it).

You need

- the target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen` of the version in `Cargo.lock`; the script says which: `cargo install wasm-bindgen-cli --version <version> --locked`, on the `PATH` or named by `WASM_BINDGEN`
- `clang` and `llvm-ar` for meshoptimizer, on the `PATH` or in the folder named by `LLVM_BIN`. On macOS use the LLVM of Homebrew: the clang of Xcode has no WebAssembly

## Examples

Serve the folder `web` with any static server, for example `python3 -m http.server`, and open

| Page | Shows |
|---|---|
| `examples/cubes.html` | the smallest scene: one mesh with 400 moving instances, an image, sun, fog, shadows |
| `examples/lights.html` | roughness and metal, point lights, a spot light with a shadow, tints that change every frame |
| `examples/model.html` | `.glb` models without three.js: one that moves, one drawn many times; drop a file of your own on the page |
| `examples/three.html` | an ordinary three.js scene; the space bar switches between 3lit and `WebGLRenderer` |
| `examples/mixed.html` | a three.js scene with models and meshes added through the 3lit API |

## 3lit alone

```js
import { Renderer, supported } from './js/3lit.js';

if (!(await supported())) { /* no WebGPU here: use something else */ }
const r = await Renderer.create(canvas);
const map = r.addImage(imageOrCanvas);
const box = r.addMesh({ positions, normals, uvs, indices, material: { map, roughness: 0.6 } });
r.setEnvironment({ sunDir: [0.4, 0.8, 0.3], fog: { color: [0.6, 0.7, 0.8], density: 0.0002 } });

requestAnimationFrame(function loop() {
  r.setMatrix(box, matrix);
  r.resize(innerWidth, innerHeight);
  r.render({ position: [5, 3, 8], target: [0, 0, 0], fovY: 0.9 });
  requestAnimationFrame(loop);
});
```

Units are metres, colours linear RGB, angles radians, matrices 16 numbers column by column. Y points up;
`Renderer.create(canvas, { up: 'z' })` takes everything Z-up. The comments in `js/3lit.js` describe every option.

| To | Call |
|---|---|
| open | `supported()`, `Renderer.create(canvas, options)` |
| add and remove | `addImage`, `removeImage`, `addMesh`, `loadGltf`, `removeMesh` |
| move | `setMatrix`, `setMatrices` (instances of one mesh), `setMatricesOf` (many meshes in one call) |
| change colour or opacity | `setTint`, `setTintsOf`, `setInstanceColors` |
| light | `setEnvironment` (sun, sky, fog), `setLights` (point and spot) |
| draw | `render`, `resize`, `setScale` |
| measure | `stats`, `passes`, `finished()` |
| end | `dispose` |

### Models

```js
const plane = await r.loadGltf('plane.glb');                       // also a File, Blob, Response or bytes
r.setMatrix(plane, matrix);                                        // moves the whole model
const crates = await r.loadGltf('crate.glb', { matrices });        // one matrix for each copy
r.setMatrix(crates, matrix, 7);                                    // moves the eighth
```

`setMatrix`, `setMatrices`, `setTint` and `removeMesh` take a model as they take a mesh. `min` and `max` are its bounds, and
`warnings` lists what the file has and 3lit left out: skeletons, animations and lights are not used, and the parts of
a model cannot be moved one by one.

A `.gltf` loads only if it holds its data itself. One that names other files is packed into a `.glb` with

```bash
node web/gltf2glb.mjs model.gltf model.glb
```

Meshes compressed with Draco are not read; those of meshopt (`EXT_meshopt_compression`) are.

What makes it fast:

- One mesh with many instances instead of many meshes.
- `setMatricesOf` once per frame for everything that moved: each call into WebAssembly costs a little.
- `setTint` for what blinks or fades. Another material means a new mesh.
- `setEnvironment` only when something changed.

## Drawing a three.js scene

```js
import { supported } from './js/3lit.js';
import { ThreeRenderer } from './js/three-3lit.js';

if (await supported()) {
  const r = await ThreeRenderer.create(newCanvas, { scene });
  r.setSize(innerWidth, innerHeight, devicePixelRatio);
  r.render(scene, camera);            // each frame, instead of renderer.render(scene, camera)
}
```

To add things that are not in the three.js scene, use the `Renderer` inside:

```js
const plane = await r.r.loadGltf('plane.glb');
r.r.setMatrix(plane, matrix);         // before r.render, which draws both in one picture
```

Depth, light and shadows are shared. Sun, fog and lamps come from the scene: the adapter calls `setEnvironment` and `setLights` itself, so do not call them there.

- The canvas has to be a new one: a canvas that has a WebGL context cannot be used for WebGPU.
- The adapter does not import three.js. It was tried with r160.
- Drawn: `Mesh` and `InstancedMesh`, `LOD`, visibility and layers, the standard, physical, phong, lambert and basic
  materials with their maps, vertex and instance colours, directional, hemisphere, ambient, point and spot lights, fog, a background colour.
  The strongest directional light is the sun; others are ignored.
- Not drawn: `ShaderMaterial`, points, lines, sprites, skeletons, morph targets. Changes made in `onBeforeCompile` have no effect.
  `r.report` lists what was left out.
- `describe(material, out, mesh)` is called for every material. Change `out` (a material of `js/3lit.js`) to translate a shader of
  your own, return `true` to have a `ShaderMaterial` drawn that way, or `false` to leave the mesh out.
- `environment(scene, env)` has the last word on what goes to `setEnvironment`, for example the colours of your own sky.
- Metal and smooth surfaces mirror the sky even without an `envMap`, so they look brighter than in a three.js scene that has none.
- Tone mapping and output settings of the `WebGLRenderer` are not taken over.

## Limits

- WebGPU only. Ask `supported()` and keep another renderer for browsers without it.
- Of the native renderer these are not in the JavaScript API yet: water and sea, clouds, grass, particles, skinning, the night sky,
  baked light, moving the parts of a glTF model, post-processing, reading the picture back.
- WebAssembly has no threads here: pipelines are made one after another while the scene loads.
- Simple materials (no roughness, no maps but the colour) are drawn by a shorter shader, `Tune::plain_materials`. It leaves out what
  this API cannot switch on anyway. In the native renderer it is off by default.

`Renderer::new_canvas` in `src/render.rs` is the Rust side, for applications written in Rust that run in the browser.
