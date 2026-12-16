# 3lit

A real-time 3D renderer for Rust, built on [wgpu](https://wgpu.rs).
You hand it scene data (parts, materials, images) and it draws frames to a window
or to an off-screen image. Apart from an optional glTF loader it does not read files,
and it knows nothing about physics, input, sound or UI: those stay in your application.

The crate is called `trilit` because crate names cannot start with a digit.

It runs on Windows (DX12, Vulkan), macOS (Metal) and Linux (Vulkan). It came out
of a flight simulator, so it is tuned for large outdoor scenes seen from the air
and for dense indoor scenes, at high frame rates.

## Features

- Sun with two shadow cascades (near and far), hemisphere sky light, exponential and linear fog
- Instancing with per-instance colours; automatic level-of-detail meshes (meshoptimizer)
- Static batching of small parts (`merge::merge_static`) and per-part culling (frustum, shadow, pixel size)
- Streaming: groups of parts upload over several frames within a time budget, nearest first
- Tree rendering: leaves, bark, and octahedral impostors baked on the GPU
- Water (lake and river shading with flow, foam and sun glints), near-camera grass, volumetric clouds
- GPU particles: a compute pass moves them (gravity, drag toward the wind, a floor plane), camera-facing or velocity-stretched quads draw them
- Shader extensions: append your own WGSL material, ground and surface hooks
- Optional copy of the opaque scene for refraction and heat-haze materials
- 2D overlay layer for any UI library (positions, colours and textures per frame)
- Headless rendering to PNG, GPU pass timings, automatic resolution scaling

## Quick start

```bash
cargo run --release --example hello_cube
cargo run --release --example headless_shot -- shot.png
```

Every example also takes `--shot file.png [--frames N] [--size WxH]` to render
without a window.

```rust
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Part, Scene};

let mut r = Renderer::new_headless((1280, 720), &Options::default())?;
let mut scene = Scene::default();               // empty outdoor scene, clear day
scene.parts.push(Part::new("box", verts, idx, Material::default(), vec![glam::Mat4::IDENTITY]));
r.set_scene(&scene);
let view = View { view_proj, eye, fwd, focus: eye, fov_y };  // focus = centre of the shadow box
r.frame(Some(&view), None, Some(std::path::Path::new("out.png")))?;
```

See `examples/headless_shot.rs` for the full version without helpers.

Conventions:

- World coordinates are ENU (x east, y north, z up), in metres, right-handed.
  Y-up assets (glTF, most engines, Three.js) convert with `trilit::axes`:
  `y_up_to_enu` for vertices and normals, `y_up_world` or `y_up_transform` for
  object transforms (the same rotation Blender applies on glTF import).
- Errors are `trilit::Error`, an enum you can match on (surface, adapter,
  device, worker thread, screenshot). It implements `std::error::Error`, and
  converts to `String` for code that reports errors as text.
- `View::view_proj` must be a reverse-Z infinite perspective
  (`Mat4::perspective_infinite_reverse_rh`).
- Colours in materials and lights are linear; overlay colours are sRGB with premultiplied alpha.
- Moving things are addressed by part handle: `part(name) -> PartId`, then
  `update_instances(id, offset, mats)` uploads only the changed range.

## Examples

All scenes are built in code; no asset files are needed.

| Example | Shows |
|---|---|
| `hello_cube` | A window and a spinning cube (`update_instances`) |
| `headless_shot` | Off-screen render to PNG using only the renderer API |
| `sky_fog` | Sky and fog through a day cycle (`set_lighting`) |
| `shadows` | Near and far shadow cascades with a moving sun |
| `instancing` | 20 000 cubes with per-instance colour |
| `streaming` | Tiles uploaded nearest first and dropped out of range (`add_group`, `remove_group`) |
| `lod_impostor` | 6000 trees that switch to baked impostors in the distance |
| `water_grass` | A lake and a river, with grass near the camera (`set_grass`) |
| `glass_heat` | Extension shader reading the scene copy: glass refraction and heat haze |
| `shader_ext` | A custom striped material and ground grid via a shader extension |
| `lights` | Coloured point lights and a sweeping flashlight with shadows at dusk (`set_lights`) |
| `particles` | A water jet with landing mist and drifting sparks (`add_particles`, `emit_particles`) |
| `gltf_view` | Opens a `.glb` / `.gltf` file (or the bundled demo) and orbits it, with its lights (`trilit::gltf`) |
| `overlay_ui` | 2D overlay with a live frame-time graph |

Every example also takes `--bench <seconds>`: it runs in a window without display sync and prints
the frame time and the GPU time of each pass.

![examples](docs/examples.jpg)

## API overview

| Module | Contents |
|---|---|
| `render::Renderer` | `new_window`, `start_window` (build on a worker thread), `new_headless`; `set_scene`, `clear_scene`, `frame`, `resize`, `set_scale`; part handles (`part`, `update_instances`, `update_instance_colors`, `add_part`, `remove_part`); streaming groups (`add_group`, `add_group_urgent`, `remove_group`, `group_state`, `set_upload_budget`); `set_lighting`, `set_lights`, `set_clouds`, `set_grass`, `set_scene_copy`; particles (`add_particles`, `emit_particles`, `advance_particles`, `set_particle_look`, `set_particle_forces`, `remove_particles`); `draw_stats`, `gpu_pass` |
| `scene` | `Scene`, `Part`, `Prim`, `Vertex`, `Material`, `Image`, `Env` (sun, sky, fog, shadows), `Light` and `Spot` (dynamic point and spot lights), `CloudNoise`, `GrassField`, `ImpBake` |
| `options` | `Options` (vsync, latency, quality, resolution scale, backends), `Tune` (feature switches; defaults are the normal behaviour), `Diag` (diagnostics, all off by default) |
| `particles` | `Spawn`, `Look` (size, colour, stretch, lit, additive), `Forces` (acceleration, wind, drag, floor), `ParticlesId` |
| `overlay` | `Frame`, `Vertex`, `Draw`, `TexId`, `TexWrite` |
| `ext` | `ShaderExt`, `ExtBinding`, `ExtData`: shader extensions (contract in `src/ext.rs`) |
| `world` | `PartId`, `PartDesc`, `GroupId`, `GroupDesc`, `GroupState`, `HIDDEN` |
| `axes` | ENU and Y-up conversion: `Y_UP_TO_ENU`, `ENU_TO_Y_UP`, `y_up_to_enu`, `y_up_world`, `y_up_transform` |
| `Error` | Error enum returned by renderer creation and `frame` |
| `merge`, `lod` | Static batching and level-of-detail building, run before `set_scene` |
| `gltf` | glTF 2.0 loading (feature `gltf`, on by default): `load`, `from_slice`, `Model::add_to`; lower level `read`, `Doc` |

Mode 0 is the general material that any ordinary model uses: base colour or
texture, metalness, emission, alpha cut or blend, double-sided, unlit. Modes 1
to 5 are built-in special cases you only use on purpose (tree leaves, tree
bark, height-map terrain, impostor, water). Extensions use mode 6 and above.

## Loading glTF

The `gltf` feature (on by default) reads `.glb` and `.gltf` files into parts, images and lights:

```rust
let model = trilit::gltf::load("model.glb")?;
for w in &model.warnings { eprintln!("{w}"); }   // features in the file that were skipped
let lights = model.lights_at(place);
model.add_to(&mut scene, place);                 // place: glam::Mat4
renderer.set_lights(&lights);
```

Each mesh becomes one part and every node using it one instance, already turned
from Y-up to Z-up. Loaders with their own rules (named nodes, material names, other
axes) use `gltf::read`, which returns the meshes, the node tree and the material names
(`Doc`, `Doc::baked`, `Doc::take_images`). Read: base colour factor and texture, vertex colours, metalness,
emission, alpha blend and cut, double-sided, unlit, point and spot lights
(`KHR_lights_punctual`), quantized attributes (`KHR_mesh_quantization`) and
texture transforms on the base colour texture. Not read yet: normal, occlusion,
metal-roughness and emissive textures, roughness, skins, morph targets, animation,
Draco and meshopt compression. Turn the feature off (`default-features = false`) to
fill `Scene` from your own loader; `axes` covers the axis change.

## Particles

A particle system is a fixed ring of slots on the GPU. Your code decides where particles are born;
the GPU moves and draws them:

```rust
let spray = renderer.add_particles(8192, Look { size: [0.05, 0.1], ..Look::default() },
                                   Forces { drag: 0.2, floor: Some((0.0, 0.0)), ..Forces::default() });
// every frame
renderer.emit_particles(spray, &spawns);   // &[Spawn { pos, vel, life, size }]
renderer.advance_particles(dt);
```

Spawns beyond the capacity overwrite the oldest particles. Systems outlive `set_scene`.

## Design rules

These keep tile-based GPUs (Apple) fast and cost nothing on desktop GPUs:

- No `discard` in opaque shaders. Alpha-cut materials draw a depth pre-pass,
  then shade only equal depth.
- No allocation inside a frame. Adding and removing parts happens between frames.
- MSAA is off by default on Metal, where the multisample targets cost a lot
  of tile memory and bandwidth. Turn it on with
  `Options { tune: Tune { msaa: Some(true), ..Default::default() }, .. }`.
  The scene copy (refraction, heat haze) currently needs MSAA off.

## Status

3lit is young and its API will change. Known gaps:

- Dynamic point and spot lights (up to 128 drawn per frame): up to 4 spot lights cast shadows
  (`Light::shadow`), point lights do not, water ignores them, there is no indirect light from them,
  and every pixel loops over all of them (no clustered culling yet), so keep the count small.
- Indoor scenes still take their main light from pre-baked lighting (`Scene::bake`).
- Water has no large ocean waves or shore foam yet.
- The glTF loader reads the general material only (no normal maps, no roughness) and no animation.
- Particles collide with one floor plane only, cannot spawn other particles on the GPU, are not sorted
  and are not softened where they meet surfaces. Dead slots still cost a little vertex work.

## Screenshots

![warehouse](docs/warehouse.jpg)
![city at 150 m](docs/city_150m.jpg)

Both scenes come from the flight simulator 3lit was built for (an indoor warehouse, and a virtual city seen from 150 m).

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
