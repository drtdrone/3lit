# 3lit

A real-time 3D renderer for Rust, built on [wgpu](https://wgpu.rs).
You hand it scene data (parts, materials, images) and it draws frames to a window
or to an off-screen image. It does not load files and knows nothing about physics,
input, sound or UI: those stay in your application.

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

- World coordinates are ENU (x east, y north, z up), in metres.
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
| `overlay_ui` | 2D overlay with a live frame-time graph |

![examples](docs/examples.jpg)

## API overview

| Module | Contents |
|---|---|
| `render::Renderer` | `new_window`, `start_window` (build on a worker thread), `new_headless`; `set_scene`, `clear_scene`, `frame`, `resize`, `set_scale`; part handles (`part`, `update_instances`, `update_instance_colors`, `add_part`, `remove_part`); streaming groups (`add_group`, `add_group_urgent`, `remove_group`, `group_state`, `set_upload_budget`); `set_lighting`, `set_clouds`, `set_grass`, `set_scene_copy`; `draw_stats`, `gpu_pass` |
| `scene` | `Scene`, `Part`, `Prim`, `Vertex`, `Material`, `Image`, `Env` (sun, sky, fog, shadows), `CloudNoise`, `GrassField`, `ImpBake` |
| `options` | `Options` (vsync, latency, quality, resolution scale, backends), `Tune` (feature switches; defaults are the normal behaviour), `Diag` (diagnostics, all off by default) |
| `overlay` | `Frame`, `Vertex`, `Draw`, `TexId`, `TexWrite` |
| `ext` | `ShaderExt`, `ExtBinding`, `ExtData`: shader extensions (contract in `src/ext.rs`) |
| `world` | `PartId`, `PartDesc`, `GroupId`, `GroupDesc`, `GroupState`, `HIDDEN` |
| `merge`, `lod` | Static batching and level-of-detail building, run before `set_scene` |

Material modes 0 to 5 belong to the renderer (standard, tree leaves, tree bark,
height-map terrain, impostor, water). Extensions use mode 6 and above.

## Design rules

These keep tile-based GPUs (Apple) fast and cost nothing on desktop GPUs:

- No `discard` in opaque shaders. Alpha-cut materials draw a depth pre-pass,
  then shade only equal depth.
- No allocation inside a frame. Adding and removing parts happens between frames.
- MSAA is off on Metal; the scene copy is available only without MSAA.

## Status

3lit is young and its API will change. Known gaps:

- Indoor scenes need pre-baked lighting (`Scene::bake`); there is no dynamic indoor light yet.
- Water has no large ocean waves or shore foam yet.
- Error messages are plain strings.

## Screenshots

![warehouse](docs/warehouse.jpg)
![city at 150 m](docs/city_150m.jpg)

Both scenes come from the flight simulator 3lit was built for (an indoor warehouse, and a virtual city seen from 150 m).

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
