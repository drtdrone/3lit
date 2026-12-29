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

- Sun with up to three shadow cascades (near, mid, ultra-far with 15% edge blending, fragment-free opaque shadow fast path, time-sliced far cascades) and an optional sharp map around one small object (`Renderer::set_shadow_detail`), optional hardware ray-traced sun shadows for solid parts that stand still (`Tune::ray_shadows`, experimental), hemisphere sky light, exponential and linear fog
- Dynamic point and spot lights (up to 128 per frame, up to 4 shadowed spots) culled per 16×9×24 frustum cluster (Clustered Forward+ compute pass), plus cached static spot shadows (`set_fixed_lights`)
- Mode 0 PBR materials: base colour, tangent-space normal maps (MikkTSpace vertex `TANGENT` or screen-space derivative fallback), metallic-roughness maps with Cook-Torrance GGX specular & Kaplanyan/Toksvig Specular AA, procedural sky IBL (prefiltered 64×64×5 mip cubemap + GGX BRDF LUT), box-projected reflection probes (`set_probes`; street lamps and lit windows included, captured again by themselves when the light changes with `set_probe_auto`), screen-space reflections on glossy surfaces from the previous frame (`set_glossy_ssr`), horizon haze that takes its colour from the sky, hides the draw limit and thins with height (`Env::haze`), ambient occlusion maps, and emissive maps
- Skeletal animation and GPU linear-blend skinning (`skin::Skin`, `skin::Clip`, `update_joints`), loaded directly from glTF skins and animations
- Instancing with per-instance colours; automatic level-of-detail meshes (meshoptimizer + foliage thinning), opaque front-to-back sorting (`Tune::front_to_back`), and optional GPU frustum culling (`Tune::gpu_cull`)
- Static batching of small parts (`merge::merge_static`) and per-part culling (frustum, shadow-texel, pixel size)
- Streaming: groups of parts upload over several frames within a time budget, nearest first
- Tree rendering: leaves, bark, leaf cards that thin out with distance without visible switching (`lod::card_lods`), and octahedral impostors baked on the GPU
- Water (lake and river shading with flow, depth-delta contact foam, soft water edges, Beer-Lambert shallow underwater absorption/refraction, shoreline wetness line via `set_wetness_level`, sun glints, dynamic light specular reflections, planar reflections of one water plane, given by height (`set_water_reflection`) or picked from the water in view at any height and tilt (`set_water_reflection_auto`), and screen-space reflections at any water height via `set_water_ssr`), near-camera grass, volumetric clouds (2×2 temporal checkerboard reprojection)
- Open sea (`Renderer::set_sea`): up to 32 sine waves whose directions, amplitudes and phases the caller gives each frame, so the drawn surface is the one a buoyancy model uses (mesh vertices within 1 cm of the formula out to 50 m); wind ripples, whitecaps on the crests, shallow water and foam along the shore (needs the scene copy), dry holes for hulls
- Surf: where the water is too shallow for their height the waves of the sea break; white water runs down the front of the crests and leaves lace that dissolves within seconds. By itself with `set_scene_copy(true)`; the surface keeps its height
- Two waters side by side (`Sea::front`): muddy water off a river mouth, or two currents that meet. Each has its own colour and turbidity (also from below the surface); the line between them is sharp, winds, moves with the current, and carries foam, from scattered bits to an unbroken line, and a ribbon of scum (`SeaFront::default()` = muddy river, `SeaFront::milky()` = milky blue green)
- Breaking waves that push a net of foam ashore, which thins out, breaks up and stays on the sand for a moment, water that turns jade with bubbles, and thin crests that let the sun through (`Sea::trails`)
- Rocks and cliffs in the sea (`Sea::rocks`): each crest that strikes throws up white water, and the backwash carries it out as foam. `SeaRocks::from_ground` makes the grid of distances from the height of your ground
- Foam after what is in the water: salt sets how much there is (`Sea::salinity`: fresh water has under half of the open sea's, brackish water most), dissolved organic matter how long it lasts (`Sea::organic`), and the fresh water of a `Sea::plume` counts by itself. Amounts after measured bubble counts and decay times, which the documentation of the fields names; how much sooner foam goes in fresh water is an estimate
- Seas round islands: wave height from place to place, no higher than the depth carries (`Sea::field`), swell that bends round reefs and into passages (`Sea::bend`), and clear water over white sand that turns turquoise with depth (`Sea::absorb`)
- River mouths (`Sea::mask`): the waves die down on their way into the river and the two surfaces run into each other instead of cutting through one another
- Muddy water of a river spreading over the sea (`Sea::plume`, and `Renderer::set_river_mud` for the river itself): brown at the mouth, then green, then blue green in swirling bands, bent by the current along the coast. How far it reaches, bends and has been carried comes from you; the renderer only draws it
- Sand (`Material::sand`, share per vertex): grains, shell bits, wind ripples and patches that fade to their mean with distance, and at an open sea a beach that follows the waves: a sheet of water, then sand full of water that mirrors the sky, then after 1 to 5 s air gets in and it turns matt, spot by spot; a drift line at the reach of the waves. Worked out from the wave formula, with no state kept
- View from below the water (by itself under the open sea, `Renderer::set_underwater` for lakes): light lost per colour along the view and with depth, the water's own glow (brightest toward the sun), shafts of sunlight, Snell's window with the world above bent into it, and around it the mirrored deep (things on screen with `set_water_ssr`). The shader code for it lives in a second set of pipelines, so views from above pay nothing
- GPU particles: a compute pass moves them (gravity, linear and quadratic drag toward the wind, jet breakup after a distance flown, up to 8 collision planes or rectangles, optional scene depth-buffer collision, splashes spawned on the GPU into up to 3 other systems), optional GPU bitonic back-to-front depth sorting, camera-facing or velocity-stretched quads draw only the live ones; random rotation + 2-octave procedural noise alpha erosion for organic smoke/mist, optional half-resolution bilateral-upsampled mist pass (`Tune::half_res_mist`), soft edges against surfaces, clear water drops that refract the scene behind them, reflect the sky and catch sun glints and rainbow colours
- Shader extensions: append your own WGSL material, ground and surface hooks
- Optional copy of the opaque scene for refraction, water absorption/contact foam, and heat-haze materials (works both with and without MSAA)
- Optional HDR post-processing pipeline (`options::Post`): 13-tap CoD:AW Karis-weighted quarter-res bloom, tone mapping (Reinhard, ACES, AgX), and FXAA
- Compressed textures (KTX2 / BC7 / BC5 / ASTC) alongside standard RGBA8 images
- 2D overlay layer for any UI library (positions, colours and textures per frame)
- Live screens: images that change while running, shown on surfaces (instrument panels, LCDs) or in the overlay, filled from the CPU, with overlay triangles, or by a second camera (a video feed)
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
| `instance_alpha` | Instances fading on their own: blended discs (alpha multiplies) and alpha-cut blades (per-pixel dither); thin marks blended in linear vs display space |
| `billboards` | Camera-facing quads at dusk: lamp glow sprites, a blinking beacon flare (instance alpha), upright smoke cards locked to their Z axis |
| `streaming` | Tiles uploaded nearest first and dropped out of range (`add_group`, `remove_group`) |
| `lod_impostor` | 6000 trees that switch to baked impostors in the distance |
| `water_grass` | A lake and a river, with grass near the camera (`set_grass`) |
| `open_sea` | A beach, an island, a barge in its dry hole and buoys riding the drawn waves (`set_sea`); `--view barge\|beach\|shore\|near\|sun\|high\|below\|up\|swash\|sand\|front\|line\|surf` (`surf`: waves breaking on the beach; `front`, `line`: where two waters meet; `below`, `up`: under water; `swash`, `sand`: on the beach) |
| `rocky_shore` | Waves striking a cliff, sea stacks and boulders: white water, foam carried out by the backwash (`Sea::rocks`), spray as GPU particles set off where the drawn waves hit. `--view stacks\|cliff\|boulders\|above\|drone`, `--water ocean\|brackish\|bloom\|fresh`, `--no-rocks` for an A/B |
| `clear_beach` | White sand under clear water with granite boulders: waves limited by the depth break, their foam drifts ashore and stays on the sand for a moment (`Sea::trails`, `Sea::field`, `Sea::absorb`, `Material::sand`). `--view shore\|edge\|above\|drone` |
| `ground_textures` | Sixteen seamless ground, rock and coral surfaces with normal maps, made for 3lit and free to use ([assets/ground](assets/ground/ASSETS.md)). `--view all\|near\|<name>`, `--flat` without the normal maps |
| `moon` | The moon at real size and distance from the ground and up close, with a surface map you supply (`set_moon_map`; for example the public NASA SVS CGI Moon Kit maps). Headless: writes four PNGs, no `--shot` |
| `glass_heat` | Extension shader reading the scene copy: glass refraction and heat haze |
| `reflection_cost` | Frame time of screen-space reflections (glossy floor, water) and of the planar water mirror on one scene, against none. Headless: prints a table, `--shots <dir>` writes PNGs, no `--shot` |
| `screen_cost` | Frame time of a delayed camera feed (640 × 360, 150 ms) on a controller screen, against none, with few and with many parts. Headless: prints a table, `--shots <dir>` writes PNGs and compares the feed with the same view drawn directly, no `--shot` |
| `skin_cost` | Frame time of a shoal of skinned fish, each in its own pose: a part per fish, one part per kind with a pose per instance, and bending in a shader hook |
| `shader_ext` | A custom striped material and ground grid via a shader extension |
| `lights` | Coloured point lights and a sweeping flashlight with shadows at dusk (`set_lights`) |
| `particles` | A clear water jet against a glass wall: refraction, wall splash into drops, floor splash into mist (`--sun behind` for the rainbow side) |
| `gltf_view` | Opens a `.glb` / `.gltf` file (or the bundled demo) and orbits it, with its lights (`trilit::gltf`) |
| `pbr_post_skin` | All-in-one showcase: 48 clustered dynamic lights over water, PBR normal/MR/AO/emissive maps, 3-bone GPU skinning, sorted/colliding particles, HDR bloom + ACES + FXAA |
| `bench_scene` | Stress benchmark combining all subsystems (3-cascade shadows, 128 clustered lights, IBL orbs, 48 PBR towers, 1,024 bollards, 16 skinned masts, sorted/colliding particles, water, HDR bloom/ACES/FXAA). Supports `--headless-bench <N>` and A/B flags (`--no-clusters`, `--no-ibl`, `--no-post`, `--no-bloom`, `--no-fxaa`, `--no-skin`, `--no-sort`, `--msaa`, `--lights <N>`) |
| `dusk_hangar` | Deterministic 18 s 3-segment showcase & benchmark («Dusk Lakeside Hangar & Pier») using real CC0 Poly Haven glTF models & 1k PBR textures ([ASSETS.md](assets/dusk_hangar/ASSETS.md)): high-altitude overview (A), low 3 m FPV water & lamp skim (B), and hangar close-up with seaplane, refracting spray, sorted smoke & skinned windsocks (C). Supports `--bench-segments`, `--save-segments <prefix>`, `--shot <file> --frame <N>`, and live FPS HUD |
| `overlay_ui` | 2D overlay with a live frame-time graph |
| `live_screens` | A drone's camera feed (640 × 360, 30 Hz, 150 ms delay through a ring of screens, with an OSD) shown on a controller screen in the overlay, and an attitude indicator drawn into an instrument panel in the scene. `--no-feed` for an A/B frame time |

Every example also takes `--bench <seconds>`: it runs in a window without display sync and prints
the frame time and the GPU time of each pass.

![rocky_shore demo](docs/rocky_shore.gif)

![clear_beach demo](docs/clear_beach.gif)

![dusk_hangar pier skim](docs/dusk_hangar.gif)

![dusk_hangar hangar close-up](docs/dusk_hangar_close.gif)

![pbr_post_skin showcase](docs/pbr_post_skin.gif)

![bench_scene stress benchmark](docs/bench_scene.gif)

![water_grass demo](docs/water_grass.gif)

![particles demo](docs/particles.gif)

![lights demo](docs/lights.gif)

![examples](docs/examples.jpg)

## API overview

| Module | Contents |
|---|---|
| `render::Renderer` | `new_window`, `start_window` (build on a worker thread), `new_headless`; `set_scene`, `clear_scene`, `frame`, `resize`, `set_scale`; part handles (`part`, `update_instances`, `update_instance_colors`, `update_instance_values` (two free values per instance for shader extensions), `update_instance_alpha` (fades blended, alpha-cut and alpha-to-coverage materials; below 0.5 no shadow), `add_part`, `remove_part`); skinning (`set_part_skin`, `set_part_palettes` (many poses in one part, each instance choosing its own), `update_instance_palettes`, `update_joints_of`, `update_joints`, `update_joints_at`, `joint_stats`; a removed part gives its joints back); streaming groups (`add_group`, `add_group_urgent`, `remove_group`, `group_state`, `set_group_dither` (screen-door cross-fade between two groups with complementary ranges, view and shadow passes, dithered pipeline variant only while fading), `set_upload_budget`); `set_lighting`, `set_lights`, `set_clouds`, `set_grass`, `set_scene_copy`, `set_post`; particles (`add_particles`, `emit_particles`, `advance_particles`, `set_particle_look`, `set_particle_forces`, `set_particle_planes`, `set_particle_splash`, `set_particle_sort`, `set_particle_depth_collision`, `remove_particles`); light points (`add_light_points`, `update_light_point_intensity`, `remove_light_points`); light pools (`add_light_pools`, `update_light_pool_intensity`, `remove_light_pools`); glow channels (`set_glow_gain`, `glow_gain`); `update_ext` (shader extension uniforms at run time); `draw_stats`, `gpu_pass` |
| `scene` | `Scene` (`skins` for skeletal rigs), `Part`, `Prim`, `Vertex`, `Material` (`roughness`, `normal_map`/`normal_scale`, `mr_map`, `ao_map`/`ao_strength`, `emissive_map`, `no_cast`, `no_receive`, `display`, `billboard` and the rest), `Image`, `Env` (sun, sky, fog, shadows; `night: Some(NightSky)` adds twilight and city glow, a generated star field with a limiting magnitude turning with `sky_rot`, the Milky Way, and the moon as an exact sphere at its real size and place, lit by the sun so its phase and a close view come out right, with an optional surface map (`Renderer::set_moon_map` with `moonmap::MoonMap`: equirectangular colour and heights for relief); a sun below the horizon (`Env::sun_above`) leaves only the hemisphere light), `Light` and `Spot` (dynamic point and spot lights), `CloudNoise`, `GrassField` (`mesh: Some(GrassMesh)` draws real-size grass mesh clumps in their own vertex colours instead of the procedural lawn), `ImpBake` |
| `skin` | `Skin`, `JointNode`, `Clip`, `Channel`, `ChannelPath`, `Interp`, `pack_skin_ext` (skeletal hierarchy evaluation & GPU skinning helpers) |
| `options` | `Options` (vsync, latency, quality, resolution scale, backends, `max_joints`), `Tune` (feature switches: `shadow_far_hz` (smallest redraw rate of the far shadow cascades), `ray_shadows` (sun shadows of still solid parts by hardware rays; off by default), `light_clusters`, `pbr`, `ibl`, `skinning`, `particle_sort`, `particle_depth_collision`, `post`, etc.), `Post`, `ToneMap` (`None`, `Reinhard`, `Aces`, `Agx`), `Diag` (diagnostics, all off by default) |
| `lightpoints` | `LightPoint` (position, colour, glow radius in metres, smallest radius in pixels, optional axis with cone and axis gain, far dimming floor, `star`: a strobe flash that grows with the intensity and throws rays along the screen axes), `LightPointsId` |
| `lightpools` | `LightPool` (centre, normal, radius, colour, intensity), `LightPoolsId`: additive squares lying under lamps with a Gaussian falloff, pulled over the surface they lie on, skipped while their glow channel is at 0 |
| `particles` | `Spawn`, `Look` (size, colour, stretch, lit, additive, soft, refract), `Forces` (acceleration, wind, linear drag, quadratic drag, floor, optional `Breakup`), `Breakup` (distance flown, drag share before it, sideways kick), `Plane` (point, normal, bounce, friction, optional rectangle, splash), `Splash` (target system, mean count, speed share, spread, reflected or along the surface, speed off the surface, start radius, life, size; `Splash::new`), `MAX_PLANES`, `MAX_SPLASH`, `ParticlesId` |
| `overlay` | `Frame`, `Vertex`, `Draw`, `TexId`, `TexWrite` |
| `screens` | `ScreenId` (live screens; see [Live screens](#live-screens)) |
| `ext` | `ShaderExt`, `ExtBinding`, `ExtData`: shader extensions (contract in `src/ext.rs`) |
| `world` | `PartId`, `PartDesc`, `GroupId`, `GroupDesc`, `GroupState`, `HIDDEN` |
| `axes` | ENU and Y-up conversion: `Y_UP_TO_ENU`, `ENU_TO_Y_UP`, `y_up_to_enu`, `y_up_world`, `y_up_transform` |
| `Error` | Error enum returned by renderer creation and `frame` |
| `merge`, `lod` | Static batching and level-of-detail building, run before `set_scene` |
| `gltf` | glTF 2.0 loading (feature `gltf`, on by default): `load`, `from_slice`, `Model::add_to`; lower level `read`, `Doc` |

Mode 0 is the general material that any ordinary model uses: base colour or
texture, roughness and metalness (with optional metallic-roughness, normal,
ambient occlusion and emissive textures and Cook-Torrance GGX specular),
emission, alpha cut or blend, double-sided, unlit. When all PBR map slots are
`None` and `roughness == 0.0`, Mode 0 runs the lightweight Lambert-only path
for full backward compatibility. Modes 1 to 5 are built-in special cases you
only use on purpose (tree leaves, tree bark, height-map terrain, impostor,
water). Extensions use mode 6 and above.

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
(`Doc`, `Doc::baked`, `Doc::take_images`). Read: base colour factor and texture,
normal maps (`normalTexture`), metallic-roughness maps (`metallicRoughnessTexture`),
ambient occlusion maps (`occlusionTexture`), emissive maps (`emissiveTexture`),
vertex colours, vertex tangents (`TANGENT`), metalness, roughness, emission, alpha blend and cut, double-sided,
unlit, point and spot lights (`KHR_lights_punctual`), skins (`JOINTS_0`, `WEIGHTS_0`,
inverse bind matrices), keyframe animations (`Translation`, `Rotation`, `Scale`),
quantized attributes (`KHR_mesh_quantization`), meshopt compression (`EXT_meshopt_compression`),
and `KHR_texture_transform` across base colour and PBR textures. Not read yet: morph targets and
Draco compression. Turn the feature off (`default-features = false`) to fill `Scene` from your own loader;
`axes` covers the axis change.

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

Collisions and splashes run on the GPU. A plane kills (bounce 0) or bounces the particles that cross it
from the front; with a rectangle it only catches inside it. A plane marked `splash` throws new
particles into another system, in a cone around the reflected direction:

```rust
renderer.set_particle_planes(jet, &[Plane { point: wall_point, normal: [-1.0, 0.0, 0.0], bounce: 0.0,
    friction: 0.0, rect: Some(([0.0, 0.0, 1.0], 12.0, 3.0)), splash: true }]);
renderer.set_particle_splash(jet, &[Splash { count: 2.4, speed: [0.15, 0.3], spread: 0.9,
    life: [0.8, 2.0], size: [0.6, 1.4], ..Splash::new(drops) }]);
```

`Look::soft` fades particles where they meet surfaces. `Look::refract` turns them into clear water
drops: they bend the scene behind them, reflect the sky at grazing angles and catch the sun
(front reflection, light through the drop, and one internal reflection split into three colours, which
gives the rainbow near 42° when the sun is behind the camera). Both read the scene copy, so call
`set_scene_copy(true)` once. For dense alpha-blended smoke or mist, call `set_particle_sort(id, true)`
for GPU bitonic back-to-front sorting, and `set_particle_depth_collision(id, restitution)` (`> 0` bounce,
`< 0` kill, requires `set_scene_copy(true)`) to collide particles against arbitrary opaque scene geometry.

## Live screens

A screen is an image of a fixed size that changes while running: an instrument panel, the LCD of a
vehicle, or the screen of a radio controller showing the drone's camera.

```rust
let panel = r.add_screen([256, 256]);
// A material shows it: emissive map of a lit surface (glass reflections still fall on it), colour image of an unlit one
let mat = Material { base: [0.02, 0.02, 0.02, 1.0], emissive: [1.0; 3], roughness: 0.25, screen: Some(panel), ..Default::default() };
// Fill it every frame, before `frame`, in any mix of:
r.write_screen(panel, [0, 0], [256, 256], &rgba);         // pixels from a 2D canvas library
r.draw_screen(panel, ui_frame, Some([0.0; 3]));           // overlay triangles (same contract as the main overlay)
r.render_screen(feed, &fpv_view);                         // the scene from a second camera
// Show it in the main overlay, copy it, or read it back
r.screen_in_overlay(feed, TexId(2));
r.copy_screen(ring[k], feed);                             // a delayed frame from a ring of screens
let rgba = r.read_screen(feed);                           // waits for the GPU
```

`render_screen` shares the main view's sun shadow maps and picked lights, and selects LOD levels and
culls for its own camera. It leaves out what belongs to the main camera (grass, volumetric clouds,
particles, refraction copies) and applies the main view's exposure and tone mapping without bloom or
FXAA. The scene is drawn into the screen's own image and then copied, so a panel showing the screen can
be seen by the camera that fills it. Each fill call submits its own GPU work.

Measured cost of a 640 × 360 feed every second frame in `dusk_hangar --bench-segments --wall --feed`
(2026-12-21, Apple M6, Metal, 1280 × 720, MSAA off): +0.66 to +0.73 ms per frame, about 1.4 ms per feed frame.

## Post-processing

Post-processing is off by default so linear values pass straight to the sRGB surface as before.
Enabling any stage in `Options::tune.post` routes the scene through an HDR `Rgba16Float` target and runs
Bloom → Tone Mapping → FXAA in the Blit pass (also adjustable at runtime with `Renderer::set_post`):

```rust
use trilit::render::{Options, Post, ToneMap};

let mut opt = Options::default();
opt.tune.post = Post {
    tone_map: ToneMap::Aces, // None, Reinhard, Aces, Agx
    exposure: 1.0,
    bloom: 0.2,
    bloom_threshold: 1.0,
    fxaa: true,
};
```

`exposure` multiplies the whole HDR picture (sky, particles and lights alike) before tone mapping, so night scenes
can lower exposure instead of dimming each light. Exposure 1 with no other stage keeps the post pass off and the
picture bit-identical. The HDR target is picked when the renderer is made: to change exposure at runtime with full
range, create it with post active (for example `exposure: 1.0002`, within one 8-bit step of exposure 1).

## Design rules

These keep tile-based GPUs (Apple) fast and cost nothing on desktop GPUs:

- No `discard` in opaque shaders. Alpha-cut materials draw a depth pre-pass,
  then shade only equal depth.
- No allocation inside a frame. Adding and removing parts happens between frames.
- MSAA is off by default on Metal, and in browsers on Apple GPUs, phones and tablets, where the multisample targets cost a lot
  of tile memory and bandwidth. Turn it on with
  `Options { tune: Tune { msaa: Some(true), ..Default::default() }, .. }`.
  The scene copy (refraction, heat haze, soft particles) works with MSAA enabled
  as well (resolving multisampled depth automatically).

## In the browser

[`web/`](web/README.md) builds the renderer to WebAssembly (WebGPU) and gives it two JavaScript interfaces: an API of its own
(`web/js/3lit.js`), and an adapter that draws an existing three.js scene (`web/js/three-3lit.js`). It is an early version with
meshes, materials, lights, sky, fog and shadows; the [limits](web/README.md#limits) say what is missing.

```js
const r = await Renderer.create(canvas);
const box = r.addMesh({ positions, normals, indices, material: { color: [0.8, 0.3, 0.2] } });
r.render({ position: [5, 3, 8], target: [0, 0, 0] });
```

## Building with AI Agents

`3lit` includes dedicated documentation for AI coding agents (Antigravity, Claude Code, Codex, Cursor, etc.) and for users building 3D scenes or apps with them:

- **[AGENTS.md](AGENTS.md)** — Compact technical reference for AI agents: coordinate & reverse-Z rules, minimal app skeleton, feature API cheat-sheet, common pitfalls, and the headless `--shot` / `--bench` / `cargo test` verification loop.
- **[docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md)** — Practical guide and ready-to-use prompt blueprints (English & Korean) for building outdoor scenes, indoor studios, flight/vehicle simulators, glTF viewers, and custom `ShaderExt` effects with an AI agent.

## Status

3lit is young and its API will change. Remaining known gaps:

- Dynamic point and spot lights (up to 128 drawn per frame, clustered per 16×9×24 frustum grid):
  up to 4 spot lights cast shadows (`Light::shadow`); omnidirectional point-light shadows and
  indirect bounce from dynamic lights are not implemented yet.
- Indoor scenes still take their main light from pre-baked lighting (`Scene::bake`).
- Planar water reflections mirror one plane at a time (other water falls back to screen-space reflections or the sky colour) and hold no grass, particles or volumetric clouds.
- Screen-space reflections (`set_water_ssr`) are for water only; they miss what is off screen or hidden, and objects thinner than a ray step break up.
- From below the water, the picture changes over as a whole when the camera passes the surface (no waterline across the lens), and volumetric clouds are missing from Snell's window.
- The open sea's waves do not steepen, turn or break toward a shore, and hull holes are rectangles. Shore foam and shallow colour need `set_scene_copy(true)`.
- The glTF loader does not read morph targets or Draco compression yet.

## Testing & Requirements

- **MSRV**: Rust **1.82+** (edition 2021).
- **CPU-only unit & loader tests** (no GPU required):
  ```bash
  cargo test --lib --test gltf
  ```
- **Full GPU integration & golden tests** (requires a hardware GPU or software adapter such as WARP/lavapipe):
  ```bash
  cargo test --release
  ```
- **Windows DX12 shader compiler**: wgpu falls back to FXC, which recompiles the large scene shader for every
  pipeline and can make startup take minutes. Ship `dxcompiler.dll` from
  [DirectXShaderCompiler](https://github.com/microsoft/DirectXShaderCompiler/releases) v1.8.2502 or newer next to
  the executable and wgpu uses DXC automatically (an older DLL makes DX12 fail to start). `Renderer::info` ends with
  the compiler in use on DX12. Vulkan is unaffected.

## Screenshots

![warehouse](docs/warehouse.jpg)
![city from above the viaduct](docs/city_viaduct.jpg)
![glass towers on both sides of the viaduct](docs/city_glass.jpg)

The scenes come from the flight simulator 3lit was built for (an indoor warehouse, and a virtual city with an elevated road).
The city was taken with the development version: the surroundings mirrored in near glass are not in this repository yet.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Third-party notices are in [THIRD_PARTY.md](THIRD_PARTY.md).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
