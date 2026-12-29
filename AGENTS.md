# AGENTS.md — AI Coding Agent Reference for `3lit` (`trilit`)

This file gives AI coding agents (Antigravity, Claude Code, Codex, Cursor, etc.) the exact rules, API recipes, pitfalls, and verification workflow needed to build 3D applications, scenes, and engine features with `3lit` (`trilit`).

For a user-facing prompt playbook ("how to build what you want with an AI agent"), see [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

---

## 1. Non-Negotiable Conventions

1. **Crate name**: `trilit` (repo is `3lit`). Import as `use trilit::...;`.
2. **Coordinate system**: **ENU right-handed Z-up, metres** (`+X` east, `+Y` north, `+Z` up).
   - glTF / Three.js / Y-up assets are converted automatically by `trilit::gltf::load`.
   - For custom Y-up geometry or transforms, use `trilit::axes::{y_up_to_enu, y_up_world, y_up_transform}`.
3. **Camera projection**: `View::view_proj` **must** use reverse-Z infinite perspective:
   ```rust
   let proj = glam::Mat4::perspective_infinite_reverse_rh(fov_y, aspect, 0.1);
   let view_proj = proj * glam::Mat4::look_at_rh(eye, target, glam::Vec3::Z);
   ```
4. **Colour space**:
   - Material colours (`base`, `emissive`), `Light::color`, and `Env` sky/sun/fog colours are **linear RGB**.
   - 2D `overlay::Vertex::color` is **sRGB with premultiplied alpha**.
5. **Performance & GPU rules**:
   - **No heap allocations inside the per-frame render loop** (reuse `Vec`s for lights, instance matrices, particle spawns, and joint matrices).
   - **No `discard` in opaque shaders** (keeps Apple TBDR / Early-Z fast). Use `Material::cut > 0.0` for alpha-cut foliage/fences (runs a depth pre-pass automatically) or `blend: true` for translucency.
   - **MSAA is off by default on Metal**; enable explicitly via `opt.tune.msaa = Some(true)` if needed. `set_scene_copy(true)` works both with and without MSAA.

---

## 2. Minimal App Skeleton

```rust
use glam::{Mat4, Vec3};
use trilit::render::{Options, Post, Renderer, ToneMap, View};
use trilit::scene::{Env, Light, Material, Part, Probe, Scene};

let mut opt = Options::default();
opt.tune.scene_copy = true;         // enables water contact foam/absorption, soft particles, refraction
opt.tune.front_to_back = true;      // Early-Z opaque sorting
opt.tune.half_res_mist = true;      // half-res bilateral upsample for soft mist/smoke
opt.tune.post = Post {
    tone_map: ToneMap::Agx,         // None | Reinhard | Aces | Agx
    exposure: 1.0,
    bloom: 0.22,
    bloom_threshold: 0.95,
    fxaa: true,
};

let mut r = Renderer::new_headless((1280, 720), &opt)?; // or Renderer::new_window(...)
let mut sc = Scene::default();
sc.env = Some(Env::default());
// ... populate sc.parts, sc.images, sc.skins ...
r.set_scene(&sc);

// Optional environment features (call after set_scene):
r.set_wetness_level(Some(0.0));     // wet darkening + gloss 0..0.25 m above z = 0
r.set_probes(&[Probe { pos: [0.0, 0.0, 3.0], min: [-10.0, -10.0, 0.0], max: [10.0, 10.0, 8.0], margin: 4.0 }], 256);

// Per frame:
let view = View { view_proj, eye, fwd: (target - eye).normalize(), focus: target, fov_y };
r.set_lights(&lights);
r.frame(Some(&view), None, Some(std::path::Path::new("out.png")))?;
```

For interactive windowed demos with built-in `--shot`, `--bench`, `--size`, and `--frames` flags, follow `examples/common/mod.rs` and `examples/dusk_hangar.rs`.

---

## 3. Feature API Cheat-Sheet

| Goal | Exact API | Reference Example |
|---|---|---|
| Load `.glb` / `.gltf` with PBR, skins, lights | `trilit::gltf::load(path)?` → `model.add_to(&mut sc, mat)` | `examples/gltf_view.rs`, `examples/dusk_hangar.rs` |
| Mode 0 PBR material | `Material { base, roughness: 0.4, metal: 0.8, normal_map, mr_map, ao_map, emissive_map, .. }` | `examples/pbr_post_skin.rs` |
| Move objects per frame | `let id = r.part("name");` → `r.update_instances(id, 0, &mats);` | `examples/hello_cube.rs` |
| Dynamic lights (up to 128, 4 shadowed spots) | `r.set_lights(&[Light { pos, color, intensity, range, spot, shadow }])` | `examples/lights.rs`, `examples/dusk_hangar.rs` |
| Cached static spot shadows | `r.set_fixed_lights(&lights, tile_size)` | `tests/clustered_lights.rs` |
| Box-projected reflection probes | `r.set_probes(&[Probe { pos, min, max, margin }], 256)` | `examples/dusk_hangar.rs`, `tests/reflections.rs` |
| 3-cascade sun shadows | `Env { shadow: true, shadow_half: 35.0, shadow_half2: 140.0, shadow_half3: 450.0, .. }` | `examples/dusk_hangar.rs`, `tests/shadows3.rs` |
| Ray-traced sun shadows (experimental, fast GPUs) | `Tune { ray_shadows: true, .. }` at creation; `r.ray_shadows()` is `None` where the device cannot, `r.set_ray_shadows(false)` switches (recreate the renderer without it to also drop the shader cost). Solid still parts only; leaves, moving and skinned parts stay in the maps | `tests/ray_shadows.rs` |
| Lake / river water with contact foam & Beer-Lambert absorption | `Material { mode: 5, blend: true, swap: [1.0, 0.0], imp: [shallow_r, g, b, turbidity], .. }` + `opt.tune.scene_copy = true` + `r.water = [t, wind_x, wind_y]` | `examples/water_grass.rs`, `examples/dusk_hangar.rs` |
| Open sea with waves from your own formula | `r.set_sea(Some(&Sea { level, waves: vec![SeaWave::at(dir, k, omega, amp, phase, t, origin)], whitecaps, holes, .. }))` every frame + `opt.tune.scene_copy = true` + `r.water = [t, wind_x, wind_y]`; `Sea::height(x, y)` for things that float | `examples/open_sea.rs`, `tests/open_sea.rs` |
| Line where muddy and clear water meet | `Sea { front: Some(SeaFront { line, drift, .. }), .. }`; the other water lies to the left of `line`, `drift` = current × time | `examples/open_sea.rs --view front`, `tests/sea_front.rs` |
| Sandy beach wetted by the waves | `Material { sand: true, .. }` (with or without `ground`) with `Vertex::ext[0]` = share of sand and the mean colour in `Vertex::col`, plus `set_sea` | `examples/open_sea.rs --view swash`, `tests/sand.rs` |
| View from below a lake or pond | `r.set_underwater(Some(Underwater::lake(level, turbidity)))` (the open sea does it by itself) + `opt.tune.scene_copy = true` + `r.set_water_ssr(24)` for things in the surface | `tests/underwater.rs`, `examples/open_sea.rs --view below` |
| Loading without freezing the window | `r.warm_with(&scene, WarmExtra { fades: &parts_that_will_fade, sea: true })`, `Warm::run` on another thread, then `r.set_scene_warmed(&scene, warmed)` | `warm_tests` in `src/render.rs` |
| Shoreline / piling wetness band | `r.set_wetness_level(Some(water_z))` | `examples/dusk_hangar.rs` |
| Volumetric clouds | `r.set_clouds(Some(&CloudNoise { weather, shape, threshold }))` | `examples/dusk_hangar.rs` |
| Near-camera wind-animated grass | `r.set_grass(Some(&GrassField { .. }))` | `examples/water_grass.rs`, `examples/dusk_hangar.rs` |
| GPU particles (smoke, spray, refraction, sorting, depth collision) | `r.add_particles(cap, Look, Forces)` → `set_particle_sort`, `set_particle_depth_collision`, `emit_particles`, `advance_particles(dt)` | `examples/particles.rs`, `examples/dusk_hangar.rs` |
| Skeletal animation (GPU skinning) | `skin::Skin`, `skin::Clip`, `sk.pose(Some(&clip), t, true, &mut joints)` → `r.update_joints(id, &joints)` | `examples/pbr_post_skin.rs`, `examples/dusk_hangar.rs` |
| Custom WGSL material / ground hook | `Options { ext: Some(ShaderExt { .. }), .. }` (`mode >= 6`, `t_scene`/`t_sdepth` pre-declared) | `examples/shader_ext.rs`, `examples/glass_heat.rs` |
| Streaming world tiles | `r.add_group`, `r.remove_group`, `r.set_group_dither`, `r.set_upload_budget` | `examples/streaming.rs` |
| Browser (WebAssembly, WebGPU) | `node web/build.mjs`, then `web/js/3lit.js` (`Renderer.create`, `addMesh`, `render`) or `web/js/three-3lit.js` for a three.js scene; from Rust `Renderer::new_canvas`. No threads and no waiting for the GPU there | `web/README.md`, `web/examples/` |
| 2D HUD / UI overlay | `overlay::Frame { verts, idx, draws, writes }` passed to `r.frame(Some(&view), Some(&ov), None)` | `examples/overlay_ui.rs`, `examples/dusk_hangar.rs` |

---

## 4. Common Pitfalls & Exact Fixes

- **Material looks completely matte (no specular / no IBL)**:
  - `Material::roughness == 0.0` (the default) uses the legacy Lambert-only path. Set `roughness > 0.0` (e.g. `0.35`) or provide `mr_map` to enable Cook-Torrance GGX + IBL + probe reflections.
- **Water has a hard line against pilings/rocks, or soft/refractive particles don't fade**:
  - Enable `opt.tune.scene_copy = true` (or `r.set_scene_copy(true)`). Without it, `@group(2)` (`t_scene`, `t_sdepth`) is a 1×1 dummy texture.
- **Lamp bulbs / decals Z-fight or disappear behind fixture frames**:
  - Prefer making the actual lantern/dome glass primitive emissive (`mat.emissive = [2.4, 1.6, 0.7]`) rather than placing a separate sphere inside an opaque mesh.
  - For coplanar overlays or thin glass cages, set `Material::layer = 2..4` (proportional reverse-Z depth pull).
- **Smoke looks like uniform circular beads**:
  - Use `Look { soft: 0.5..0.8, .. }` (activates automatic random quad rotation + 2-octave procedural `vnoise` alpha erosion in `particles.wgsl`) and add deterministic jitter to spawn timing, position, velocity, life, and size.
- **High-poly glTF trees/props tank FPS**:
  - `trilit` builds automatic LODs via `meshopt` (`src/lod.rs`) for parts with `>= 1500` tris and `>= 40,000` total instanced tris.
  - Enable `opt.tune.front_to_back = true` and `opt.tune.half_res_mist = true`.
  - Keep `Part::instances` batched per mesh instead of creating one `Part` per instance.
- **Custom `ShaderExt` fails to compile**:
  - All 5 hooks (`ext_vs`, `ext_shade`, `ext_ground`, `ext_surface`, `ext_bare`) must be defined. `ext_pose` (bend vertices in every pass, shadows included) and `ext_ground_refl` are optional. If the hooks use `lp`, `ln` or `vo` only in modes other than 0 and 3, declare `const EXT_NO_PART_COORDS: bool = true;`: standard materials then hand over nine values less per vertex.
  - `@group(2) @binding(0) var t_scene` and `@group(2) @binding(1) var t_sdepth` are built into `shader.wgsl` — do not re-declare them with different names.

---

## 5. Verification Workflow for AI Agents

Always verify changes visually and quantitatively before finishing:

1. **Fast compile check**:
   ```bash
   cargo check --release --tests --examples
   ```
2. **Headless visual capture & inspection**:
   ```bash
   cargo run --release --example <name> -- --shot /tmp/preview.png --size 1280x720
   ```
   Open `/tmp/preview.png` and visually inspect lighting, contact edges, silhouettes, and reflections.
3. **Pass-by-pass GPU profiling** (e.g. `dusk_hangar`):
   ```bash
   cargo run --release --example dusk_hangar -- --bench-segments --save-segments /tmp/check --size 1280x720
   ```
   Check `shadow`, `scene`, `clouds`, `particles`, `light-cull`, `blit` ms and `1% low` FPS.
4. **Regression tests**:
   - CPU-only: `cargo test --lib --test gltf`
   - Full GPU & golden suite: `cargo test --release`
