# Building 3D Scenes & Apps with AI Agents in `3lit`

`3lit` (`trilit`) is designed to be **agent-friendly**: scenes are plain Rust data (`Scene`, `Part`, `Material`, `Light`, `Probe`), every example renders headlessly to PNG (`--shot`), and GPU pass timings (`--bench`) let an AI coding agent inspect its own visual output and optimize frame rates in a tight loop.

> **For AI agents**: read [AGENTS.md](../AGENTS.md) first for the exact API contract, coordinate rules, and common pitfalls.

---

## 1. Recommended Workflow with an AI Coding Agent

When asking an AI coding agent (Antigravity, Claude Code, Codex, Cursor, etc.) to build something in `3lit`, you get the best results in **4 short iterations**:

1. **Bootstrap the scene** — Name the setting, time of day, camera motion, and whether to use procedural meshes or real `.glb`/`.gltf` assets.
2. **Ask for a headless screenshot** — Tell the agent to run `--shot preview.png --size 1280x720` and inspect the image itself before reporting back.
3. **Polish visual details** — Point out specific artefacts (e.g. *"add contact foam around the dock pilings"*, *"make the hangar floor reflect the windows with `set_probes`"*, *"add organic jitter to the smoke"*).
4. **Profile & optimize** — Ask the agent to run `--bench` / `--bench-segments`, inspect the per-pass GPU times (`shadow`, `scene`, `clouds`, `blit`), and hit your target FPS without regressing visual quality.

---

## 2. Ready-to-Use Prompt Blueprints

Copy and adapt any of these prompts directly in your AI coding assistant.

### A. Outdoor Showcase Scene (Dusk / Dawn / Coastal / Forest)
```text
Create a new example `examples/coastal_lighthouse.rs` using `3lit` (`trilit`), following `AGENTS.md` and `examples/dusk_hangar.rs`:
- Setting: twilight rocky headland with a rotating lighthouse beacon, wooden dock, and calm sea.
- Enable `scene_copy = true`, `front_to_back = true`, `half_res_mist = true`, and AgX + bloom + FXAA post-processing.
- Use `mode: 5` water with contact foam & Beer-Lambert absorption, `set_wetness_level(Some(0.0))`, volumetric clouds, and a sweeping shadowed `Spot` light for the lighthouse beam.
- Render a 1280x720 headless screenshot with `--shot /tmp/lighthouse.png`, inspect it, fix any visual issues, and report the GPU pass times.
```

### B. Indoor Architectural / Warehouse / Studio Viewer
```text
Build an interactive indoor showroom in `examples/car_studio.rs` using `3lit`:
- Load `assets/my_car.glb` with `trilit::gltf::load` and place it on a glossy concrete studio floor (`roughness: 0.18`).
- Add overhead softbox area-style point lights (`set_lights`), 2 shadowed rim spotlights, and a box-projected reflection probe (`set_probes`, 256) fitted to the room so the ceiling lights reflect accurately on the car body and floor.
- Use `ToneMap::Agx`, subtle bloom (`0.18`), and an orbit camera. Verify with `--shot` and `cargo test --release`.
```

### C. Drone / Aircraft / Vehicle Simulator Renderer
```text
Build a real-time flight-view renderer module backed by `trilit::render::Renderer`:
- Use ENU Z-up coordinates and `Mat4::perspective_infinite_reverse_rh`.
- Configure 3-cascade sun shadows (`shadow_half: 30.0`, `shadow_half2: 140.0`, `shadow_half3: 500.0`) so close-up chases and 150 m overview shots stay sharp.
- Update moving aircraft/vehicles via `PartId` + `update_instances` with zero per-frame allocations.
- Add GPU particle exhaust/contrails (`add_particles` + `set_particle_sort`) and a 2D telemetry HUD via `overlay::Frame`.
- Benchmark with `--bench` and keep frame time under 16.6 ms (60+ fps).
```

### D. Custom Material / Post-Style Effect (`ShaderExt`)
```text
Add a custom `ShaderExt` (`mode: 6`) in `examples/thermal_glass.rs` following `examples/glass_heat.rs` and `src/ext.rs`:
- Sample the pre-declared `@group(2)` scene copy (`t_scene`, `t_sdepth`) to render a curved cockpit canopy with subtle refraction, Fresnel sky reflection, and raindrop streaks.
- Keep opaque draws free of `discard` and verify both with and without `msaa: Some(true)`.
```

### E. Importing External CC0 / glTF Assets Cleanly
```text
Replace the placeholder trees/buildings in `examples/my_scene.rs` with the `.glb`/`.gltf` files in `assets/my_kit/`:
- Check mesh bounding boxes, UV layer names, and triangle counts before placing instances.
- For lamp/lantern models, make the glass primitive emissive instead of placing a separate sphere inside an opaque housing.
- Batch repeated props into a single `Part` with many `instances` so automatic `meshopt` LODs and instanced culling activate.
- Render before/after screenshots and verify FPS with `--bench`.
```

---

## 3. Quality & Performance Checklist (What to Ask Your Agent to Verify)

When reviewing an agent-built scene, these 7 checks catch 95% of visual and performance issues:

| Check | What to look for | Fix in `3lit` |
|---|---|---|
| **Water edges** | Hard straight cut where water meets pilings, rocks, or shore | `opt.tune.scene_copy = true` + `r.set_wetness_level(Some(water_z))` |
| **Metallic / interior reflections** | Metals inside buildings look dull or reflect only sky | Add `r.set_probes(&[Probe { .. }], 256)` fitted to the space |
| **Flickering lights** | Small lamps or glints blink as the camera moves | Make lamp glass emissive + `Material::layer` on thin overlays (engine already applies Specular AA & 13-tap Karis bloom) |
| **Circular "beads" smoke** | Plume looks like evenly spaced discs | Set `Look::soft > 0.0` (enables rotation + 2-octave noise erosion) + jitter spawn interval, pos, vel, life, size |
| **Shadow cost (`shadow` ms)** | Shadow pass dominates GPU time | Batch instances so auto-LOD triggers; avoid tiny high-poly props with `cast` on |
| **Overdraw (`scene` ms)** | Heavy indoor/forest scenes drop FPS | Enable `opt.tune.front_to_back = true` and `opt.tune.half_res_mist = true` |
| **Regression safety** | Engine edits break existing features | Run `cargo test --release` (all golden, PBR, particle, probe, and shadow tests) |

---

## 4. Korean Quick-Start Prompt Examples (한국어 프롬프트 예시)

한국어로 에이전트에게 지시할 때도 `AGENTS.md`를 함께 언급하면 정확도가 크게 올라갑니다:

- **새 씬 만들기**:
  > "`AGENTS.md`와 `examples/dusk_hangar.rs`를 참고해서, 비 오는 밤 부두와 등대가 있는 `examples/rainy_pier.rs` 예제를 만들어줘. `scene_copy`, 수면 접안 거품, 젖은 표면, 반사 프로브(`set_probes`), AgX + 블룸을 켜고 `--shot`으로 스크린샷 찍어서 직접 확인한 뒤 문제없으면 보고해줘."
- **내 glTF 모델 띄우기**:
  > "`assets/my_drone.glb`를 `3lit`으로 불러오는 뷰어를 만들어줘. 바닥 반사 프로브와 스포트라이트 2개를 넣고, 프로펠러 파츠는 `update_instances`로 회전시켜줘. 1280×720 60fps 이상 나오는지 `--bench`로 측정해줘."
- **프레임 최적화**:
  > "`--bench`로 패스별 GPU 타임을 측정해서 가장 무거운 패스부터 최적화해줘. 전/후 FPS, 1% Low, 스크린샷 차이를 표로 비교하고 `cargo test --release`까지 통과시켜줘."
