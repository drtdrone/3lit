//! 3lit in the browser. This is the thin core that js/3lit.js wraps: numbers and typed arrays in, frames out.
//! Use the JavaScript API; the functions here may change with it.
#![cfg(target_arch = "wasm32")]
mod cpp;
use glam::{Mat4, Vec3};
use serde_json::Value;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Image, Light, Material, Part, Scene, Spot, Vertex};
use trilit::world::PartId;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|i| web_sys::console::error_1(&format!("3lit: {i}").into())));
}

fn num(v: &Value, d: f32) -> f32 { v.as_f64().map_or(d, |x| x as f32) }
fn v3(v: &Value, d: [f32; 3]) -> [f32; 3] { if v.is_array() { [num(&v[0], d[0]), num(&v[1], d[1]), num(&v[2], d[2])] } else { d } }
fn yes(v: &Value, d: bool) -> bool { v.as_bool().unwrap_or(d) }

#[wasm_bindgen]
pub struct Core { r: Renderer, parts: Vec<Option<PartId>>, /** Meshes of a glTF file, each with the places of its nodes in the model */ models: Vec<Option<Vec<(PartId, Vec<Mat4>)>>>, yup: bool, env: Env }

#[wasm_bindgen]
impl Core {
    /// Opens WebGPU on the canvas. `opts` is JSON (see js/3lit.js)
    pub async fn create(canvas: web_sys::HtmlCanvasElement, w: u32, h: u32, dpr: f32, opts: String) -> Result<Core, JsValue> {
        let j: Value = serde_json::from_str(&opts).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut o = Options { quality: j["quality"].as_str().unwrap_or("auto").into(), scale: num(&j["scale"], 1.0), vsync: true, ..Default::default() };
        o.tune.msaa = j["msaa"].as_bool();
        o.tune.plain_materials = true; // nothing this API can set needs the long way
        for p in j["wgslPatches"].as_array().into_iter().flatten() { o.diag.wgsl_patches.push((p[0].as_str().unwrap_or_default().into(), p[1].as_str().unwrap_or_default().into())); }
        let f = &j["features"];
        let t = &mut o.tune;
        for (k, v) in [("pbr", &mut t.pbr), ("skyReflections", &mut t.ibl), ("lightClusters", &mut t.light_clusters), ("shadows", &mut t.shadows), ("frontToBack", &mut t.front_to_back), ("materialPipelines", &mut t.material_pipelines), ("plainMaterials", &mut t.plain_materials)] { *v = yes(&f[k], *v); }
        o.tune.shadow_size = j["shadowSize"].as_u64().map(|v| v as u32);
        let mut r = Renderer::new_canvas(canvas, (w, h), dpr, &o).await.map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut env = Env::default();
        let s = &j["shadow"];
        env.shadow = yes(&s["on"], true);
        env.shadow_half = num(&s["near"], env.shadow_half);
        env.shadow_half2 = num(&s["mid"], env.shadow_half2);
        env.shadow_far = num(&s["depth"], env.shadow_far);
        r.set_scene(&Scene { env: Some(env.clone()), ..Default::default() });
        Ok(Core { r, parts: vec![], models: vec![], yup: j["up"].as_str() != Some("z"), env })
    }

    pub fn add_image(&mut self, w: u32, h: u32, rgba: Vec<u8>) -> Result<u32, JsValue> {
        if w == 0 || h == 0 || rgba.len() != (w * h * 4) as usize { return Err(JsValue::from_str("addImage: rgba must hold width x height x 4 bytes")); }
        Ok(self.r.add_image(&Image { w, h, rgba }))
    }
    pub fn remove_image(&mut self, id: u32) { self.r.remove_image(id); }

    /// Empty arrays = not given. `mats` = column-major matrices, one per instance. Returns the mesh number
    #[allow(clippy::too_many_arguments)]
    pub fn add_mesh(&mut self, name: String, pos: &[f32], nrm: &[f32], uv: &[f32], col: &[f32], idx: Vec<u32>, mats: &[f32], icol: &[f32], material: String, lod: bool) -> Result<u32, JsValue> {
        let bad = |m: &str| JsValue::from_str(&format!("addMesh {name}: {m}"));
        let n = pos.len() / 3;
        if n == 0 || pos.len() % 3 != 0 || nrm.len() != n * 3 { return Err(bad("positions and normals need three numbers per vertex")); }
        if !uv.is_empty() && uv.len() != n * 2 { return Err(bad("uvs need two numbers per vertex")); }
        if !col.is_empty() && col.len() != n * 4 { return Err(bad("colors need four numbers per vertex")); }
        if mats.is_empty() || mats.len() % 16 != 0 { return Err(bad("matrices need sixteen numbers per instance")); }
        if !icol.is_empty() && icol.len() != mats.len() / 16 * 3 { return Err(bad("instanceColors need three numbers per instance")); }
        if idx.len() % 3 != 0 || idx.iter().any(|&i| i as usize >= n) { return Err(bad("index outside the vertices")); }
        let j: Value = serde_json::from_str(&material).map_err(|e| bad(&e.to_string()))?;
        let ax = |a: &[f32], i: usize| if self.yup { [a[i], -a[i + 2], a[i + 1]] } else { [a[i], a[i + 1], a[i + 2]] };
        let verts = (0..n).map(|i| Vertex { pos: ax(pos, i * 3), nrm: ax(nrm, i * 3), uv: if uv.is_empty() { [0.0; 2] } else { [uv[i * 2], uv[i * 2 + 1]] },
            col: if col.is_empty() { [1.0; 4] } else { [col[i * 4], col[i * 4 + 1], col[i * 4 + 2], col[i * 4 + 3]] }, ext: [0.0; 4] }).collect();
        let mut part = Part::new(&name, verts, idx, mat_of(&j), self.mats(mats));
        part.lod_auto = lod;
        if !icol.is_empty() { part.icol = Some(icol.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()); }
        let id = self.r.add_part_shared(part).ok_or_else(|| bad("nothing to draw"))?;
        match self.parts.iter().position(|p| p.is_none()) {
            Some(k) => { self.parts[k] = Some(id); Ok(k as u32) }
            None => { self.parts.push(Some(id)); Ok(self.parts.len() as u32 - 1) }
        }
    }
    pub fn remove_mesh(&mut self, mesh: u32) { if let Some(id) = self.parts.get_mut(mesh as usize).and_then(|p| p.take()) { self.r.remove_part(id); } }

    /// A .glb (or a .gltf that holds everything itself). `mats` = one matrix for each copy. Returns JSON: number, names of the meshes, bounds, warnings
    pub fn add_model(&mut self, name: String, bytes: &[u8], mats: &[f32], lod: bool) -> Result<String, JsValue> {
        let bad = |m: &str| JsValue::from_str(&format!("loadGltf {name}: {m}"));
        if mats.is_empty() || mats.len() % 16 != 0 { return Err(bad("matrices need sixteen numbers per copy")); }
        let mut m = trilit::gltf::from_slice(bytes, None, &name, Default::default()).map_err(|e| JsValue::from_str(&e.to_string()))?;
        if !m.skins.is_empty() || !m.clips.is_empty() { m.warnings.push("skeletons and animations are not played".into()); }
        if !m.lights.is_empty() { m.warnings.push(format!("{} lights ignored", m.lights.len())); }
        let images: Vec<usize> = m.images.iter().map(|i| self.r.add_image(i) as usize).collect();
        let places = self.mats(mats);
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (mut names, mut made) = (vec![], vec![]);
        for mut p in m.parts {
            for pr in &mut p.prims {
                for slot in [&mut pr.mat.image, &mut pr.mat.normal_map, &mut pr.mat.mr_map, &mut pr.mat.ao_map, &mut pr.mat.emissive_map] { if let Some(i) = slot { *i = images[*i]; } }
                for n in &p.instances { for v in &pr.verts { let q = n.transform_point3(v.pos.into()); lo = lo.min(q); hi = hi.max(q); } }
            }
            let nodes = std::mem::take(&mut p.instances);
            p.instances = places.iter().flat_map(|w| nodes.iter().map(move |n| *w * *n)).collect();
            p.lod_auto = lod;
            names.push(p.name.clone());
            if let Some(id) = self.r.add_part_shared(p) { made.push((id, nodes)); }
        }
        for i in images { self.r.remove_image(i as u32); } // the parts keep what they use
        if made.is_empty() { return Err(bad("nothing to draw")); }
        // Bounds in the axes of the caller
        let (min, max) = if self.yup { ([lo.x, lo.z, -hi.y], [hi.x, hi.z, -lo.y]) } else { (lo.to_array(), hi.to_array()) };
        let k = match self.models.iter().position(|p| p.is_none()) { Some(k) => { self.models[k] = Some(made); k } None => { self.models.push(Some(made)); self.models.len() - 1 } };
        Ok(serde_json::json!({ "id": k, "copies": places.len(), "names": names, "min": min, "max": max, "warnings": m.warnings }).to_string())
    }
    pub fn remove_model(&mut self, model: u32) { for (id, _) in self.models.get_mut(model as usize).and_then(|m| m.take()).into_iter().flatten() { self.r.remove_part(id); } }
    /// Matrices of the copies from `first` on
    pub fn set_model_matrices(&mut self, model: u32, first: u32, mats: &[f32]) {
        let places = self.mats(mats);
        for (id, nodes) in self.models.get(model as usize).into_iter().flatten().flatten() {
            let m: Vec<Mat4> = places.iter().flat_map(|w| nodes.iter().map(move |n| *w * *n)).collect();
            self.r.update_instances(*id, first * nodes.len() as u32, &m);
        }
    }
    /// Colour and opacity of one copy
    pub fn set_model_tint(&mut self, model: u32, copy: u32, c: &[f32]) {
        for (id, nodes) in self.models.get(model as usize).into_iter().flatten().flatten() {
            let n = nodes.len();
            self.r.update_instance_colors(*id, copy * n as u32, &vec![[c[0], c[1], c[2]]; n]); self.r.update_instance_alpha(*id, copy * n as u32, &vec![c[3]; n]);
        }
    }

    /// Matrices of the instances from `first` on
    pub fn set_matrices(&mut self, mesh: u32, first: u32, mats: &[f32]) { if let Some(id) = self.id(mesh) { let m = self.mats(mats); self.r.update_instances(id, first, &m); } }
    /// One matrix each for many instances in one call: `at` = pairs (mesh, instance)
    pub fn set_matrices_of(&mut self, at: &[u32], mats: &[f32]) {
        for (a, m) in at.chunks_exact(2).zip(mats.chunks_exact(16)) { if let Some(id) = self.id(a[0]) { let m = self.mats(m); self.r.update_instances(id, a[1], &m); } }
    }
    pub fn set_colors(&mut self, mesh: u32, first: u32, cols: &[f32]) {
        if let Some(id) = self.id(mesh) { let c: Vec<[f32; 3]> = cols.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(); self.r.update_instance_colors(id, first, &c); }
    }

    /// Colour and opacity (0..1, blended materials) of single instances, times those of the material: `at` = pairs (mesh, instance), `rgba` = four each
    pub fn set_tints_of(&mut self, at: &[u32], rgba: &[f32]) {
        for (a, c) in at.chunks_exact(2).zip(rgba.chunks_exact(4)) {
            if let Some(id) = self.id(a[0]) { self.r.update_instance_colors(id, a[1], &[[c[0], c[1], c[2]]]); self.r.update_instance_alpha(id, a[1], &[c[3]]); }
        }
    }

    /// Sun, sky and fog. What the JSON leaves out stays as it was
    pub fn set_environment(&mut self, json: String) -> Result<(), JsValue> {
        let j: Value = serde_json::from_str(&json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut e = self.env.clone();
        if j["sunDir"].is_array() { e.sun_dir = self.axis(v3(&j["sunDir"], [0.0; 3])); }
        e.sun = v3(&j["sun"], e.sun); e.hemi_sky = v3(&j["skyLight"], e.hemi_sky); e.hemi_ground = v3(&j["groundLight"], e.hemi_ground);
        e.zenith = v3(&j["zenith"], e.zenith); e.horizon = v3(&j["horizon"], e.horizon); e.sun_disc = v3(&j["sunDisc"], e.sun_disc); e.sun_visible = num(&j["sunVisible"], e.sun_visible);
        e.cloud = v3(&j["cloud"], e.cloud);
        e.macro_lo = v3(&j["macroLow"], e.macro_lo); e.macro_hi = v3(&j["macroHigh"], e.macro_hi);
        if j.get("fog").is_some() {
            let f = &j["fog"];
            e.fog = v3(&f["color"], e.fog);
            if f["density"].is_number() { e.fog_mode = 2; e.fog_a = num(&f["density"], 0.0); }
            else if f["far"].is_number() { e.fog_mode = 1; e.fog_a = num(&f["near"], 0.0); e.fog_b = num(&f["far"], 1000.0); }
            else { e.fog_mode = 0; }
        }
        self.r.set_lighting(&e);
        self.env = e;
        Ok(())
    }

    /// Point and spot lights, 16 numbers each: position, colour, intensity, range, is spot, direction, inner and outer angle, shadow, 0
    pub fn set_lights(&mut self, v: &[f32]) {
        let l: Vec<Light> = v.chunks_exact(16).map(|a| Light { pos: self.axis([a[0], a[1], a[2]]), color: [a[3], a[4], a[5]], intensity: a[6], range: a[7],
            spot: (a[8] > 0.5).then(|| Spot { dir: self.axis([a[9], a[10], a[11]]), inner: a[12], outer: a[13] }), shadow: a[14] > 0.5 }).collect();
        self.r.set_lights(&l);
    }

    /// Draws one frame. `cam` = position, direction, up, focus (centre of the shadows), vertical field of view in radians, aspect, near
    pub fn render(&mut self, cam: &[f32]) -> Result<(), JsValue> {
        if cam.len() < 15 { return Err(JsValue::from_str("render: camera")); }
        let p = |i: usize| Vec3::from(self.axis([cam[i], cam[i + 1], cam[i + 2]]));
        let (eye, fwd, up, focus) = (p(0), p(3).normalize_or(Vec3::Y), p(6).normalize_or(Vec3::Z), p(9));
        let view_proj = Mat4::perspective_infinite_reverse_rh(cam[12], cam[13], cam[14].max(1e-3)) * Mat4::look_to_rh(eye, fwd, up);
        self.r.frame(Some(&View { view_proj, eye, fwd, focus, fov_y: cam[12] }), None, None).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn resize(&mut self, w: u32, h: u32) { self.r.resize(w, h); }
    pub fn set_scale(&mut self, scale: f32, dpr: f32) { self.r.set_scale(scale, dpr); }

    /// GPU milliseconds of a recent frame (NaN = not known), then draw calls, those for shadows, meshes and their pieces
    pub fn stats(&self) -> Vec<f64> { let (a, b, c, d) = self.r.draw_stats(); vec![self.r.gpu_ms as f64, a as f64, b as f64, c as f64, d as f64] }
    /// GPU milliseconds of each pass as JSON (null = not drawn)
    pub fn passes(&self) -> String {
        let m: serde_json::Map<String, Value> = trilit::render::PASSES.iter().zip(self.r.gpu_pass).map(|(p, ms)| (p.name().to_string(), serde_json::json!(ms))).collect();
        Value::Object(m).to_string()
    }
    pub fn info(&self) -> String { self.r.info.clone() }
    /// Resolves when the GPU has finished the frames drawn so far (for measuring)
    pub fn finished(&self) -> js_sys::Promise {
        let q = self.r.queue().clone();
        js_sys::Promise::new(&mut |ok, _| q.on_submitted_work_done(move || { let _ = ok.call0(&JsValue::NULL); }))
    }
}

impl Core {
    fn id(&self, mesh: u32) -> Option<PartId> { self.parts.get(mesh as usize).copied().flatten() }
    fn axis(&self, a: [f32; 3]) -> [f32; 3] { if self.yup { [a[0], -a[2], a[1]] } else { a } }
    fn mats(&self, m: &[f32]) -> Vec<Mat4> { m.chunks_exact(16).map(|c| { let m = Mat4::from_cols_slice(c); if self.yup { trilit::axes::y_up_transform(m) } else { m } }).collect() }
}

fn mat_of(j: &Value) -> Material {
    let img = |k: &str| j[k].as_u64().map(|v| v as usize);
    let (c, e) = (v3(&j["color"], [1.0; 3]), v3(&j["emissive"], [0.0; 3]));
    Material {
        base: [c[0], c[1], c[2], num(&j["opacity"], 1.0)], emissive: e, metal: num(&j["metalness"], 0.0), roughness: num(&j["roughness"], 0.0),
        image: img("map"), normal_map: img("normalMap"), normal_scale: num(&j["normalScale"], 0.0), mr_map: img("roughnessMetalnessMap"), ao_map: img("aoMap"), emissive_map: img("emissiveMap"),
        blend: yes(&j["transparent"], false), add: yes(&j["additive"], false), cut: num(&j["alphaTest"], 0.0), double: yes(&j["doubleSided"], false), unlit: yes(&j["unlit"], false),
        no_cast: !yes(&j["castShadow"], true), shadow_only: yes(&j["shadowOnly"], false), no_receive: !yes(&j["receiveShadow"], true), ground: yes(&j["ground"], false),
        // Not `decal`: its pipeline drops back faces even of double-sided materials, and its bias would override the order of the layers
        layer: num(&j["layer"], 0.0) as u8,
        ..Default::default()
    }
}
