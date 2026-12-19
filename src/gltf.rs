//! glTF 2.0 loading (feature `gltf`): `.glb` and `.gltf` files become parts, images and lights ready for a `Scene`.
//!
//! ```no_run
//! # fn main() -> Result<(), trilit::Error> {
//! let mut scene = trilit::scene::Scene::default();
//! let model = trilit::gltf::load("helmet.glb")?;
//! for w in &model.warnings { eprintln!("{w}"); }
//! model.add_to(&mut scene, glam::Mat4::IDENTITY);
//! # Ok(()) }
//! ```
//!
//! - Axes: glTF is Y-up; the loader turns it into the renderer's Z-up frame (`axes::Y_UP_TO_ENU`, same as Blender's import).
//!   Mesh vertices stay as stored; the rotation is part of each instance matrix.
//! - Each mesh becomes one `Part`, and every node that uses the mesh becomes one instance of it (shared meshes are drawn instanced).
//!   Part names are `<file stem>/<mesh name or index>`.
//! - Materials: base colour factor and texture, tangent-space normal maps (`normalTexture`), metallic-roughness maps
//!   (`metallicRoughnessTexture`), ambient occlusion maps (`occlusionTexture`), emissive maps (`emissiveTexture`),
//!   vertex colour `COLOR_0`, metallic/roughness factors, emissive factor (with `KHR_materials_emissive_strength`),
//!   alpha mode (`BLEND` = blended, `MASK` = cut at `alphaCutoff`), double sided, `KHR_materials_unlit`.
//!   Samplers are ignored; `KHR_texture_transform` on the base colour texture is applied.
//! - Lights (`KHR_lights_punctual`): point and spot lights become `scene::Light`s. glTF intensity is in candela;
//!   `Options::light_scale` turns it into the renderer's sun scale (default 1/1000, so a 1000 cd lamp lights like a sun of 1 at 1 m).
//!   Lights without a range get one where their light falls below 1/1000 of the sun scale. Directional lights are skipped.
//! - Skins & animations: `JOINTS_0` / `WEIGHTS_0`, skins (`inverseBindMatrices`, joint hierarchy), and keyframe animation
//!   clips (`Translation`, `Rotation`, `Scale`) are loaded into `Model::skins` and `Model::clips`.
//! - Not loaded: morph targets, cameras, non-triangle primitives, `EXT_mesh_gpu_instancing`,
//!   compressed meshes (Draco, meshopt). Each skipped feature adds a line to `Model::warnings`.
//! - Vertex attributes may be quantized (`KHR_mesh_quantization`, as written by gltfpack); sparse accessors are not supported.
//! - Buffers and images may be in the GLB, in files next to a `.gltf`, or in base64 `data:` URIs. Images: PNG, JPEG, WebP.
use crate::axes::Y_UP_TO_ENU;
use crate::scene::{Image, Light, Material, Part, Prim, Scene, Spot, Vertex};
use crate::Error;
use glam::{Mat4, Vec3};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Loading options
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Multiplies glTF light intensity (candela) to get `Light::intensity` (sun scale). Pick it to match your exposure
    pub light_scale: f32,
}
impl Default for Options { fn default() -> Self { Options { light_scale: 1e-3 } } }

/// A loaded glTF scene. Image indices in the materials refer to `images`; `add_to` renumbers them for the target scene
pub struct Model {
    pub parts: Vec<Part>,
    pub images: Vec<Image>,
    /// Point and spot lights in the model's frame (Z-up); give them to `Renderer::set_lights` after placing them
    pub lights: Vec<Light>,
    /// Skeletal skins attached by part index (`(part_index, Skin)`)
    pub skins: Vec<(usize, crate::skin::Skin)>,
    /// Keyframe animation clips targeting the skeleton node hierarchies in `skins`
    pub clips: Vec<crate::skin::Clip>,
    /// Features in the file that were skipped (one line each)
    pub warnings: Vec<String>,
}

impl Model {
    /// Appends the parts and images to `scene`, placed by `place` (applied after the model's own transforms),
    /// and updates the scene's triangle, draw and object counts. Returns the range of the new part indices.
    pub fn add_to(self, scene: &mut Scene, place: Mat4) -> std::ops::Range<usize> {
        let off = scene.images.len();
        scene.images.extend(self.images);
        let first = scene.parts.len();
        for mut p in self.parts {
            for pr in &mut p.prims {
                for slot in [&mut pr.mat.image, &mut pr.mat.normal_map, &mut pr.mat.mr_map, &mut pr.mat.ao_map, &mut pr.mat.emissive_map] {
                    if let Some(i) = slot { *i += off; }
                }
                scene.tris += pr.idx.len() / 3 * p.instances.len();
            }
            for m in &mut p.instances { *m = place * *m; }
            scene.draws += p.prims.len();
            scene.objects += p.instances.len();
            scene.parts.push(p);
        }
        for (pi, sk) in self.skins { scene.skins.push((first + pi, sk)); }
        first..scene.parts.len()
    }

    /// Lights moved by `place` (for example the same matrix given to `add_to`)
    pub fn lights_at(&self, place: Mat4) -> Vec<Light> {
        self.lights.iter().map(|l| {
            let mut l = *l;
            l.pos = place.transform_point3(l.pos.into()).into();
            if let Some(s) = &mut l.spot { s.dir = place.transform_vector3(s.dir.into()).normalize_or_zero().into(); }
            l
        }).collect()
    }
}

/// Loads a `.glb` or `.gltf` file with default options
pub fn load(path: impl AsRef<Path>) -> Result<Model, Error> { load_with(path, Options::default()) }

/// Loads a `.glb` or `.gltf` file
pub fn load_with(path: impl AsRef<Path>, opt: Options) -> Result<Model, Error> {
    let path = path.as_ref();
    let err = |msg: String| Error::Model { file: path.display().to_string(), msg };
    let bytes = std::fs::read(path).map_err(|e| err(e.to_string()))?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "gltf".into());
    build_doc(&bytes, path.parent(), opt).map(|d| d.into_model(&stem)).map_err(err)
}

/// Loads glTF from memory. `dir` is where relative buffer and image files are looked up (None = only GLB and `data:` URIs);
/// `name` prefixes the part names
pub fn from_slice(bytes: &[u8], dir: Option<&Path>, name: &str, opt: Options) -> Result<Model, Error> {
    build_doc(bytes, dir, opt).map(|d| d.into_model(name)).map_err(|msg| Error::Model { file: name.to_string(), msg })
}

/// Reads a `.glb` or `.gltf` file into its meshes and node tree, for loaders that apply their own rules
/// (named nodes, material names, their own axes). Most code wants `load`.
pub fn read(path: impl AsRef<Path>, opt: Options) -> Result<Doc, Error> {
    let path = path.as_ref();
    let err = |msg: String| Error::Model { file: path.display().to_string(), msg };
    let bytes = std::fs::read(path).map_err(|e| err(e.to_string()))?;
    build_doc(&bytes, path.parent(), opt).map_err(err)
}

/// `read` from memory (`dir` as in `from_slice`, `name` is used in error messages)
pub fn read_slice(bytes: &[u8], dir: Option<&Path>, name: &str, opt: Options) -> Result<Doc, Error> {
    build_doc(bytes, dir, opt).map_err(|msg| Error::Model { file: name.to_string(), msg })
}

/// A glTF file as stored: meshes in their own (Y-up) frame and the node tree that places them
pub struct Doc {
    /// Every mesh of the file by glTF index. Meshes no node uses are empty
    pub meshes: Vec<Mesh>,
    /// Nodes of the scene, depth first (a parent comes before its children)
    pub nodes: Vec<Node>,
    pub images: Vec<Image>,
    /// Point and spot lights, already in the Z-up frame
    pub lights: Vec<Light>,
    /// Skeletal skins by glTF mesh index (`(mesh_index, Skin)`)
    pub skins: Vec<(usize, crate::skin::Skin)>,
    /// Keyframe animation clips
    pub clips: Vec<crate::skin::Clip>,
    pub warnings: Vec<String>,
}

/// One glTF mesh: pieces in the mesh's own frame, and the glTF material name of each piece
pub struct Mesh { pub name: Option<String>, pub prims: Vec<Prim>, pub materials: Vec<Option<String>> }

/// One scene node. `world` is in the glTF (Y-up) frame; multiply by `axes::Y_UP_TO_ENU` for the renderer's frame
#[derive(Clone, Debug)]
pub struct Node { pub name: Option<String>, pub mesh: Option<usize>, pub world: Mat4, pub parent: Option<usize> }

impl Doc {
    /// Groups the meshes into parts: one part per used mesh, one instance per node (Z-up), names `<name>/<mesh>`
    pub fn into_model(self, name: &str) -> Model {
        let mut inst: BTreeMap<usize, Vec<Mat4>> = BTreeMap::new();
        for n in &self.nodes { if let Some(m) = n.mesh { inst.entry(m).or_default().push(Y_UP_TO_ENU * n.world); } }
        let mut parts = Vec::new();
        let mut mesh_to_part: BTreeMap<usize, usize> = BTreeMap::new();
        for (k, mesh) in self.meshes.into_iter().enumerate() {
            let Some(instances) = inst.remove(&k) else { continue };
            if mesh.prims.is_empty() { continue; }
            let pname = format!("{name}/{}", mesh.name.unwrap_or_else(|| k.to_string()));
            mesh_to_part.insert(k, parts.len());
            parts.push(Part { name: pname, prims: mesh.prims, instances, icol: None, lods: vec![], lod_auto: true, lod_shape: 0 });
        }
        let skins = self.skins.into_iter().filter_map(|(mi, sk)| mesh_to_part.get(&mi).map(|&pi| (pi, sk))).collect();
        Model { parts, images: self.images, lights: self.lights, skins, clips: self.clips, warnings: self.warnings }
    }

    /// Copies of a mesh's pieces with `m` baked into the vertices (normals by the inverse transpose,
    /// winding flipped when `m` mirrors), for loaders that merge nodes into one body
    pub fn baked(&self, mesh: usize, m: Mat4) -> Vec<Prim> { bake(&self.meshes[mesh].prims, m) }

    /// Moves the images onto the end of `into` (a scene's image list) and renumbers the materials to match
    pub fn take_images(&mut self, into: &mut Vec<Image>) {
        let off = into.len();
        into.append(&mut self.images);
        for m in &mut self.meshes {
            for p in &mut m.prims {
                for slot in [&mut p.mat.image, &mut p.mat.normal_map, &mut p.mat.mr_map, &mut p.mat.ao_map, &mut p.mat.emissive_map] {
                    if let Some(i) = slot { *i += off; }
                }
            }
        }
    }
}

/// `prims` with `m` baked into the vertices (see `Doc::baked`)
pub fn bake(prims: &[Prim], m: Mat4) -> Vec<Prim> {
    let nm = glam::Mat3::from_mat4(m).inverse().transpose();
    let flip = m.determinant() < 0.0;
    prims.iter().map(|p| {
        let verts = p.verts.iter().map(|v| Vertex { pos: m.transform_point3(v.pos.into()).into(), nrm: (nm * Vec3::from(v.nrm)).try_normalize().unwrap_or(Vec3::Z).into(), ..*v }).collect();
        let mut idx = p.idx.clone();
        if flip { for t in idx.chunks_exact_mut(3) { t.swap(1, 2); } }
        Prim { verts, idx, mat: p.mat.clone() }
    }).collect()
}

const SUPPORTED: [&str; 6] = ["KHR_materials_unlit", "KHR_lights_punctual", "KHR_materials_emissive_strength", "KHR_mesh_quantization", "KHR_texture_transform", "EXT_meshopt_compression"];

/// Decodes `EXT_meshopt_compression` buffer views using `meshopt::ffi` (ATTRIBUTES, TRIANGLES, INDICES + OCTAHEDRAL/QUATERNION/EXPONENTIAL filters).
fn decode_meshopt_views(doc: &gltf::Document, buffers: &[Vec<u8>]) -> Result<Vec<Option<Vec<u8>>>, String> {
    let mut out = vec![None; doc.views().count()];
    for v in doc.views() {
        let Some(ext) = v.extension_value("EXT_meshopt_compression") else { continue };
        let b_idx = ext.get("buffer").and_then(|x| x.as_u64()).ok_or_else(|| format!("view {}: meshopt missing buffer", v.index()))? as usize;
        let b_off = ext.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let b_len = ext.get("byteLength").and_then(|x| x.as_u64()).ok_or_else(|| format!("view {}: meshopt missing byteLength", v.index()))? as usize;
        let stride = ext.get("byteStride").and_then(|x| x.as_u64()).ok_or_else(|| format!("view {}: meshopt missing byteStride", v.index()))? as usize;
        let count = ext.get("count").and_then(|x| x.as_u64()).ok_or_else(|| format!("view {}: meshopt missing count", v.index()))? as usize;
        let mode = ext.get("mode").and_then(|x| x.as_str()).ok_or_else(|| format!("view {}: meshopt missing mode", v.index()))?;
        let filter = ext.get("filter").and_then(|x| x.as_str()).unwrap_or("NONE");
        let src_buf = buffers.get(b_idx).ok_or_else(|| format!("view {}: meshopt buffer {b_idx} out of range", v.index()))?;
        let src = src_buf.get(b_off..b_off + b_len).ok_or_else(|| format!("view {}: meshopt slice out of range", v.index()))?;
        let mut dst = vec![0u8; count.checked_mul(stride).ok_or("meshopt size overflow")?];
        let rc = unsafe {
            match mode {
                "ATTRIBUTES" => meshopt::ffi::meshopt_decodeVertexBuffer(dst.as_mut_ptr() as *mut _, count, stride, src.as_ptr(), src.len()),
                "TRIANGLES" => meshopt::ffi::meshopt_decodeIndexBuffer(dst.as_mut_ptr() as *mut _, count, stride, src.as_ptr(), src.len()),
                "INDICES" => meshopt::ffi::meshopt_decodeIndexSequence(dst.as_mut_ptr() as *mut _, count, stride, src.as_ptr(), src.len()),
                _ => return Err(format!("view {}: unknown meshopt mode {mode}", v.index())),
            }
        };
        if rc != 0 { return Err(format!("view {}: meshopt decode failed ({rc})", v.index())); }
        unsafe {
            match filter {
                "NONE" => {}
                "OCTAHEDRAL" => meshopt::ffi::meshopt_decodeFilterOct(dst.as_mut_ptr() as *mut _, count, stride),
                "QUATERNION" => meshopt::ffi::meshopt_decodeFilterQuat(dst.as_mut_ptr() as *mut _, count, stride),
                "EXPONENTIAL" => meshopt::ffi::meshopt_decodeFilterExp(dst.as_mut_ptr() as *mut _, count, stride),
                _ => return Err(format!("view {}: unknown meshopt filter {filter}", v.index())),
            }
        }
        out[v.index()] = Some(dst);
    }
    Ok(out)
}

/// Reads a vertex attribute as floats: f32, or integer components (normalized or not, as `KHR_mesh_quantization` allows)
fn read_attr<const N: usize>(acc: &gltf::Accessor, buffers: &[Vec<u8>], decoded: &[Option<Vec<u8>>]) -> Result<Vec<[f32; N]>, String> {
    use gltf::accessor::DataType as D;
    if acc.dimensions().multiplicity() != N { return Err(format!("accessor {}: expected {N} components", acc.index())); }
    if acc.sparse().is_some() { return Err(format!("accessor {}: sparse accessors are not supported", acc.index())); }
    let Some(view) = acc.view() else { return Ok(vec![[0.0; N]; acc.count()]) };
    let size = acc.data_type().size();
    let stride = view.stride().unwrap_or(size * N);
    let (buf, base, limit) = if let Some(Some(db)) = decoded.get(view.index()) {
        (db.as_slice(), acc.offset(), db.len())
    } else {
        let b = buffers.get(view.buffer().index()).ok_or_else(|| format!("accessor {}: no such buffer", acc.index()))?;
        (b.as_slice(), view.offset() + acc.offset(), (view.offset() + view.length()).min(b.len()))
    };
    let end = base + stride * acc.count().saturating_sub(1) + size * N;
    if acc.count() > 0 && end > limit { return Err(format!("accessor {}: out of its buffer view", acc.index())); }
    let norm = acc.normalized();
    let mut out = vec![[0.0f32; N]; acc.count()];
    for (i, o) in out.iter_mut().enumerate() {
        for (k, c) in o.iter_mut().enumerate() {
            let p = base + i * stride + k * size;
            let b = &buf[p..p + size];
            *c = match acc.data_type() {
                D::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                D::I8 => { let v = b[0] as i8 as f32; if norm { (v / 127.0).max(-1.0) } else { v } }
                D::U8 => { let v = b[0] as f32; if norm { v / 255.0 } else { v } }
                D::I16 => { let v = i16::from_le_bytes([b[0], b[1]]) as f32; if norm { (v / 32767.0).max(-1.0) } else { v } }
                D::U16 => { let v = u16::from_le_bytes([b[0], b[1]]) as f32; if norm { v / 65535.0 } else { v } }
                D::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            };
        }
    }
    Ok(out)
}

fn build_doc(bytes: &[u8], dir: Option<&Path>, opt: Options) -> Result<Doc, String> {
    // The crate's validation rejects custom attribute names (`_NAME`, allowed by the spec). When those are the only
    // errors the file is read without validation (the attributes are unused); every other validation error stops loading.
    let g = match gltf::Gltf::from_slice(bytes) {
        Ok(g) => g,
        Err(gltf::Error::Validation(errs)) if errs.iter().all(|(p, e)| {
            p.as_str().contains(".attributes[")
                || (p.as_str().starts_with("extensionsRequired[") && matches!(e, gltf::json::validation::Error::Unsupported))
        }) => gltf::Gltf::from_slice_without_validation(bytes).map_err(|e| e.to_string())?,
        Err(e) => return Err(e.to_string()),
    };
    let doc = &g.document;
    let mut warnings = Vec::new();
    for e in doc.extensions_required() {
        if !SUPPORTED.contains(&e) {
            return Err(format!("required extension {e} is not supported"));
        }
    }
    for e in doc.extensions_used() {
        if !SUPPORTED.contains(&e) { warnings.push(format!("extension {e} ignored")); }
    }
    let file = |uri: &str| -> Result<Vec<u8>, String> {
        if let Some(rest) = uri.strip_prefix("data:") {
            let b64 = rest.split_once(";base64,").map(|x| x.1).ok_or_else(|| "data URI is not base64".to_string())?;
            return base64(b64).ok_or_else(|| "bad base64 in data URI".to_string());
        }
        let d = dir.ok_or_else(|| format!("{uri}: external file but no folder given"))?;
        let p: PathBuf = d.join(percent_decode(uri));
        std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
    };
    let mut buffers = Vec::new();
    for b in doc.buffers() {
        let fallback = b.extension_value("EXT_meshopt_compression").and_then(|e| e.get("fallback")).and_then(|x| x.as_bool()).unwrap_or(false);
        let data = match b.source() {
            gltf::buffer::Source::Bin => match &g.blob {
                Some(blob) => blob.clone(),
                None if fallback => Vec::new(),
                None => return Err("GLB has no BIN chunk".into()),
            },
            gltf::buffer::Source::Uri(u) => file(u)?,
        };
        if !fallback && data.len() < b.length() { return Err(format!("buffer {} is shorter than declared", b.index())); }
        buffers.push(data);
    }
    let decoded = decode_meshopt_views(doc, &buffers)?;

    // Images are decoded once, on first use by a material
    let mut images = Vec::new();
    let mut img_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut image = |tex: gltf::texture::Texture| -> Result<usize, String> {
        let src = tex.source();
        if let Some(&i) = img_of.get(&src.index()) { return Ok(i); }
        let data = match src.source() {
            gltf::image::Source::View { view, .. } => buffers.get(view.buffer().index()).and_then(|b| b.get(view.offset()..view.offset() + view.length()))
                .ok_or_else(|| format!("image {}: buffer view out of range", src.index()))?.to_vec(),
            gltf::image::Source::Uri { uri, .. } => file(uri)?,
        };
        let im = image::load_from_memory(&data).map_err(|e| format!("image {}: {e}", src.index()))?.to_rgba8();
        images.push(Image { w: im.width(), h: im.height(), rgba: im.into_raw() });
        img_of.insert(src.index(), images.len() - 1);
        Ok(images.len() - 1)
    };

    // Node tree in scene order (depth first, parents before children), world matrices in the glTF frame
    let mut nodes: Vec<Node> = Vec::new();
    let mut lights = Vec::new();
    let scene = doc.default_scene().or_else(|| doc.scenes().next());
    let mut stack: Vec<(gltf::Node, Mat4, Option<usize>)> = match &scene {
        Some(s) => s.nodes().collect::<Vec<_>>().into_iter().rev().map(|n| (n, Mat4::IDENTITY, None)).collect(),
        None => { warnings.push("no scene; meshes placed at the origin".into()); vec![] }
    };
    if scene.is_none() { for m in doc.meshes() { nodes.push(Node { name: None, mesh: Some(m.index()), world: Mat4::IDENTITY, parent: None }); } }
    let mut cams = false;
    let mut node_skins: Vec<(usize, usize, usize)> = Vec::new(); // (gltf_mesh_idx, gltf_skin_idx, gltf_node_idx)
    let limit = doc.nodes().count() * 4 + 16;
    while let Some((n, parent, up)) = stack.pop() {
        if nodes.len() > limit { return Err("node hierarchy has a cycle".into()); }
        let w = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
        let me = nodes.len();
        nodes.push(Node { name: n.name().map(str::to_string), mesh: n.mesh().map(|m| m.index()), world: w, parent: up });
        if let (Some(m), Some(sk)) = (n.mesh(), n.skin()) {
            node_skins.push((m.index(), sk.index(), n.index()));
        }
        cams |= n.camera().is_some();
        if let Some(l) = n.light() {
            let wz = Y_UP_TO_ENU * w;
            let pos = wz.transform_point3(Vec3::ZERO);
            let dir = wz.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
            let i = l.intensity() * opt.light_scale;
            let range = l.range().unwrap_or_else(|| (i * 1000.0).sqrt()).max(0.01);
            let c = l.color();
            match l.kind() {
                gltf::khr_lights_punctual::Kind::Point => lights.push(Light { pos: pos.into(), color: c, intensity: i, range, spot: None, shadow: false }),
                gltf::khr_lights_punctual::Kind::Spot { inner_cone_angle, outer_cone_angle } =>
                    lights.push(Light { pos: pos.into(), color: c, intensity: i, range, spot: Some(Spot { dir: dir.into(), inner: inner_cone_angle, outer: outer_cone_angle.max(inner_cone_angle + 1e-3) }), shadow: false }),
                gltf::khr_lights_punctual::Kind::Directional => warnings.push(format!("directional light {} skipped (use Env::sun)", l.index())),
            }
        }
        for c in n.children().collect::<Vec<_>>().into_iter().rev() { stack.push((c, w, Some(me))); }
    }
    if cams { warnings.push("cameras ignored".into()); }

    // Build glTF-indexed node TRS hierarchy for skinning & animations
    let n_gltf_nodes = doc.nodes().count();
    let mut joint_nodes = vec![crate::skin::JointNode::default(); n_gltf_nodes];
    for n in doc.nodes() {
        let (t, r, s) = n.transform().decomposed();
        let ni = n.index();
        joint_nodes[ni].translation = t;
        joint_nodes[ni].rotation = r;
        joint_nodes[ni].scale = s;
        for c in n.children() {
            if c.index() < n_gltf_nodes { joint_nodes[c.index()].parent = Some(ni); }
        }
    }
    let mut skins: Vec<(usize, crate::skin::Skin)> = Vec::new();
    let mut seen_skin_mesh = std::collections::BTreeSet::new();
    for (mi, si, mni) in node_skins {
        if !seen_skin_mesh.insert(mi) { continue; }
        if let Some(sk) = doc.skins().nth(si) {
            let joints: Vec<usize> = sk.joints().map(|j| j.index()).collect();
            let inverse_bind: Vec<Mat4> = match sk.inverse_bind_matrices() {
                Some(acc) => read_attr::<16>(&acc, &buffers, &decoded)?.into_iter().map(|m| Mat4::from_cols_array(&m)).collect(),
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            skins.push((mi, crate::skin::Skin { joints, inverse_bind, nodes: joint_nodes.clone(), mesh_node: Some(mni) }));
        }
    }
    let mut clips: Vec<crate::skin::Clip> = Vec::new();
    for anim in doc.animations() {
        let mut channels = Vec::new();
        let mut duration = 0.0f32;
        for ch in anim.channels() {
            let smp = ch.sampler();
            let interp = match smp.interpolation() {
                gltf::animation::Interpolation::Step => crate::skin::Interp::Step,
                gltf::animation::Interpolation::Linear => crate::skin::Interp::Linear,
                gltf::animation::Interpolation::CubicSpline => {
                    warnings.push(format!("animation {:?}: CUBICSPLINE approximated as LINEAR", anim.name().unwrap_or("")));
                    crate::skin::Interp::Linear
                }
            };
            let times: Vec<f32> = read_attr::<1>(&smp.input(), &buffers, &decoded)?.into_iter().map(|v| v[0]).collect();
            if let Some(&last) = times.last() { duration = duration.max(last); }
            let target = ch.target();
            let node = target.node().index();
            let (path, values) = match target.property() {
                gltf::animation::Property::Translation => (
                    crate::skin::ChannelPath::Translation,
                    read_attr::<3>(&smp.output(), &buffers, &decoded)?.into_iter().flatten().collect(),
                ),
                gltf::animation::Property::Scale => (
                    crate::skin::ChannelPath::Scale,
                    read_attr::<3>(&smp.output(), &buffers, &decoded)?.into_iter().flatten().collect(),
                ),
                gltf::animation::Property::Rotation => (
                    crate::skin::ChannelPath::Rotation,
                    read_attr::<4>(&smp.output(), &buffers, &decoded)?.into_iter().flatten().collect(),
                ),
                gltf::animation::Property::MorphTargetWeights => continue,
            };
            channels.push(crate::skin::Channel { node, path, interp, times, values });
        }
        if !channels.is_empty() {
            clips.push(crate::skin::Clip { name: anim.name().unwrap_or("").to_string(), duration, channels });
        }
    }

    // Meshes no node uses stay empty (their images are not decoded)
    let used: std::collections::BTreeSet<usize> = nodes.iter().filter_map(|n| n.mesh).collect();
    let mut meshes = Vec::new();
    for mesh in doc.meshes() {
        let mut out = Mesh { name: mesh.name().map(str::to_string), prims: Vec::new(), materials: Vec::new() };
        if !used.contains(&mesh.index()) { meshes.push(out); continue; }
        for pr in mesh.primitives() {
            if pr.mode() != gltf::mesh::Mode::Triangles { warnings.push(format!("mesh {} primitive {}: mode {:?} skipped", mesh.index(), pr.index(), pr.mode())); continue; }
            if pr.morph_targets().next().is_some() { warnings.push(format!("mesh {}: morph targets ignored", mesh.index())); }
            let Some(pa) = pr.get(&gltf::Semantic::Positions) else { warnings.push(format!("mesh {} primitive {}: no POSITION, skipped", mesh.index(), pr.index())); continue };
            let pos: Vec<[f32; 3]> = read_attr(&pa, &buffers, &decoded)?;
            let idx: Vec<u32> = match pr.indices() {
                Some(a) => { if a.dimensions().multiplicity() != 1 { return Err(format!("accessor {}: indices must be scalars", a.index())); } read_attr::<1>(&a, &buffers, &decoded)?.into_iter().map(|i| i[0] as u32).collect() }
                None => (0..pos.len() as u32).collect(),
            };
            if idx.len() % 3 != 0 { return Err(format!("mesh {} primitive {}: index count is not a multiple of 3", mesh.index(), pr.index())); }
            if idx.iter().any(|&i| i as usize >= pos.len()) { return Err(format!("mesh {} primitive {}: index out of range", mesh.index(), pr.index())); }
            let nrm: Vec<[f32; 3]> = match pr.get(&gltf::Semantic::Normals) {
                Some(a) => {
                    // zero-length normals in the file are replaced by ones computed from the faces
                    let n: Vec<Option<Vec3>> = read_attr::<3>(&a, &buffers, &decoded)?.into_iter().map(|n| Vec3::from(n).try_normalize()).collect();
                    let s = if n.iter().any(|v| v.is_none()) { smooth_normals(&pos, &idx) } else { vec![] };
                    n.iter().enumerate().map(|(i, v)| v.map(|v| v.into()).unwrap_or_else(|| s[i])).collect()
                }
                None => smooth_normals(&pos, &idx),
            };
            let uv: Vec<[f32; 2]> = match pr.get(&gltf::Semantic::TexCoords(0)) { Some(a) => read_attr(&a, &buffers, &decoded)?, None => vec![[0.0; 2]; pos.len()] };
            if [nrm.len(), uv.len()].iter().any(|&n| n != pos.len()) { return Err(format!("mesh {} primitive {}: attribute counts differ", mesh.index(), pr.index())); }
            let col: Vec<[f32; 4]> = match pr.get(&gltf::Semantic::Colors(0)) {
                Some(a) if a.dimensions().multiplicity() == 3 => read_attr::<3>(&a, &buffers, &decoded)?.into_iter().map(|c| [c[0], c[1], c[2], 1.0]).collect(),
                Some(a) => read_attr(&a, &buffers, &decoded)?,
                None => vec![[1.0; 4]; pos.len()],
            };
            if col.len() != pos.len() { return Err(format!("mesh {} primitive {}: attribute counts differ", mesh.index(), pr.index())); }
            let m = pr.material();
            let pbr = m.pbr_metallic_roughness();
            // KHR_texture_transform: bake base colour (or shared PBR) transform into UVs; if PBR maps have a distinct transform, pass offset/scale in Material::pbr_uv
            let parse_xf = |v: Option<&gltf::json::Value>| -> Option<([f32; 2], f32, [f32; 2])> {
                let obj = v?;
                let arr2 = |k, def: [f32; 2]| obj.get(k).and_then(|a| a.as_array()).filter(|a| a.len() >= 2)
                    .map(|a| [a[0].as_f64().unwrap_or(def[0] as f64) as f32, a[1].as_f64().unwrap_or(def[1] as f64) as f32])
                    .unwrap_or(def);
                let rot = obj.get("rotation").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                Some((arr2("offset", [0.0, 0.0]), rot, arr2("scale", [1.0, 1.0])))
            };
            let base_xf = pbr.base_color_texture().and_then(|t| t.texture_transform()).map(|t| (t.offset(), t.rotation(), t.scale()));
            let pbr_xf = m.normal_texture().and_then(|t| parse_xf(t.extension_value("KHR_texture_transform")))
                .or_else(|| pbr.metallic_roughness_texture().and_then(|t| t.texture_transform()).map(|t| (t.offset(), t.rotation(), t.scale())))
                .or_else(|| m.occlusion_texture().and_then(|t| parse_xf(t.extension_value("KHR_texture_transform"))))
                .or_else(|| m.emissive_texture().and_then(|t| t.texture_transform()).map(|t| (t.offset(), t.rotation(), t.scale())));
            let xf = base_xf.or(pbr_xf);
            let pbr_uv = match (base_xf, pbr_xf) {
                (Some(b), Some(p)) if b != p => {
                    let sx = if b.2[0].abs() > 1e-6 { p.2[0] / b.2[0] } else { p.2[0] };
                    let sy = if b.2[1].abs() > 1e-6 { p.2[1] / b.2[1] } else { p.2[1] };
                    [p.0[0] - b.0[0] * sx, p.0[1] - b.0[1] * sy, sx, sy]
                }
                _ => [0.0; 4],
            };
            let uv_at = |i: usize| -> [f32; 2] {
                let [u, v] = uv[i];
                match xf {
                    Some((o, r, s)) => { let (su, sv) = (u * s[0], v * s[1]); let (c, n) = (r.cos(), r.sin()); [o[0] + c * su + n * sv, o[1] - n * su + c * sv] }
                    None => [u, v],
                }
            };
            let joints0: Option<Vec<[f32; 4]>> = match pr.get(&gltf::Semantic::Joints(0)) {
                Some(a) => Some(read_attr::<4>(&a, &buffers, &decoded)?),
                None => None,
            };
            let weights0: Option<Vec<[f32; 4]>> = match pr.get(&gltf::Semantic::Weights(0)) {
                Some(a) => Some(read_attr::<4>(&a, &buffers, &decoded)?),
                None => None,
            };
            let tangents: Option<Vec<[f32; 4]>> = if joints0.is_none() {
                match pr.get(&gltf::Semantic::Tangents) {
                    Some(a) => Some(read_attr::<4>(&a, &buffers, &decoded)?),
                    None => None,
                }
            } else {
                None
            };
            let has_tangent = tangents.is_some();
            let verts = (0..pos.len()).map(|i| {
                let ext = match (&joints0, &weights0, &tangents) {
                    (Some(js), Some(ws), _) => crate::skin::pack_skin_ext(
                        [js[i][0] as u16, js[i][1] as u16, js[i][2] as u16, js[i][3] as u16],
                        ws[i],
                    ),
                    (_, _, Some(ts)) => ts[i],
                    _ => [0.0; 4],
                };
                Vertex { pos: pos[i], nrm: nrm[i], uv: uv_at(i), col: col[i], ext }
            }).collect();
            let tex = match pbr.base_color_texture() {
                Some(t) => {
                    if t.tex_coord() != 0 { warnings.push(format!("material {:?}: base colour texture uses TEXCOORD_{}, read as TEXCOORD_0", m.name(), t.tex_coord())); }
                    Some(image(t.texture())?)
                }
                None => None,
            };
            let (normal_map, normal_scale) = match m.normal_texture() {
                Some(t) => {
                    if t.tex_coord() != 0 { warnings.push(format!("material {:?}: normal texture uses TEXCOORD_{}, read as TEXCOORD_0", m.name(), t.tex_coord())); }
                    (Some(image(t.texture())?), t.scale())
                }
                None => (None, 0.0),
            };
            let mr_map = match pbr.metallic_roughness_texture() {
                Some(t) => {
                    if t.tex_coord() != 0 { warnings.push(format!("material {:?}: metallic-roughness texture uses TEXCOORD_{}, read as TEXCOORD_0", m.name(), t.tex_coord())); }
                    Some(image(t.texture())?)
                }
                None => None,
            };
            let (ao_map, ao_strength) = match m.occlusion_texture() {
                Some(t) => {
                    if t.tex_coord() != 0 { warnings.push(format!("material {:?}: occlusion texture uses TEXCOORD_{}, read as TEXCOORD_0", m.name(), t.tex_coord())); }
                    (Some(image(t.texture())?), t.strength())
                }
                None => (None, 0.0),
            };
            let emissive_map = match m.emissive_texture() {
                Some(t) => {
                    if t.tex_coord() != 0 { warnings.push(format!("material {:?}: emissive texture uses TEXCOORD_{}, read as TEXCOORD_0", m.name(), t.tex_coord())); }
                    Some(image(t.texture())?)
                }
                None => None,
            };
            let e = m.emissive_factor(); let es = m.emissive_strength().unwrap_or(1.0);
            let (blend, cut) = match m.alpha_mode() {
                gltf::material::AlphaMode::Opaque => (false, 0.0),
                gltf::material::AlphaMode::Blend => (true, 0.0),
                gltf::material::AlphaMode::Mask => (false, m.alpha_cutoff().unwrap_or(0.5)),
            };
            let metal = pbr.metallic_factor();
            let rf = pbr.roughness_factor();
            // Enable Cook-Torrance GGX specular when an MR texture is present, roughness < 1, or metallic > 0.
            let roughness = if mr_map.is_some() || rf < 0.999 || metal > 0.001 { rf.clamp(0.04, 1.0) } else { 0.0 };
            let mat = Material { base: pbr.base_color_factor(), emissive: [e[0] * es, e[1] * es, e[2] * es], metal, roughness,
                blend, cut, double: m.double_sided(), unlit: m.unlit(), image: tex,
                normal_map, normal_scale, mr_map, ao_map, ao_strength, emissive_map, pbr_uv, has_tangent, ..Default::default() };
            out.prims.push(Prim { verts, idx, mat });
            out.materials.push(m.name().map(str::to_string));
        }
        meshes.push(out);
    }
    warnings.dedup();
    Ok(Doc { meshes, nodes, images, lights, skins, clips, warnings })
}

/// Area-weighted vertex normals for primitives that have none
fn smooth_normals(pos: &[[f32; 3]], idx: &[u32]) -> Vec<[f32; 3]> {
    let mut n = vec![Vec3::ZERO; pos.len()];
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (Vec3::from(pos[t[0] as usize]), Vec3::from(pos[t[1] as usize]), Vec3::from(pos[t[2] as usize]));
        let f = (b - a).cross(c - a);
        for &i in t { n[i as usize] += f; }
    }
    n.into_iter().map(|v| v.try_normalize().unwrap_or(Vec3::Y).into()).collect()
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> { Some(match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, _ => return None } as u32) };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for &c in s.as_bytes() {
        if c == b'=' { break; }
        if c.is_ascii_whitespace() { continue; }
        acc = (acc << 6) | val(c)?; bits += 6;
        if bits >= 8 { bits -= 8; out.push((acc >> bits) as u8); acc &= (1 << bits) - 1; }
    }
    Some(out)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) { out.push(v); i += 3; continue; }
        }
        out.push(b[i]); i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base64_and_percent() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVsbG8hIQ").unwrap(), b"hello!!");
        assert!(base64("a$b").is_none());
        assert_eq!(percent_decode("my%20file.bin"), "my file.bin");
        assert_eq!(percent_decode("100%"), "100%");
    }
}
