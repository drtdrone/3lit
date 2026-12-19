//! glTF loader checks on the bundled demo file (no GPU needed).
#![cfg(feature = "gltf")]
use glam::{Mat4, Vec3};
use trilit::scene::Scene;

fn demo() -> trilit::gltf::Model { trilit::gltf::load(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/assets/demo.gltf")).unwrap() }

#[test]
fn parts_instances_and_axes() {
    let m = demo();
    assert!(m.warnings.is_empty(), "{:?}", m.warnings);
    let names: Vec<&str> = m.parts.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["demo/crate", "demo/ground", "demo/pyramid"]);
    let crate_ = &m.parts[0];
    assert_eq!(crate_.instances.len(), 3, "one mesh used by three nodes is one instanced part");
    // "crate c" is the child of "stack": glTF (1.5, 0.5, 0.5) Y-up -> (1.5, -0.5, 0.5) Z-up
    let c = crate_.instances.iter().map(|w| w.transform_point3(Vec3::ZERO)).find(|p| (p.x - 1.5).abs() < 1e-4).unwrap();
    assert!((c - Vec3::new(1.5, -0.5, 0.5)).length() < 1e-4, "{c}");
    // ground normal (glTF +Y) points up after the axis change
    let g = &m.parts[1];
    let n = g.instances[0].transform_vector3(g.prims[0].verts[0].nrm.into());
    assert!((n - Vec3::Z).length() < 1e-5, "{n}");
}

#[test]
fn materials() {
    let m = demo();
    let tex = &m.parts[0].prims[0].mat;
    assert_eq!(tex.image, Some(0));
    assert_eq!((m.images[0].w, m.images[0].h), (64, 64));
    let glass = &m.parts[2].prims[0].mat;
    assert!(glass.blend && glass.double && (glass.base[3] - 0.45).abs() < 1e-6);
    // pyramid has no normals in the file: generated, unit length
    for v in &m.parts[2].prims[0].verts { assert!((Vec3::from(v.nrm).length() - 1.0).abs() < 1e-4); }
    // ground keeps its vertex colours
    assert!(m.parts[1].prims[0].verts.iter().any(|v| v.col != [1.0; 4]));
}

#[test]
fn lights() {
    let m = demo();
    assert_eq!(m.lights.len(), 2);
    let spot = m.lights.iter().find(|l| l.spot.is_some()).unwrap();
    // at glTF (3.5, 5, 3.5) aiming at the origin; 40000 cd x 1e-3
    assert!((Vec3::from(spot.pos) - Vec3::new(3.5, -3.5, 5.0)).length() < 1e-4);
    let dir = Vec3::from(spot.spot.unwrap().dir);
    assert!((dir - (-Vec3::from(spot.pos)).normalize()).length() < 1e-4, "{dir}");
    assert!((spot.intensity - 40.0).abs() < 1e-3 && spot.range == 14.0);
    let point = m.lights.iter().find(|l| l.spot.is_none()).unwrap();
    assert!((point.range - (5.0f32 * 1000.0).sqrt()).abs() < 1e-3, "no range in the file: derived");
    let moved = m.lights_at(Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)));
    assert!((moved[0].pos[0] - m.lights[0].pos[0] - 10.0).abs() < 1e-4);
}

#[test]
fn add_to_renumbers_images_and_counts() {
    let mut sc = Scene::default();
    sc.images.push(trilit::scene::Image { w: 1, h: 1, rgba: vec![255; 4] });
    let r = demo().add_to(&mut sc, Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0)));
    assert_eq!(r, 0..3);
    assert_eq!(sc.parts[0].prims[0].mat.image, Some(1));
    assert_eq!(sc.objects, 5);
    assert_eq!(sc.tris, 12 * 3 + 2 + 6);
    assert!((sc.parts[1].instances[0].transform_point3(Vec3::ZERO).z - 2.0).abs() < 1e-5);
}

#[test]
fn bad_input_is_an_error() {
    let opt = trilit::gltf::Options::default();
    assert!(trilit::gltf::from_slice(b"not gltf", None, "x", opt).is_err());
    let ext = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"missing.bin"}]}"#;
    let e = trilit::gltf::from_slice(ext, None, "x", opt).err().unwrap().to_string();
    assert!(e.contains("no folder"), "{e}");
    let req = br#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],"extensionsUsed":["KHR_draco_mesh_compression"]}"#;
    let e = trilit::gltf::from_slice(req, None, "x", opt).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("not supported") || e.contains("Unsupported extension"), "{e}");
}

#[test]
fn pbr_textures_load_and_renumber() {
    // Minimal 1x1 white PNG in base64
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    // 3 vertices (pos: 36 bytes) + 3 uvs (24 bytes) = 60 bytes zeroed
    let bin = "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    let json = format!(r#"{{
        "asset": {{"version": "2.0"}},
        "scene": 0,
        "scenes": [{{"nodes": [0]}}],
        "nodes": [{{"mesh": 0}}],
        "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "material": 0}}]}}],
        "materials": [{{
            "name": "pbr",
            "pbrMetallicRoughness": {{
                "baseColorTexture": {{"index": 0}},
                "metallicRoughnessTexture": {{"index": 1}},
                "metallicFactor": 0.8,
                "roughnessFactor": 0.6
            }},
            "normalTexture": {{"index": 2, "scale": 0.7}},
            "occlusionTexture": {{"index": 1, "strength": 0.5}},
            "emissiveTexture": {{"index": 3}},
            "emissiveFactor": [1.0, 0.5, 0.25]
        }}],
        "textures": [{{"source": 0}}, {{"source": 1}}, {{"source": 2}}, {{"source": 3}}],
        "images": [{{"uri": "{png}"}}, {{"uri": "{png}"}}, {{"uri": "{png}"}}, {{"uri": "{png}"}}],
        "buffers": [{{"byteLength": 60, "uri": "{bin}"}}],
        "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": 36}}, {{"buffer": 0, "byteOffset": 36, "byteLength": 24}}],
        "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}},
            {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}}
        ]
    }}"#);
    let m = trilit::gltf::from_slice(json.as_bytes(), None, "pbr_test", trilit::gltf::Options::default()).expect("parse pbr gltf");
    assert!(m.warnings.is_empty(), "unexpected warnings: {:?}", m.warnings);
    assert_eq!(m.images.len(), 4);
    let mat = &m.parts[0].prims[0].mat;
    assert_eq!(mat.image, Some(0));
    assert_eq!(mat.normal_map, Some(1)); // normal is decoded right after base_color
    assert_eq!(mat.mr_map, Some(2));
    assert_eq!(mat.ao_map, Some(2));     // ORM texture shares the same image index
    assert_eq!(mat.emissive_map, Some(3));
    assert!((mat.normal_scale - 0.7).abs() < 1e-6);
    assert!((mat.ao_strength - 0.5).abs() < 1e-6);
    assert!((mat.metal - 0.8).abs() < 1e-6);
    assert!((mat.roughness - 0.6).abs() < 1e-6);
    // Verify add_to renumbers all 5 PBR texture slots
    let mut sc = Scene::default();
    sc.images.push(trilit::scene::Image { w: 1, h: 1, rgba: vec![255; 4] });
    sc.images.push(trilit::scene::Image { w: 1, h: 1, rgba: vec![255; 4] });
    m.add_to(&mut sc, Mat4::IDENTITY);
    let mat2 = &sc.parts[0].prims[0].mat;
    assert_eq!(mat2.image, Some(2));
    assert_eq!(mat2.normal_map, Some(3));
    assert_eq!(mat2.mr_map, Some(4));
    assert_eq!(mat2.ao_map, Some(4));
    assert_eq!(mat2.emissive_map, Some(5));
}

#[test]
fn meshopt_compression_and_tangent_and_pbr_uv_transform() {
    // Encode 3 vertex positions (3 * 12 = 36 bytes) and 3 u32 indices using meshopt
    let verts_in: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let idx_in: [u32; 3] = [0, 1, 2];
    let v_enc = meshopt::encode_vertex_buffer(&verts_in).expect("encode verts");
    let i_enc = meshopt::encode_index_buffer(&idx_in, 3).expect("encode idx");
    // Uncompressed tangents (3 * 16 = 48 bytes) + uvs (3 * 8 = 24 bytes)
    let tan_in: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 1.0]; 3];
    let uv_in: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let mut bin = Vec::new();
    let v_off = bin.len(); bin.extend_from_slice(&v_enc);
    let i_off = bin.len(); bin.extend_from_slice(&i_enc);
    while bin.len() % 4 != 0 { bin.push(0); }
    let t_off = bin.len(); for t in &tan_in { for f in t { bin.extend_from_slice(&f.to_le_bytes()); } }
    let u_off = bin.len(); for u in &uv_in { for f in u { bin.extend_from_slice(&f.to_le_bytes()); } }

    fn b64(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in data.chunks(3) {
            let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | (*c.get(2).unwrap_or(&0) as u32);
            s.push(T[((n >> 18) & 63) as usize] as char);
            s.push(T[((n >> 12) & 63) as usize] as char);
            s.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
            s.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
        }
        s
    }
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let bin_uri = format!("data:application/octet-stream;base64,{}", b64(&bin));
    let json = format!(r#"{{
        "asset": {{"version": "2.0"}},
        "extensionsUsed": ["EXT_meshopt_compression", "KHR_texture_transform"],
        "extensionsRequired": ["EXT_meshopt_compression"],
        "scene": 0,
        "scenes": [{{"nodes": [0]}}],
        "nodes": [{{"mesh": 0}}],
        "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "TANGENT": 2, "TEXCOORD_0": 3}}, "indices": 1, "material": 0}}]}}],
        "materials": [{{
            "name": "mopt",
            "pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}},
            "normalTexture": {{"index": 0, "extensions": {{"KHR_texture_transform": {{"offset": [0.5, 0.25], "scale": [4.0, 2.0]}}}}}}
        }}],
        "textures": [{{"source": 0}}],
        "images": [{{"uri": "{png}"}}],
        "buffers": [
            {{"byteLength": {}, "uri": "{bin_uri}"}},
            {{"byteLength": 48, "extensions": {{"EXT_meshopt_compression": {{"fallback": true}}}}}}
        ],
        "bufferViews": [
            {{"buffer": 1, "byteOffset": 0, "byteLength": 36, "byteStride": 12, "extensions": {{"EXT_meshopt_compression": {{"buffer": 0, "byteOffset": {v_off}, "byteLength": {}, "byteStride": 12, "count": 3, "mode": "ATTRIBUTES"}}}}}},
            {{"buffer": 1, "byteOffset": 36, "byteLength": 12, "extensions": {{"EXT_meshopt_compression": {{"buffer": 0, "byteOffset": {i_off}, "byteLength": {}, "byteStride": 4, "count": 3, "mode": "TRIANGLES"}}}}}},
            {{"buffer": 0, "byteOffset": {t_off}, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": {u_off}, "byteLength": 24}}
        ],
        "accessors": [
            {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}},
            {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}},
            {{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"}},
            {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}}
        ]
    }}"#, bin.len(), v_enc.len(), i_enc.len());
    let m = trilit::gltf::from_slice(json.as_bytes(), None, "mopt_test", trilit::gltf::Options::default()).expect("decode meshopt gltf");
    assert!(m.warnings.is_empty(), "unexpected warnings: {:?}", m.warnings);
    let pr = &m.parts[0].prims[0];
    assert_eq!(pr.idx, vec![0, 1, 2]);
    assert_eq!(pr.verts[1].pos, [1.0, 0.0, 0.0]);
    assert_eq!(pr.verts[2].pos, [0.0, 1.0, 0.0]);
    assert!(pr.mat.has_tangent, "vertex TANGENT should set has_tangent=true");
    assert_eq!(pr.verts[0].ext, [1.0, 0.0, 0.0, 1.0]);
    // KHR_texture_transform on normalTexture was baked into UV since baseColor had no transform
    assert!((pr.verts[1].uv[0] - 4.5).abs() < 1e-5 && (pr.verts[2].uv[1] - 2.25).abs() < 1e-5, "got {:?}", pr.verts[1].uv);
}
