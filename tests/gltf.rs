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
