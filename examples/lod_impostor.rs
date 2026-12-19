//! Level of detail for a forest: each tree is a trunk and a crown of leaf cards. The renderer
//! builds simpler meshes for distance (`Part::lod_auto`), bakes a billboard atlas of the tree on
//! the GPU when the scene is loaded (`Scene::imp_bakes`), and cross-fades from the 3D tree to the
//! billboard (material mode 4) once a tree is only a few dozen pixels tall.
//!   cargo run --release --example lod_impostor
//!   cargo run --release --example lod_impostor -- --shot lod_impostor.png
mod common;
use common::*;
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Renderer, View};
use trilit::scene::{Image, ImpBake, ImpVar, Material, Part, Prim, Scene, Vertex};

/// Screen height [px] at which a tree turns into a billboard, and the cross-fade width.
const IMP_PX: f32 = 60.0;
const FADE: f32 = 0.2;
const HALF: f32 = 4.0; // half size of the billboard frame [m]
const CY: f32 = 4.2;   // centre height of the billboard frame [m]

struct Forest;

fn v(p: Vec3, n: Vec3, uv: [f32; 2]) -> Vertex { Vertex { pos: p.into(), nrm: n.into(), uv, col: [1.0; 4], ext: [0.0; 4] } }

/// Trunk: an 8-sided tapered cylinder.
fn trunk() -> (Vec<Vertex>, Vec<u32>) {
    let (mut vs, mut is) = (vec![], vec![]);
    for k in 0..=8 {
        let a = k as f32 / 8.0 * std::f32::consts::TAU;
        let n = Vec3::new(a.cos(), a.sin(), 0.0);
        vs.push(v(n * 0.28, n, [k as f32 / 8.0, 0.0]));
        vs.push(v(n * 0.12 + Vec3::Z * 5.0, n, [k as f32 / 8.0, 4.0]));
    }
    for k in 0..8u32 { let b = k * 2; is.extend([b, b + 2, b + 3, b, b + 3, b + 1]); }
    (vs, is)
}

/// Crown: crossed leaf cards scattered in an ellipsoid around (0, 0, 5).
fn crown(rng: &mut Rng) -> (Vec<Vertex>, Vec<u32>) {
    let (mut vs, mut is) = (vec![], vec![]);
    for _ in 0..90 {
        let d = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)).normalize_or_zero() * rng.f().sqrt();
        let c = Vec3::new(d.x * 2.6, d.y * 2.6, 5.0 + d.z * 2.2);
        let a = rng.f() * std::f32::consts::TAU;
        let (u, w) = (Vec3::new(a.cos(), a.sin(), rng.range(-0.3, 0.3)).normalize() * 0.9, Vec3::Z * 0.9);
        let n = u.cross(w).normalize();
        let n = if n.dot(d) < 0.0 { -n } else { n };
        let k = vs.len() as u32;
        vs.extend([v(c - u - w, n, [0.0, 0.0]), v(c + u - w, n, [1.0, 0.0]), v(c + u + w, n, [1.0, 1.0]), v(c - u + w, n, [0.0, 1.0])]);
        is.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (vs, is)
}

/// Procedural textures: bark (opaque) and a leaf cluster with alpha.
fn bark_img() -> Image {
    let mut rng = Rng::new(5);
    let rgba = (0..32 * 32).flat_map(|_| { let g = rng.range(0.6, 1.0); [(92.0 * g) as u8, (70.0 * g) as u8, (52.0 * g) as u8, 255] }).collect();
    Image { w: 32, h: 32, rgba }
}
fn leaf_img() -> Image {
    let n = 64;
    let mut rng = Rng::new(9);
    let blobs: Vec<(f32, f32, f32)> = (0..14).map(|_| (rng.range(0.15, 0.85), rng.range(0.15, 0.85), rng.range(0.08, 0.16))).collect();
    let mut rgba = vec![0u8; n * n * 4];
    for y in 0..n { for x in 0..n {
        let (px, py) = ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
        let inside = blobs.iter().any(|&(bx, by, r)| (px - bx).powi(2) + (py - by).powi(2) < r * r);
        let g = 0.75 + 0.25 * ((x * 7 + y * 3) % 5) as f32 / 4.0;
        rgba[(y * n + x) * 4..][..4].copy_from_slice(&[(58.0 * g) as u8, (96.0 * g) as u8, (40.0 * g) as u8, if inside { 255 } else { 0 }]);
    } }
    Image { w: n as u32, h: n as u32, rgba }
}

impl Demo for Forest {
    fn scene(&mut self) -> Scene {
        let mut sc = Scene::default();
        let (pv, pi) = plane(1);
        sc.parts.push(Part::new("ground", pv, pi, Material { base: rgb(0x6d7f45), ..Default::default() }, vec![Mat4::from_scale(Vec3::new(4000.0, 4000.0, 1.0))]));
        sc.images.push(bark_img()); let bark = 0;
        sc.images.push(leaf_img()); let leaf = 1;
        sc.images.push(Image { w: 0, h: 0, rgba: vec![] }); let atlas = 2; // filled by the GPU bake
        let mut rng = Rng::new(21);
        let (wood, leaves) = (trunk(), crown(&mut rng));
        sc.imp_bakes.push(ImpBake { name: "tree".into(), vars: vec![ImpVar { wood: wood.clone(), leaf: leaves.clone(), half: HALF, cy: CY }], bark, leaf, out: atlas });

        // 6 000 trees on a 1.2 km square, random size and turn.
        let insts: Vec<Mat4> = (0..6000).map(|_| {
            let p = Vec3::new(rng.range(-600.0, 600.0), rng.range(-100.0, 1100.0), 0.0);
            let s = rng.range(0.7, 1.3);
            Mat4::from_scale_rotation_translation(Vec3::splat(s), Quat::from_rotation_z(rng.f() * 6.283), p)
        }).collect();
        let cols = vec![[1.0, 0.0, 0.0]; insts.len()];
        // Screen size [m per pixel] at which the swap happens.
        let e_sw = 2.0 * HALF / IMP_PX;
        let swap = [e_sw, FADE];
        let prims = vec![
            Prim { verts: wood.0, idx: wood.1, mat: Material { base: [1.0; 4], image: Some(bark), cut: 0.001, mode: 2, swap, ..Default::default() } },
            Prim { verts: leaves.0, idx: leaves.1, mat: Material { base: [1.0; 4], image: Some(leaf), cut: 0.45, double: true, mode: 1, swap, ..Default::default() } },
        ];
        // Beyond the swap the 3D tree is not drawn at all (an empty LOD level).
        sc.parts.push(Part { name: "tree".into(), prims, instances: insts.clone(), icol: Some(cols.clone()), lods: vec![(0.5 * e_sw, vec![vec![], vec![]])], lod_auto: true, lod_shape: 0 });
        // Billboard: uv = position in the frame, vertex positions only bound the frame for culling.
        let q = |x: f32, y: f32, k: f32| Vertex { pos: [k * HALF, k * HALF, CY + k * HALF], nrm: [0.0, 0.0, 1.0], uv: [x, y], col: [1.0; 4], ext: [0.0; 4] };
        let quad = vec![q(-0.5, -0.5, -1.0), q(0.5, -0.5, 1.0), q(0.5, 0.5, 1.0), q(-0.5, 0.5, -1.0)];
        let mat = Material { base: [1.0; 4], image: Some(atlas), cut: 0.5, double: true, mode: 4, swap, imp: [HALF, CY, 0.0, 0.0], no_cast: true, ..Default::default() };
        sc.parts.push(Part { name: "tree-billboard".into(), prims: vec![Prim { verts: quad, idx: vec![], mat }], instances: insts, icol: Some(cols),
            lods: vec![(0.5 * e_sw * (1.0 - FADE) * 0.6, vec![vec![0, 1, 2, 0, 2, 3]])], lod_auto: true, lod_shape: 0 });
        sc
    }
    fn update(&mut self, r: &mut Renderer, t: f32) -> View {
        let eye = Vec3::new(0.0, -60.0 + t * 8.0, 14.0);
        camera(r, eye, eye + Vec3::new(0.0, 100.0, -12.0), 60.0)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> { run("trilit: lod_impostor", Forest) }
