//! Leaf cards thinned with distance (`lod::card_lods`): near trees stay as they are, far crowns keep their cover with far fewer triangles,
//! and moving past a level boundary changes nothing at once.
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Prim, Scene, Vertex};

const SIZE: (u32, u32) = (320, 320);
const FOV: f32 = 0.6;
/// Thinning starts where a pixel covers this much [m]; 30 % of the cards are left at the end
const FROM: f32 = 0.05;
const MIN: f32 = 0.3;

fn kpx() -> f32 { SIZE.1 as f32 / (2.0 * (FOV * 0.5).tan()) }

/// A crown of 400 square cards in a ball of 5 m around (0, 0, 8) and a trunk, thinned from `thin` [m per pixel] on
fn tree(thin: Option<f32>) -> Part {
    let mut seed = 7u32;
    let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1u32 << 24) as f32 };
    let (mut v, mut i) = (vec![], vec![]);
    while v.len() < 1600 {
        let c = Vec3::new(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0);
        if c.length() > 1.0 { continue; }
        let q = Quat::from_euler(glam::EulerRot::XYZ, rnd() * 6.0, rnd() * 6.0, rnd() * 6.0);
        let b = v.len() as u32;
        for (x, y) in [(-0.35, -0.35), (0.35, -0.35), (0.35, 0.35), (-0.35, 0.35)] {
            v.push(Vertex { pos: (c * 5.0 + Vec3::Z * 8.0 + q * Vec3::new(x, y, 0.0)).into(), nrm: (q * Vec3::Z).into(), uv: [x, y], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    let leaf = Prim { verts: v, idx: i, mat: Material { base: [0.1, 0.5, 0.1, 1.0], cut: 0.45, double: true, mode: 1, ..Default::default() } };
    let (mut v, mut i) = (vec![], vec![]);
    for r in 0..=12u32 { for k in 0..=16u32 {
        let a = k as f32 / 16.0 * std::f32::consts::TAU;
        v.push(Vertex { pos: [a.cos() * 0.3, a.sin() * 0.3, r as f32 * 0.6], nrm: [a.cos(), a.sin(), 0.0], uv: [k as f32 / 16.0, r as f32], col: [1.0; 4], ext: [0.0; 4] });
        if r < 12 && k < 16 { let b = r * 17 + k; i.extend([b, b + 1, b + 18, b, b + 18, b + 17]); }
    } }
    let bark = Prim { verts: v, idx: i, mat: Material { base: [0.3, 0.2, 0.1, 1.0], mode: 2, ..Default::default() } };
    let mut p = Part { name: "tree".into(), prims: vec![bark, leaf], instances: vec![Mat4::IDENTITY], icol: None, lods: vec![], lod_auto: false, lod_shape: 0 };
    if let Some(from) = thin { trilit::lod::card_lods(&mut p, from, MIN, trilit::render::Tune::default().lod_px); }
    p
}

struct Shot { rgb: Vec<u8>, tris: u64 }
/// The tree from `px` [m per pixel] away against the sky
fn shots(thin: bool, px: &[f32]) -> Vec<Shot> { shots_of(&Scene { env: Some(Env { fog_mode: 0, ..Default::default() }), parts: vec![tree(thin.then_some(FROM))], ..Default::default() }, Vec3::Y, px) }
/// The scene around (0, 0, 8) seen in direction `fwd` from `px` [m per pixel] away
fn shots_of(sc: &Scene, fwd: Vec3, px: &[f32]) -> Vec<Shot> {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless(SIZE, &opt).expect("renderer");
    r.set_scene(sc);
    // A folder per call: the tests of this file run side by side
    static CALL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("trilit_card_lods_{}_{}", std::process::id(), CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).expect("folder");
    let out = px.iter().enumerate().map(|(k, m)| {
        let eye = Vec3::Z * 8.0 - fwd * m * kpx();
        let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(FOV, 1.0, 0.1) * Mat4::look_to_rh(eye, fwd, if fwd.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z }), eye, fwd, focus: Vec3::Z * 8.0, fov_y: FOV };
        let p = dir.join(format!("{k}.png"));
        r.frame(Some(&v), None, None).expect("frame");
        r.frame(Some(&v), None, Some(&p)).expect("shot");
        Shot { rgb: image::open(&p).expect("picture").to_rgb8().into_raw(), tris: r.drawn.1 }
    }).collect();
    let _ = std::fs::remove_dir_all(&dir);
    out
}
/// Pixels where the tree hides the sky (the sky is always bluer than it is green)
fn cover(s: &Shot) -> f32 { s.rgb.chunks(3).filter(|c| c[1] > c[2] || c[0] > c[2]).count() as f32 }

#[test]
fn near_trees_stay_the_same() {
    let (a, b) = (shots(false, &[FROM * 0.8]), shots(true, &[FROM * 0.8]));
    assert_eq!(a[0].tris, b[0].tris);
    let diff = a[0].rgb.iter().zip(&b[0].rgb).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    assert!(diff <= 1, "largest difference {diff}");
}

#[test]
fn far_crowns_keep_their_cover_with_fewer_triangles() {
    let px = [FROM * 1.8, FROM / MIN * 1.3];
    let (a, b) = (shots(false, &px), shots(true, &px));
    for (k, (a, b)) in a.iter().zip(&b).enumerate() {
        let (ca, cb) = (cover(a), cover(b));
        println!("{} m/px: cover {ca} -> {cb}, triangles {} -> {}", px[k], a.tris, b.tris);
        assert!((cb / ca - 1.0).abs() < 0.08, "cover {ca} -> {cb}");
        assert!(b.tris as f32 <= a.tris as f32 * [0.75, 0.4][k], "triangles {} -> {}", a.tris, b.tris);
    }
}

#[test]
fn a_level_change_is_not_seen() {
    // Find every distance where the triangle count changes on the way out and compare the pictures just before and just after it:
    // the camera has hardly moved, so all that differs is the switch itself
    let coarse: Vec<f32> = (0..160).map(|k| FROM * 0.95 * 1.01f32.powi(k)).collect();
    let s = shots(true, &coarse);
    let at: Vec<usize> = (0..s.len() - 1).filter(|&k| s[k].tris != s[k + 1].tris).collect();
    assert!(at.len() >= 3, "levels used: {}", at.len());
    for k in at {
        let (mut a, mut b) = (coarse[k], coarse[k + 1]);
        while b / a > 1.0002 { // 20 points between, then the pair around the change
            let px: Vec<f32> = (0..=20).map(|i| a + (b - a) * i as f32 / 20.0).collect();
            let s = shots(true, &px);
            let i = (0..20).find(|&i| s[i].tris != s[i + 1].tris).expect("the change");
            (a, b) = (px[i], px[i + 1]);
        }
        let s = shots(true, &[a, b]);
        let changed = s[0].rgb.chunks(3).zip(s[1].rgb.chunks(3)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 20)).count();
        println!("{} -> {} triangles at {a} m/px: {changed} of {} pixels change", s[0].tris, s[1].tris, cover(&s[0]));
        assert!(changed as f32 <= cover(&s[0]) * 0.005, "{changed} pixels change at once");
    }
}

#[test]
fn a_near_tree_casts_its_whole_shadow_in_the_second_cascade() {
    // Seen from straight above, nearer than the thinning starts; the first cascade ends before the shadow, so only the second holds it
    let floor = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let shot = |thin: bool, shadow: bool| {
        let ground = Part::new("ground", vec![floor(-60.0, -60.0), floor(60.0, -60.0), floor(60.0, 60.0), floor(-60.0, 60.0)], vec![0, 1, 2, 0, 2, 3], Material { base: [0.5, 0.5, 0.5, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
        let env = Env { fog_mode: 0, sun_dir: Vec3::new(0.6, 0.0, 0.5).normalize().into(), shadow, shadow_half: 1.0, shadow_half2: 40.0, ..Default::default() };
        shots_of(&Scene { env: Some(env), parts: vec![ground, tree(thin.then_some(FROM * 2.0))], ..Default::default() }, -Vec3::Z, &[FROM * 0.95]).remove(0)
    };
    let (none, a, b) = (shot(false, false), shot(false, true), shot(true, true));
    let changed = |x: &Shot, y: &Shot| x.rgb.chunks(3).zip(y.rgb.chunks(3)).filter(|(p, q)| p[1].abs_diff(q[1]) > 8).count();
    let (shadow, diff) = (changed(&none, &a), changed(&a, &b));
    println!("{shadow} pixels in shadow, {diff} differ with thinning");
    assert!(shadow > 1000, "the shadow is in view: {shadow}");
    assert!(diff * 100 < shadow, "{diff} of {shadow} shadow pixels differ");
}
