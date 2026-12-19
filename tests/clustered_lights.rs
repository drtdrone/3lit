//! GPU verification tests for Clustered Forward+ light culling and dynamic water lighting.
//!   cargo test --release --test clustered_lights
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Light, Material, Part, Scene, Spot, Vertex};

const W: u32 = 320;
const H: u32 = 180;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let (mut v, mut i) = (vec![], vec![]);
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X),
    ] {
        let k = v.len() as u32;
        for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            v.push(Vertex {
                pos: ((n + a * s + b * t) * 0.5).into(),
                nrm: n.into(),
                uv: [(s + 1.0) * 0.5, (t + 1.0) * 0.5],
                col: [1.0; 4],
                ext: [0.0; 4],
            });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

fn view(eye: Vec3, at: Vec3) -> View {
    let fov_y = 50f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

fn render_shot(name: &str, sc: &Scene, v: &View, lights: &[Light], clustered: bool) -> image::RgbaImage {
    let mut opt = Options::default();
    opt.tune.light_clusters = clustered;
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene(sc);
    r.set_lights(lights);
    let out = std::env::temp_dir().join(format!("trilit_cluster_{name}.png"));
    for k in 0..4 {
        r.frame(Some(v), None, (k == 3).then_some(out.as_path())).expect("frame");
    }
    image::open(&out).expect("read shot").to_rgba8()
}

/// 128 point and spot lights scattered across a field of pillars:
/// clustered culling must match the brute-force linear loop pixel-for-pixel.
#[test]
fn clustered_matches_linear_128_lights() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut sc = Scene::default();
    let (cv, ci) = cube();
    sc.parts.push(Part::new(
        "ground", cv.clone(), ci.clone(),
        Material { base: [0.6, 0.6, 0.58, 1.0], ..Default::default() },
        vec![Mat4::from_scale_rotation_translation(Vec3::new(300.0, 300.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))],
    ));
    let mut cols = Vec::new();
    for y in 0..10 {
        for x in 0..10 {
            cols.push(Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, 1.0, 3.0),
                Quat::IDENTITY,
                Vec3::new(x as f32 * 8.0 - 36.0, y as f32 * 8.0 - 10.0, 1.5),
            ));
        }
    }
    sc.parts.push(Part::new("pillars", cv, ci, Material { base: [0.85, 0.83, 0.8, 1.0], ..Default::default() }, cols));
    sc.env = Some(Env {
        sun_dir: Vec3::new(-0.5, 0.6, 0.05).normalize().into(),
        sun: [0.02, 0.02, 0.02],
        hemi_sky: [0.02, 0.03, 0.05],
        hemi_ground: [0.01; 3],
        shadow: false,
        zenith: [0.01, 0.015, 0.04],
        horizon: [0.05, 0.05, 0.07],
        sun_disc: [0.0; 3],
        ..Env::default()
    });

    let mut lights = Vec::with_capacity(128);
    for k in 0..128 {
        let gx = (k % 16) as f32 * 5.0 - 37.5;
        let gy = (k / 16) as f32 * 9.0 - 8.0;
        let gz = 1.2 + (k % 3) as f32 * 1.1;
        let col = match k % 3 {
            0 => [1.0, 0.45, 0.15],
            1 => [0.25, 0.75, 1.0],
            _ => [0.6, 1.0, 0.35],
        };
        let is_spot = k % 5 == 0;
        lights.push(Light {
            pos: [gx, gy, gz],
            color: col,
            intensity: if is_spot { 40.0 } else { 14.0 },
            range: if is_spot { 18.0 } else { 11.0 },
            spot: is_spot.then(|| Spot { dir: [0.0, 0.35, -0.94], inner: 0.2, outer: 0.55 }),
            shadow: k < 4 && is_spot,
        });
    }
    let v = view(Vec3::new(-18.0, -28.0, 14.0), Vec3::new(0.0, 20.0, 1.0));
    let img_clustered = render_shot("128_clustered", &sc, &v, &lights, true);
    let img_linear = render_shot("128_linear", &sc, &v, &lights, false);

    let (mut sum, mut max_d) = (0u64, 0u32);
    for (a, b) in img_clustered.pixels().zip(img_linear.pixels()) {
        let d = (0..3).map(|c| (a[c] as i32 - b[c] as i32).unsigned_abs()).max().unwrap();
        sum += d as u64;
        max_d = max_d.max(d);
    }
    let mean_d = sum as f64 / (W * H) as f64;
    eprintln!("128-light clustered vs linear: mean diff {mean_d:.4}/255, max diff {max_d}/255");
    assert!(mean_d < 0.05 && max_d <= 2, "clustered lighting diverged from linear loop (mean {mean_d:.4}, max {max_d})");
}

/// Water surface must reflect dynamic lights (GGX specular glint + diffuse).
#[test]
fn water_reflects_dynamic_lights() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut sc = Scene::default();
    // Flat lake quad at z = 0, depth = 3 m (col.x = depth)
    let wv = vec![
        Vertex { pos: [-40.0, -40.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 0.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        Vertex { pos: [ 40.0, -40.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 0.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        Vertex { pos: [ 40.0,  40.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 1.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
        Vertex { pos: [-40.0,  40.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 1.0], col: [3.0, 0.0, 0.0, 0.0], ext: [0.0; 4] },
    ];
    let wi = vec![0, 1, 2, 0, 2, 3];
    let mut mat = Material { base: [0.04, 0.08, 0.12, 1.0], mode: 5, blend: true, ..Default::default() };
    mat.swap = [1.0, 0.0]; // lake
    mat.imp = [0.08, 0.14, 0.16, 0.3];
    sc.parts.push(Part::new("lake", wv, wi, mat, vec![Mat4::IDENTITY]));
    sc.env = Some(Env {
        sun_dir: Vec3::new(0.0, 1.0, -0.2).normalize().into(),
        sun: [0.0, 0.0, 0.0],
        hemi_sky: [0.02, 0.03, 0.05],
        hemi_ground: [0.01; 3],
        shadow: false,
        zenith: [0.01, 0.015, 0.03],
        horizon: [0.02, 0.025, 0.04],
        sun_disc: [0.0; 3],
        ..Env::default()
    });
    let v = view(Vec3::new(0.0, -14.0, 4.0), Vec3::new(0.0, 4.0, 0.0));
    let dark = render_shot("water_dark", &sc, &v, &[], true);
    let lit = render_shot(
        "water_lit", &sc, &v,
        &[Light { pos: [0.0, 6.0, 3.0], color: [1.0, 0.6, 0.2], intensity: 120.0, range: 35.0, spot: None, shadow: false }],
        true,
    );
    let mut peak_gain = 0i32;
    let mut gain_sum = 0i64;
    for (a, b) in dark.pixels().zip(lit.pixels()) {
        let la = a[0] as i32 + a[1] as i32 + a[2] as i32;
        let lb = b[0] as i32 + b[1] as i32 + b[2] as i32;
        let g = lb - la;
        peak_gain = peak_gain.max(g);
        gain_sum += g.max(0) as i64;
    }
    eprintln!("water dynamic light: peak RGB gain {peak_gain}, total positive gain {gain_sum}");
    assert!(peak_gain > 80 && gain_sum > 50_000, "expected bright dynamic light reflection on water (peak {peak_gain}, sum {gain_sum})");
}

/// Baked lights (`Renderer::set_baked_lights`) add only specular highlights: a Lambert-only material is unchanged,
/// a glossy one gets the lamp's reflection, and neither gets the lamp's diffuse light a second time.
#[test]
fn baked_lights_add_only_highlights() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (cv, ci) = cube();
    let lamp = [Light { pos: [0.0, 4.0, 3.0], color: [1.0, 0.9, 0.8], intensity: 60.0, range: 20.0, spot: None, shadow: false }];
    let v = view(Vec3::new(0.0, -6.0, 4.0), Vec3::new(0.0, 6.0, 0.0));
    let shot = |name: &str, rough: f32, mode: u8| {
        let mut sc = Scene::default();
        sc.parts.push(Part::new(
            "ground", cv.clone(), ci.clone(),
            Material { base: [0.5, 0.5, 0.5, 1.0], roughness: rough, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))],
        ));
        sc.env = Some(Env { sun: [0.0; 3], hemi_sky: [0.05; 3], hemi_ground: [0.05; 3], shadow: false, zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], ..Env::default() });
        let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
        r.set_scene(&sc);
        match mode { 1 => r.set_lights(&lamp), 2 => r.set_baked_lights(&lamp), _ => {} }
        let out = std::env::temp_dir().join(format!("trilit_baked_{name}.png"));
        for k in 0..4 { r.frame(Some(&v), None, (k == 3).then_some(out.as_path())).expect("frame"); }
        image::open(&out).expect("read shot").to_rgba8()
    };
    let stat = |a: &image::RgbaImage, b: &image::RgbaImage| {
        let (mut sum, mut max_d) = (0i64, 0i32);
        for (p, q) in a.pixels().zip(b.pixels()) {
            let d = (0..3).map(|c| p[c] as i32 - q[c] as i32).max().unwrap();
            sum += d as i64;
            max_d = max_d.max(d);
        }
        (sum as f64 / (W * H) as f64, max_d)
    };
    let (lam_none, lam_baked) = (shot("lam_none", 0.0, 0), shot("lam_baked", 0.0, 2));
    let (gl_none, gl_baked, gl_lit) = (shot("gl_none", 0.3, 0), shot("gl_baked", 0.3, 2), shot("gl_lit", 0.3, 1));
    let lam = stat(&lam_baked, &lam_none);
    let hl = stat(&gl_baked, &gl_none);
    let lit = stat(&gl_lit, &gl_none);
    eprintln!("lambert baked-none {lam:?}, glossy baked-none {hl:?}, glossy lit-none {lit:?}");
    assert!(lam.1 <= 1, "baked light changed a Lambert-only material");
    assert!(hl.1 >= 20, "baked light gave no highlight on a glossy material");
    assert!(hl.0 < lit.0 * 0.5, "baked light added more than its highlight");
}

/// Fixed lights (`Renderer::set_fixed_lights`) cast the same shadow from their cached map as a per-frame shadowed spot,
/// the cache fills within a few frames, and a part that starts to move is dropped from the cached shadow.
#[test]
fn fixed_light_shadows_match_per_frame() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (cv, ci) = cube();
    let lamp = |shadow| Light { pos: [1.5, 0.0, 6.0], color: [1.0, 0.95, 0.9], intensity: 200.0, range: 20.0,
        spot: Some(Spot { dir: [-0.2, 0.0, -1.0], inner: 0.5, outer: 0.9 }), shadow };
    let v = view(Vec3::new(0.0, -9.0, 7.0), Vec3::new(0.0, 0.0, 0.0));
    let pillar = Mat4::from_scale_rotation_translation(Vec3::new(1.0, 1.0, 3.0), Quat::IDENTITY, Vec3::new(0.0, 0.0, 1.5));
    let shot = |name: &str, mode: u8| {
        let mut sc = Scene::default();
        sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.6, 0.6, 0.6, 1.0], ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
        sc.parts.push(Part::new("pillar", cv.clone(), ci.clone(), Material { base: [0.6, 0.6, 0.6, 1.0], ..Default::default() }, vec![pillar]));
        sc.env = Some(Env { sun: [0.0; 3], hemi_sky: [0.02; 3], hemi_ground: [0.02; 3], shadow: false, zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], ..Env::default() });
        let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
        r.set_scene(&sc);
        match mode {
            0 => r.set_lights(&[lamp(false)]),
            1 => r.set_lights(&[lamp(true)]),
            _ => r.set_fixed_lights(&[lamp(true)], 1024),
        }
        assert_eq!(r.fixed_shadows_pending(), if mode >= 2 { 1 } else { 0 });
        if mode == 3 { let id = r.part("pillar").expect("pillar"); r.update_instances(id, 0, &[pillar]); }
        let out = std::env::temp_dir().join(format!("trilit_fixed_{name}.png"));
        for k in 0..4 { r.frame(Some(&v), None, (k == 3).then_some(out.as_path())).expect("frame"); }
        assert_eq!(r.fixed_shadows_pending(), 0, "cache not filled");
        image::open(&out).expect("read shot").to_rgba8()
    };
    let stat = |a: &image::RgbaImage, b: &image::RgbaImage| {
        let (mut sum, mut max_d, mut over) = (0i64, 0i32, 0u32);
        for (p, q) in a.pixels().zip(b.pixels()) {
            let d = (0..3).map(|c| (p[c] as i32 - q[c] as i32).abs()).max().unwrap();
            sum += d as i64; max_d = max_d.max(d); if d > 8 { over += 1; }
        }
        (sum as f64 / (W * H) as f64, max_d, over)
    };
    let (none, frame, fixed, moved) = (shot("none", 0), shot("frame", 1), shot("fixed", 2), shot("moved", 3));
    let shadow = stat(&frame, &none);
    let same = stat(&fixed, &frame);
    let gone = stat(&moved, &none);
    eprintln!("per-frame vs unshadowed {shadow:?}, cached vs per-frame {same:?}, moving part cached vs unshadowed {gone:?}");
    assert!(shadow.2 > 500, "the pillar casts no visible spot shadow");
    assert!(same.0 < 0.3 && same.2 < 40, "cached shadow differs from the per-frame shadow");
    assert!(gone.2 < shadow.2 / 10, "a moving part is still in the cached shadow");
}
