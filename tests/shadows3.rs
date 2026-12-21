//! GPU verification test for 3-cascade shadow maps (`Env::shadow_half3`).
//!   cargo test --release --test shadows3
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 160;
const H: u32 = 120;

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
            v.push(Vertex { pos: ((n + a * s + b * t) * 0.5).into(), nrm: n.into(), uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] });
        }
        i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    (v, i)
}

#[test]
fn third_shadow_cascade_covers_distant_ground() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (cv, ci) = cube();
    let render = |h2: f32, h3: f32, tag: &str| -> u8 {
        let mut sc = Scene::default();
        // Large ground plane + wide overhead blocker at y = 110 m (outside cascade 0 = 12m and cascade 1 = 40m, inside cascade 2 = 180m!)
        sc.parts.push(Part::new(
            "ground", cv.clone(), ci.clone(),
            Material { base: [0.8, 0.8, 0.8, 1.0], ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(600.0, 600.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))],
        ));
        sc.parts.push(Part::new(
            "canopy", cv.clone(), ci.clone(),
            Material { base: [0.4, 0.4, 0.4, 1.0], ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(40.0, 40.0, 1.0), Quat::IDENTITY, Vec3::new(0.0, 110.0, 12.0))],
        ));
        sc.env = Some(Env {
            sun_dir: Vec3::new(0.0, 0.0, 1.0).into(), // straight overhead sun
            sun: [3.0, 3.0, 3.0],
            hemi_sky: [0.1; 3],
            hemi_ground: [0.1; 3],
            shadow: true,
            shadow_half: 12.0,
            shadow_half2: h2,
            shadow_half3: h3,
            shadow_size: 512,
            ..Env::default()
        });
        let eye = Vec3::new(0.0, 0.0, 25.0);
        let at = Vec3::new(0.0, 110.0, 0.0);
        let fov_y = 45f32.to_radians();
        let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.1);
        let vw = View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: eye, fov_y };
        let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
        r.set_scene(&sc);
        let out = std::env::temp_dir().join(format!("trilit_csm3_{tag}.png"));
        for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out.as_path())).expect("frame"); }
        image::open(&out).expect("read").to_rgba8().get_pixel(W / 2, H / 2)[0]
    };
    let lit_2cas = render(35.0, 0.0, "2cas");
    let sh_3cas = render(35.0, 180.0, "3cas");
    eprintln!("3-cascade shadow at 110m: 2-cascade(lit)={lit_2cas}, 3-cascade(shadowed)={sh_3cas}");
    assert!(lit_2cas > sh_3cas + 60, "3rd shadow cascade should shadow ground at 110m (2cas={lit_2cas}, 3cas={sh_3cas})");
}

/// A caster that moves inside far cascade 1 updates its shadow within two frames with fixed periods (`shadow_far_hz` 0),
/// and within about 1/30 s at the default rate even when frames come much faster.
#[test]
fn far_cascade_redraw_follows_shadow_far_hz() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (cv, ci) = cube();
    let canopy_at = |x: f32| Mat4::from_scale_rotation_translation(Vec3::new(10.0, 10.0, 1.0), Quat::IDENTITY, Vec3::new(x, 30.0, 8.0));
    let run = |hz: [f32; 2], tag: &str| -> (usize, f32) {
        let mut sc = Scene::default();
        sc.parts.push(Part::new("ground", cv.clone(), ci.clone(), Material { base: [0.8, 0.8, 0.8, 1.0], ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(400.0, 400.0, 0.2), Quat::IDENTITY, Vec3::new(0.0, 0.0, -0.1))]));
        // Blocker 30 m ahead: outside cascade 0 (12 m), inside cascade 1 (35 m)
        sc.parts.push(Part::new("canopy", cv.clone(), ci.clone(), Material { base: [0.4, 0.4, 0.4, 1.0], ..Default::default() }, vec![canopy_at(0.0)]));
        sc.env = Some(Env { sun_dir: [0.0, 0.0, 1.0], sun: [3.0; 3], hemi_sky: [0.1; 3], hemi_ground: [0.1; 3], shadow: true,
            shadow_half: 12.0, shadow_half2: 35.0, shadow_half3: 0.0, shadow_size: 512, ..Env::default() });
        let (eye, at) = (Vec3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 30.0, 0.0));
        let fov_y = 45f32.to_radians();
        let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.1);
        let vw = View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: eye, fov_y };
        let mut opt = Options::default();
        opt.tune.shadow_far_hz = hz;
        let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
        r.set_scene(&sc);
        let out = std::env::temp_dir().join(format!("trilit_csm_hz_{tag}.png"));
        let centre = |r: &mut Renderer| -> u8 {
            r.frame(Some(&vw), None, Some(out.as_path())).expect("frame");
            image::open(&out).expect("read").to_rgba8().get_pixel(W / 2, H / 2)[0]
        };
        // Settle with plain frames (no read-back) so the frame interval reflects fast frames
        for _ in 0..60 { r.frame(Some(&vw), None, None).expect("frame"); }
        let dark = centre(&mut r);
        let id = r.part("canopy").expect("canopy");
        r.update_instances(id, 0, &[canopy_at(40.0)]);
        let t0 = std::time::Instant::now();
        for k in 1..=200 {
            let v = centre(&mut r);
            if v > dark + 60 { return (k, t0.elapsed().as_secs_f32()); }
        }
        panic!("{tag}: far shadow never followed the moved caster (dark {dark})");
    };
    let (n_fixed, _) = run([0.0, 0.0], "fixed");
    let (n_rate, t_rate) = run([30.0, 15.0], "rate");
    eprintln!("far shadow follows a moved caster: fixed periods after {n_fixed} frames; 30 Hz after {n_rate} frames, {:.1} ms", t_rate * 1e3);
    assert!(n_fixed <= 2, "fixed period 2: shadow followed after {n_fixed} frames");
    assert!(t_rate < 1.0 / 30.0 + 0.05, "30 Hz floor: shadow followed after {:.1} ms", t_rate * 1e3);
}
