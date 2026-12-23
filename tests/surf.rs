//! Waves breaking at a beach: foam on the crests and behind them where the water is shallow for their height, none where it is deep
//! or the sea is calm.
//!   cargo test --release --test surf
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaWave};

const W: u32 = 400;

#[test]
fn waves_break_in_shallow_water_only() {
    // Black bed, 5 m deep at x = -100 and dry from x = 0 on
    let v = |x: f32, y: f32| Vertex { pos: [x, y, 0.05 * x], nrm: [-0.05, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let bed = Part::new("bed", vec![v(-400.0, -300.0), v(100.0, -300.0), v(100.0, 300.0), v(-400.0, 300.0)], vec![0, 1, 2, 0, 2, 3], Material { base: [0.0, 0.0, 0.0, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene_copy(true);
    r.set_scene(&Scene { env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], ..Default::default() }), parts: vec![bed], ..Default::default() });
    r.water = [2.0, 1.0, 0.0];
    let eye = Vec3::new(-60.0, 0.0, 60.0);
    let fov = 90f32.to_radians();
    let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let omega = std::f64::consts::TAU / 7.0;
    // Share of foam for x = -120 .. 0 in steps of 5 m
    let mut foam = |amp: f64, t: f64| {
        r.set_sea(Some(&Sea { waves: vec![SeaWave::at([1.0, 0.0], omega * omega / 9.81, omega, amp, 0.0, t, [0.0; 2])], ..Default::default() }));
        let out = std::env::temp_dir().join("trilit_surf.png");
        r.frame(Some(&view), None, None).expect("frame");
        r.frame(Some(&view), None, Some(out.as_path())).expect("frame");
        let img = image::open(&out).expect("read shot").to_rgb8();
        let mut n = [0u32; 24];
        // White where red comes near blue; the sea itself is blue green
        for (x, _, c) in img.enumerate_pixels() { if c[0] > 150 && c[2] as i32 - (c[0] as i32) < 40 { n[(x * 24 / W) as usize] += 1; } }
        n.map(|n| n as f32 * 24.0 / (W * W) as f32)
    };
    let (mut most, mut deep) = ([0.0f32; 24], 0.0f32);
    for k in 0..14 {
        let f = foam(0.8, k as f64 * 0.5);
        for i in 0..24 { most[i] = most[i].max(f[i]); }
        deep = deep.max(f[..8].iter().cloned().fold(0.0, f32::max));
    }
    // 0.8 m crests: at rest 4 m deep and more up to x = -80, about 1 m at x = -20
    assert!(deep < 0.01, "foam in deep water: {deep}");
    assert!(most[18] > 0.5 && most[20] > 0.5, "no surf in shallow water: {most:?}");
    let calm = foam(0.03, 0.0);
    assert!(calm[..20].iter().all(|&f| f < 0.01), "surf on a calm sea: {calm:?}");
}
