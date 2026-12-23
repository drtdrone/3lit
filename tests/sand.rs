//! Sand at the sea: just bared by a wave it mirrors the sky, seconds later air is in it and it is matt and darker than dry sand
//! and foam of the wave lies on it for a few seconds (Sea::trails)
//!   cargo test --release --test sand
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaWave};

const W: u32 = 320;

/// Pictures of level sand for each (seconds after the water has gone, Sea::trails); None = no sea, dry sand
/// `name` keeps the pictures of tests that run at the same time apart
fn looks(name: &str, at: &[(Option<f64>, bool)]) -> Vec<image::RgbImage> {
    // Bed level at 0.1 m under a single long wave, so one moment bares all of it
    let v = |x: f32, y: f32| Vertex { pos: [x, y, 0.1], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [0.6, 0.52, 0.4, 1.0], ext: [1.0, 0.0, 0.0, 0.0] };
    let part = Part::new("sand", vec![v(-50.0, -50.0), v(50.0, -50.0), v(50.0, 50.0), v(-50.0, 50.0)], vec![0, 1, 2, 0, 2, 3], Material { base: [1.0; 4], ground: true, sand: true, ..Default::default() }, vec![Mat4::IDENTITY]);
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene(&Scene { env: Some(Env { shadow: false, ..Default::default() }), parts: vec![part], ..Default::default() });
    let (eye, fwd) = (Vec3::new(0.0, 0.0, 1.8), Vec3::new(0.0, 1.0, -0.25).normalize());
    let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(0.3, 1.0, 0.05) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye, fov_y: 0.3 };
    let omega = std::f64::consts::TAU / 24.0;
    at.iter().map(|&(t, trails)| {
        let bared = (0.1f64 / 0.5).acos() / omega;
        let sea = t.map(|t| Sea { waves: vec![SeaWave::at([1.0, 0.0], omega * omega / 9.81, omega, 0.5, 0.0, bared + t, [0.0, 0.0])], trails, ..Default::default() });
        r.set_sea(sea.as_ref());
        let out = std::env::temp_dir().join(format!("trilit_sand_{name}.png"));
        for _ in 0..2 { r.frame(Some(&view), None, None).expect("frame"); }
        r.frame(Some(&view), None, Some(out.as_path())).expect("frame");
        image::open(&out).expect("read shot").to_rgb8()
    }).collect()
}

#[test]
fn air_enters_seconds_after_the_wave() {
    let l = looks("air", &[(None, false), (Some(0.7), false), (Some(1.6), false), (Some(7.0), false)]);
    let mean = |i: usize| l[i].as_raw().iter().map(|&c| c as f64).sum::<f64>() / l[i].as_raw().len() as f64;
    let (dry, one, two, late) = (mean(0), mean(1), mean(2), mean(3));
    assert!(one > late + 25.0 && two > late + 15.0, "no shine after the wave: 0.7 s {one:.0}, 1.6 s {two:.0}, 7 s {late:.0}");
    assert!(late < dry - 15.0, "damp sand {late:.0} not darker than dry {dry:.0}");
}

#[test]
fn foam_stays_behind_for_a_while() {
    let l = looks("foam", &[(Some(1.6), false), (Some(1.6), true), (Some(7.0), false), (Some(7.0), true)]);
    // Share of the pixels that foam changes to be seen: wet sand mirrors the sky as bright as foam, so not the mean brightness
    let foam = |a: usize, b: usize| l[a].pixels().zip(l[b].pixels()).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 12)).count() as f64 / (W * W) as f64;
    let (soon, late) = (foam(0, 1), foam(2, 3));
    assert!(soon > 0.1, "foam on {soon:.3} of the sand 1.6 s after the wave");
    assert!(late == 0.0, "foam on {late:.3} of the sand after 7 s");
}
