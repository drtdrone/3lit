//! Line between two waters (`Sea::front`): the picture shows each water on the side where `SeaFront::distance` has it, for an open
//! line and for a patch, also far from the world origin; without a front nothing changes.
//!   cargo test --release --test sea_front
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Scene};
use trilit::sea::{Sea, SeaFront};

const W: u32 = 400;

fn shoot(r: &mut Renderer, sea: &Sea, at: [f32; 2]) -> image::RgbImage {
    let eye = Vec3::new(at[0], at[1], 300.0);
    let fov = 90f32.to_radians();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join("trilit_sea_front.png");
    r.set_sea(Some(sea));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgb8()
}

#[test]
fn each_water_on_its_side() {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    // No sun, whose glitter is white in either water; light from a white sky, so the colours are those of the water
    r.set_scene(&Scene { env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], ..Default::default() }), ..Default::default() });
    r.water = [3.0, 1.0, 0.0];
    let open = vec![[-250.0, -200.0], [-40.0, -60.0], [30.0, 90.0], [220.0, 160.0]];
    let patch = vec![[-120.0, -120.0], [130.0, -90.0], [110.0, 130.0], [-90.0, 100.0], [-120.0, -120.0]];
    for (name, line, o) in [("open", open.clone(), [0.0f32, 0.0]), ("patch", patch, [0.0, 0.0]), ("far", open, [21000.0, -8000.0])] {
        let line = line.iter().map(|p: &[f32; 2]| [p[0] + o[0], p[1] + o[1]]).collect();
        let f = SeaFront { line, drift: [40.0, -25.0], foam: 0.0, ..Default::default() };
        let sea = Sea { front: Some(f.clone()), ..Default::default() };
        let img = shoot(&mut r, &sea, o);
        let (mut n, mut other, mut wrong) = (0, 0, 0);
        for (px, py, c) in img.enumerate_pixels() {
            let m = |k: u32| ((k as f32 + 0.5) / W as f32 * 2.0 - 1.0) * 300.0;
            let d = f.distance(o[0] + m(px), o[1] - m(py));
            // The shader winds the line by small detail on top
            if d.abs() < 5.0 * f.width { continue; }
            n += 1;
            other += (d > 0.0) as u32;
            // Muddy water is greener than blue, clear water the other way round
            if (c[1] as i32 >= c[2] as i32) != (d > 0.0) { wrong += 1; }
        }
        assert!(n > 90_000 && other > n / 12 && other < n * 11 / 12, "{name}: {other} of {n}");
        assert!(wrong * 500 < n, "{name}: {wrong} of {n} pixels show the wrong water");
        assert_eq!(f.share(o[0] + 5000.0, o[1] - 5000.0), 0.0);
    }
    // One point is no line
    let plain = shoot(&mut r, &Sea::default(), [0.0; 2]);
    let one = shoot(&mut r, &Sea { front: Some(SeaFront { line: vec![[0.0; 2]], ..Default::default() }), ..Default::default() }, [0.0; 2]);
    assert!(plain == one);
}
