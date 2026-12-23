//! Muddy water of a river (`Sea::plume`): the picture shows the mud where `SeaPlume::density` has it, green where it is thin and
//! brown where it is thick, also far from the world origin; outside of it the water is untouched.
//!   cargo test --release --test sea_plume
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Scene};
use trilit::sea::{Sea, SeaPlume};

const W: u32 = 400;

fn shoot(r: &mut Renderer, sea: &Sea, at: [f32; 2]) -> image::RgbImage {
    let eye = Vec3::new(at[0], at[1], 300.0);
    let fov = 90f32.to_radians();
    let v = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join("trilit_sea_plume.png");
    r.set_sea(Some(sea));
    r.frame(Some(&v), None, None).expect("frame");
    r.frame(Some(&v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgb8()
}

#[test]
fn mud_where_the_density_says() {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    // No sun, whose glitter is white in either water; light from a white sky, so the colours are those of the water
    r.set_scene(&Scene { env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], ..Default::default() }), ..Default::default() });
    r.water = [3.0, 1.0, 0.0];
    for (name, o, bend) in [("near", [0.0f32, 0.0], 0.0f32), ("bent, far", [21000.0, -8000.0], 0.4)] {
        let p = SeaPlume { mouth: [o[0] - 200.0, o[1] - 40.0], dir: [0.8, 0.6], half_width: 40.0, reach: 300.0, bend, carried: 130.0, ..Default::default() };
        let plain = shoot(&mut r, &Sea::default(), o);
        let img = shoot(&mut r, &Sea { plume: Some(p), ..Default::default() }, o);
        // Red and green light (linear) added by thin and by thick mud, and pixels
        let light = |v: u8| (v as f64 / 255.0).powf(2.2) * 1000.0;
        let mut sum = [[0f64; 3]; 2];
        let (mut clear, mut wrong) = (0, 0);
        for (px, py, c) in img.enumerate_pixels() {
            let m = |k: u32| ((k as f32 + 0.5) / W as f32 * 2.0 - 1.0) * 300.0;
            let d = p.density(o[0] + m(px), o[1] - m(py));
            let b = plain.get_pixel(px, py);
            let e = [c[0] as i64 - b[0] as i64, c[1] as i64 - b[1] as i64];
            if d < 0.001 { clear += 1; wrong += (e[0].abs() + e[1].abs() > 2) as u32; }
            else if d > 0.4 || (0.02..0.08).contains(&d) { let s = &mut sum[(d > 0.4) as usize]; s[0] += light(c[0]) - light(b[0]); s[1] += light(c[1]) - light(b[1]); s[2] += 1.0; wrong += (e[1] <= 0) as u32; }
        }
        let [thin, thick] = sum.map(|s| [s[0] / s[2], s[1] / s[2]]);
        println!("{name}: {sum:?} {thin:?} {thick:?}, {clear} clear, {wrong} wrong");
        assert!(sum[0][2] > 5000.0 && sum[1][2] > 1000.0 && clear > 20_000, "{name}");
        assert!(wrong < 160, "{name}: {wrong} pixels are not what the density says");
        // Thin mud turns the water green, thick mud adds the red
        assert!(thin[1] > 1.5 * thin[0] && thick[0] > 1.5 * thin[0] && thick[0] / thick[1] > 1.3 * thin[0] / thin[1], "{name}: {thin:?} {thick:?}");
    }
}
