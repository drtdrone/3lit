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
