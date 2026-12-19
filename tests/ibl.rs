//! GPU verification test for procedural sky IBL (prefiltered cubemap + GGX BRDF LUT).
//!   cargo test --release --test ibl
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 160;
const H: u32 = 120;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn quad() -> (Vec<Vertex>, Vec<u32>) {
    let v = vec![
        Vertex { pos: [-2.0, -2.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 0.0], col: [1.0; 4], ext: [0.0; 4] },
        Vertex { pos: [ 2.0, -2.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 0.0], col: [1.0; 4], ext: [0.0; 4] },
        Vertex { pos: [ 2.0,  2.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [1.0, 1.0], col: [1.0; 4], ext: [0.0; 4] },
        Vertex { pos: [-2.0,  2.0, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0, 1.0], col: [1.0; 4], ext: [0.0; 4] },
    ];
    (v, vec![0, 1, 2, 0, 2, 3])
}

fn view() -> View {
    let eye = Vec3::new(0.0, -2.5, 2.5);
    let at = Vec3::ZERO;
    let fov_y = 45f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

/// A pure chrome metallic surface with ZERO direct sun reflects the procedural sky cubemap,
/// and updates live when `set_lighting` changes the sky colour.
#[test]
fn procedural_sky_ibl_reflects_sky_and_updates_on_set_lighting() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (qv, qi) = quad();
    let blue_sky = Env {
        sun: [0.0; 3],
        hemi_sky: [0.0; 3],
        hemi_ground: [0.02; 3],
        zenith: [0.05, 0.25, 1.2],
        horizon: [0.1, 0.35, 1.0],
        sun_disc: [0.0; 3],
        sun_visible: 0.0,
        shadow: false,
        ..Env::default()
    };
    let warm_sky = Env {
        zenith: [1.2, 0.25, 0.05],
        horizon: [1.0, 0.35, 0.05],
        ..blue_sky.clone()
    };
    let mut sc = Scene { env: Some(blue_sky), ..Default::default() };
    sc.parts.push(Part::new(
        "chrome", qv, qi,
        Material { base: [0.95, 0.95, 0.95, 1.0], metal: 1.0, roughness: 0.08, ..Default::default() },
        vec![Mat4::IDENTITY],
    ));

    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(&sc);
    let vw = view();
    let out_b = std::env::temp_dir().join("trilit_ibl_blue.png");
    for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out_b.as_path())).expect("frame"); }
    let pb = image::open(&out_b).expect("read").to_rgba8().get_pixel(W / 2, H / 2).0;

    // Live-update sky to warm sunset via set_lighting -> cubemap re-bakes automatically
    r.set_lighting(&warm_sky);
    let out_w = std::env::temp_dir().join("trilit_ibl_warm.png");
    for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out_w.as_path())).expect("frame"); }
    let pw = image::open(&out_w).expect("read").to_rgba8().get_pixel(W / 2, H / 2).0;

    eprintln!("IBL chrome: blue_sky={pb:?}, warm_sky={pw:?}");
    assert!(pb[2] > pb[0] + 80, "chrome should reflect blue sky via IBL ({pb:?})");
    assert!(pw[0] > pw[2] + 80, "chrome should reflect warm sunset after set_lighting ({pw:?})");
}
