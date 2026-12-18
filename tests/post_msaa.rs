//! GPU verification tests for MSAA + scene_copy compatibility and HDR post-processing (Bloom, ToneMap, FXAA).
//!   cargo test --release --test post_msaa
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, Spawn};
use trilit::render::{Options, Post, Renderer, ToneMap, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 160;
const H: u32 = 160;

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

fn view(eye: Vec3, at: Vec3) -> View {
    let fov_y = 45f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

fn dark_env() -> Env {
    Env { sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], shadow: false, ..Env::default() }
}

/// MSAA 4x + set_scene_copy(true) must work together (MSAA depth resolve + color copy).
#[test]
fn msaa_and_scene_copy_work_together() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut opt = Options::default();
    opt.tune.msaa = Some(true);
    opt.tune.scene_copy = true;
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    assert!(r.scene_copy(), "scene_copy must be active even with MSAA 4x enabled");

    let (cv, ci) = cube();
    let mut sc = Scene::default();
    sc.parts.push(Part::new("box", cv, ci, Material { base: [0.8, 0.3, 0.2, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
    r.set_scene(&sc);

    // Add a refracting water drop that reads both color_copy and depth_copy!
    let pid = r.add_particles(16, Look { size: [1.0, 1.0], color: [[1.0; 4], [1.0; 4]], soft: 0.5, refract: 1.0, ..Default::default() }, Forces { accel: [0.0; 3], ..Default::default() });
    r.emit_particles(pid, &[Spawn { pos: [0.0, -2.0, 0.0], vel: [0.0; 3], life: 5.0, size: 1.0 }]);

    let vw = view(Vec3::new(0.0, -5.0, 1.5), Vec3::ZERO);
    let out = std::env::temp_dir().join("trilit_msaa_grab.png");
    for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    let img = image::open(&out).expect("read shot").to_rgba8();
    let mean: f32 = img.pixels().map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0).sum::<f32>() / (W * H) as f32;
    eprintln!("MSAA + scene_copy mean luma: {mean:.1}");
    assert!(mean > 10.0, "expected rendered scene with MSAA + scene_copy (mean {mean:.1})");
}

/// HDR bloom creates a visible halo around a bright emissive cube; tone mapping compresses HDR values.
#[test]
fn hdr_bloom_tonemap_and_fxaa() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (cv, ci) = cube();
    let mut sc = Scene { env: Some(dark_env()), ..Default::default() };
    // Small bright HDR cube in the center (emissive = 12, 4, 1)
    sc.parts.push(Part::new(
        "glow", cv, ci,
        Material { base: [0.0, 0.0, 0.0, 1.0], emissive: [12.0, 4.0, 1.0], ..Default::default() },
        vec![Mat4::from_scale_rotation_translation(Vec3::splat(0.7), Quat::from_rotation_z(0.5), Vec3::ZERO)],
    ));
    let vw = view(Vec3::new(0.0, -5.0, 0.0), Vec3::ZERO);

    let render = |post: Post, tag: &str| -> image::RgbaImage {
        let mut opt = Options::default();
        opt.tune.post = post;
        let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
        r.set_scene(&sc);
        let out = std::env::temp_dir().join(format!("trilit_post_{tag}.png"));
        for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out.as_path())).expect("frame"); }
        image::open(&out).expect("read shot").to_rgba8()
    };

    let no_bloom = render(Post { tone_map: ToneMap::Aces, exposure: 1.0, bloom: 0.0, bloom_threshold: 1.0, fxaa: false }, "aces_nobloom");
    let with_bloom = render(Post { tone_map: ToneMap::Aces, exposure: 1.0, bloom: 0.5, bloom_threshold: 1.0, fxaa: true }, "aces_bloom_fxaa");
    let reinhard = render(Post { tone_map: ToneMap::Reinhard, exposure: 1.0, bloom: 0.0, bloom_threshold: 1.0, fxaa: false }, "reinhard");
    let agx = render(Post { tone_map: ToneMap::Agx, exposure: 1.0, bloom: 0.0, bloom_threshold: 1.0, fxaa: false }, "agx");

    // Check halo pixel just outside the cube (offset 20 px from center): dark without bloom, glowing with bloom!
    let halo_off = no_bloom.get_pixel(W / 2 + 22, H / 2)[0];
    let halo_on = with_bloom.get_pixel(W / 2 + 22, H / 2)[0];
    let ctr_r = reinhard.get_pixel(W / 2, H / 2);
    let ctr_a = agx.get_pixel(W / 2, H / 2);
    eprintln!("bloom halo: off={halo_off}, on={halo_on}; reinhard={:?}, agx={:?}", ctr_r.0, ctr_a.0);
    assert!(halo_off < 5 && halo_on > 30, "HDR bloom should create a visible glow halo outside bright object (off={halo_off}, on={halo_on})");
    assert!(ctr_r[0] > 200 && ctr_r[2] < ctr_r[0], "Reinhard should preserve warm HDR hue ({:?})", ctr_r.0);
    assert!(ctr_a[0] > 200, "AgX should render bright emissive ({:?})", ctr_a.0);
}
