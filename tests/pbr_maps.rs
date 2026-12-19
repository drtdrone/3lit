//! GPU verification tests for Mode 0 PBR maps (normal, metallic-roughness, AO, emissive) and GGX specular.
//!   cargo test --release --test pbr_maps
use glam::{Mat4, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Image, Material, Part, Scene, Vertex};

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

fn view(eye: Vec3, at: Vec3) -> View {
    let fov_y = 45f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

fn solid_img(rgba: [u8; 4]) -> Image {
    let mut buf = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 { buf.extend_from_slice(&rgba); }
    Image { w: 4, h: 4, rgba: buf }
}

fn center_rgb(name: &str, sc: &Scene, v: &View) -> [f32; 3] {
    let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
    r.set_scene(sc);
    let out = std::env::temp_dir().join(format!("trilit_pbr_{name}.png"));
    for k in 0..3 { r.frame(Some(v), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    let img = image::open(&out).expect("read shot").to_rgba8();
    let p = img.get_pixel(W / 2, H / 2);
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

#[test]
fn normal_map_tilts_lighting() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (qv, qi) = quad();
    // Low sun from +X: tilting the normal toward +X should brighten the surface significantly
    let env = Env { sun_dir: Vec3::new(0.95, 0.0, 0.31).normalize().into(), sun: [2.5, 2.5, 2.5], hemi_sky: [0.05; 3], hemi_ground: [0.05; 3], shadow: false, ..Env::default() };
    let v = view(Vec3::new(0.0, -0.01, 4.0), Vec3::ZERO);

    let mut sc_flat = Scene { env: Some(env.clone()), ..Default::default() };
    sc_flat.images.push(solid_img([128, 128, 255, 255]));
    sc_flat.parts.push(Part::new("q", qv.clone(), qi.clone(), Material { base: [0.7, 0.7, 0.7, 1.0], normal_map: Some(0), ..Default::default() }, vec![Mat4::IDENTITY]));

    let mut sc_tilt = Scene { env: Some(env), ..Default::default() };
    // Tangent-space normal pointing strongly toward +X (+U): (240, 128, 180)
    sc_tilt.images.push(solid_img([240, 128, 180, 255]));
    sc_tilt.parts.push(Part::new("q", qv, qi, Material { base: [0.7, 0.7, 0.7, 1.0], normal_map: Some(0), normal_scale: 1.0, ..Default::default() }, vec![Mat4::IDENTITY]));

    let flat = center_rgb("nrm_flat", &sc_flat, &v)[0];
    let tilt = center_rgb("nrm_tilt", &sc_tilt, &v)[0];
    eprintln!("normal map: flat={flat:.1}, tilted_to_sun={tilt:.1}");
    assert!(tilt > flat + 30.0, "tilted normal map should brighten surface toward sun (flat={flat}, tilt={tilt})");
}

#[test]
fn roughness_and_metallic_control_ggx_specular() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (qv, qi) = quad();
    // Place camera at (0, -3, 3) and sun at (0, +3, 3) so H = (0, 0, 1) aligns exactly with N!
    let env = Env { sun_dir: Vec3::new(0.0, 1.0, 1.0).normalize().into(), sun: [2.5, 2.5, 2.5], hemi_sky: [0.02; 3], hemi_ground: [0.02; 3], zenith: [0.02; 3], horizon: [0.02; 3], sun_disc: [0.0; 3], sun_visible: 0.0, shadow: false, ..Env::default() };
    let v = view(Vec3::new(0.0, -3.0, 3.0), Vec3::ZERO);

    // Smooth surface via mr_map (G = 38/255 ≈ 0.15 roughness, B = 230/255 ≈ 0.9 metal)
    let mut sc_smooth = Scene { env: Some(env.clone()), ..Default::default() };
    sc_smooth.images.push(solid_img([255, 38, 230, 255]));
    sc_smooth.parts.push(Part::new("q", qv.clone(), qi.clone(), Material { base: [0.9, 0.75, 0.4, 1.0], metal: 1.0, roughness: 1.0, mr_map: Some(0), ..Default::default() }, vec![Mat4::IDENTITY]));

    // Rough surface via mr_map (G = 242/255 ≈ 0.95 roughness, B = 230/255 ≈ 0.9 metal)
    let mut sc_rough = Scene { env: Some(env), ..Default::default() };
    sc_rough.images.push(solid_img([255, 242, 230, 255]));
    sc_rough.parts.push(Part::new("q", qv, qi, Material { base: [0.9, 0.75, 0.4, 1.0], metal: 1.0, roughness: 1.0, mr_map: Some(0), ..Default::default() }, vec![Mat4::IDENTITY]));

    let smooth = center_rgb("mr_smooth", &sc_smooth, &v)[0];
    let rough = center_rgb("mr_rough", &sc_rough, &v)[0];
    eprintln!("mr_map GGX: smooth={smooth:.1}, rough={rough:.1}");
    assert!(smooth > rough + 80.0, "smooth metallic surface should have much stronger specular peak (smooth={smooth}, rough={rough})");
}

#[test]
fn ao_and_emissive_maps_affect_shading() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (qv, qi) = quad();
    let v = view(Vec3::new(0.0, -0.01, 4.0), Vec3::ZERO);

    // AO test: ambient-only lighting
    let env_amb = Env { sun: [0.0; 3], hemi_sky: [1.5; 3], hemi_ground: [1.5; 3], shadow: false, ..Env::default() };
    let mut sc_ao1 = Scene { env: Some(env_amb.clone()), ..Default::default() };
    sc_ao1.images.push(solid_img([255, 255, 255, 255]));
    sc_ao1.parts.push(Part::new("q", qv.clone(), qi.clone(), Material { base: [0.8, 0.8, 0.8, 1.0], ao_map: Some(0), ao_strength: 1.0, ..Default::default() }, vec![Mat4::IDENTITY]));

    let mut sc_ao0 = Scene { env: Some(env_amb), ..Default::default() };
    sc_ao0.images.push(solid_img([26, 255, 255, 255])); // R ≈ 0.1
    sc_ao0.parts.push(Part::new("q", qv.clone(), qi.clone(), Material { base: [0.8, 0.8, 0.8, 1.0], ao_map: Some(0), ao_strength: 1.0, ..Default::default() }, vec![Mat4::IDENTITY]));

    let ao_bright = center_rgb("ao_1", &sc_ao1, &v)[0];
    let ao_dark = center_rgb("ao_01", &sc_ao0, &v)[0];
    eprintln!("AO map: ao=1.0 -> {ao_bright:.1}, ao=0.1 -> {ao_dark:.1}");
    assert!(ao_bright > ao_dark + 80.0, "AO map should darken ambient lighting (bright={ao_bright}, dark={ao_dark})");

    // Emissive map test: pitch dark scene
    let env_dark = Env { sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], shadow: false, ..Env::default() };
    let mut sc_emi = Scene { env: Some(env_dark), ..Default::default() };
    sc_emi.images.push(solid_img([255, 128, 0, 255]));
    sc_emi.parts.push(Part::new("q", qv, qi, Material { base: [0.0, 0.0, 0.0, 1.0], emissive: [1.0, 1.0, 1.0], emissive_map: Some(0), ..Default::default() }, vec![Mat4::IDENTITY]));

    let emi = center_rgb("emi", &sc_emi, &v);
    eprintln!("emissive map: rgb={emi:?}");
    assert!(emi[0] > 230.0 && emi[1] > 100.0 && emi[2] < 5.0, "emissive map should glow in dark scene (got {emi:?})");
}
