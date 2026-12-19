//! GPU verification test for skeletal animation & linear-blend GPU skinning.
//!   cargo test --release --test skinning
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::skin::{pack_skin_ext, Channel, ChannelPath, Clip, Interp, JointNode, Skin};

const W: u32 = 160;
const H: u32 = 160;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn skinned_quad() -> (Vec<Vertex>, Vec<u32>, Skin, Clip) {
    // Vertical bar in XZ plane from z=0..2: bottom vertices bound to bone 0, top vertices bound to bone 1
    let b0 = pack_skin_ext([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    let b1 = pack_skin_ext([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    let verts = vec![
        Vertex { pos: [-0.35, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.0, 0.0], col: [1.0; 4], ext: b0 },
        Vertex { pos: [ 0.35, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [1.0, 0.0], col: [1.0; 4], ext: b0 },
        Vertex { pos: [ 0.35, 0.0, 2.0], nrm: [0.0, -1.0, 0.0], uv: [1.0, 1.0], col: [1.0; 4], ext: b1 },
        Vertex { pos: [-0.35, 0.0, 2.0], nrm: [0.0, -1.0, 0.0], uv: [0.0, 1.0], col: [1.0; 4], ext: b1 },
    ];
    let idx = vec![0, 1, 2, 0, 2, 3];
    let skin = Skin {
        joints: vec![0, 1],
        inverse_bind: vec![Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0))],
        nodes: vec![
            JointNode::default(),
            JointNode { parent: Some(0), translation: [0.0, 0.0, 1.0], ..Default::default() },
        ],
        mesh_node: None,
    };
    // Rotate bone 1 by +90 deg around Y (tilts +Z tip toward +X!)
    let q90 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let clip = Clip {
        name: "bend".into(),
        duration: 1.0,
        channels: vec![Channel {
            node: 1,
            path: ChannelPath::Rotation,
            interp: Interp::Linear,
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0, 0.0, 1.0, q90.x, q90.y, q90.z, q90.w],
        }],
    };
    (verts, idx, skin, clip)
}

fn view() -> View {
    let eye = Vec3::new(0.0, -6.0, 1.0);
    let at = Vec3::new(0.0, 0.0, 1.0);
    let fov_y = 45f32.to_radians();
    let proj = Mat4::perspective_infinite_reverse_rh(fov_y, W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y }
}

fn render_pose(name: &str, time: f32, skinning: bool) -> image::RgbaImage {
    let (v, i, skin, clip) = skinned_quad();
    let mut sc = Scene::default();
    sc.env = Some(Env { zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], shadow: false, ..Env::default() });
    sc.parts.push(Part::new("bar", v, i, Material { base: [1.0, 0.1, 0.1, 1.0], unlit: true, double: true, ..Default::default() }, vec![Mat4::IDENTITY]));
    sc.skins.push((0, skin.clone()));

    let mut opt = Options::default();
    opt.tune.skinning = skinning;
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene(&sc);
    let mut mats = Vec::new();
    skin.pose(Some(&clip), time, false, &mut mats);
    r.update_joints_at(0, &mats);

    let out = std::env::temp_dir().join(format!("trilit_skin_{name}.png"));
    let vw = view();
    for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out.as_path())).expect("frame"); }
    image::open(&out).expect("read shot").to_rgba8()
}

#[test]
fn gpu_skinning_deforms_mesh_and_respects_tune_switch() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bind = render_pose("bind", 0.0, true);
    let bent = render_pose("bent", 1.0, true);
    let disabled = render_pose("disabled", 1.0, false);

    // Upper-center pixel (z ≈ 1.62): red in bind pose, dark when bent 90 deg right
    let top_bind = bind.get_pixel(W / 2, H * 3 / 8)[0];
    let top_bent = bent.get_pixel(W / 2, H * 3 / 8)[0];
    // Right-middle pixel (x ≈ 0.62, z = 1.0): dark in bind pose, red when bent 90 deg right
    let right_bind = bind.get_pixel(W * 5 / 8, H / 2)[0];
    let right_bent = bent.get_pixel(W * 5 / 8, H / 2)[0];
    // With tune.skinning = false, stays in bind pose
    let top_dis = disabled.get_pixel(W / 2, H * 3 / 8)[0];
    let right_dis = disabled.get_pixel(W * 5 / 8, H / 2)[0];

    eprintln!("skinning: top(bind={top_bind}, bent={top_bent}, off={top_dis}) right(bind={right_bind}, bent={right_bent}, off={right_dis})");
    assert!(top_bind > 150 && top_bent < 20, "top should move away when bent");
    assert!(right_bind < 20 && right_bent > 150, "right side should fill when bent");
    assert!(top_dis > 150 && right_dis < 20, "tune.skinning=false should stay in bind pose");
}
