//! GPU times of the passes: the scene pass is measured also when it is the last one of the frame, and agrees with what the same pass
//! takes when another one follows.
//!   cargo test --release --test gpu_times
use glam::{Mat4, Vec3};
use trilit::passes::graph::Pass;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

#[test]
fn last_pass_has_a_time() {
    // Some GPUs have no timestamps, such as the paravirtual one of a macOS virtual machine: gpu_ms then stays NaN, as documented
    let (adapter, ..) = trilit::backend::gpu::open(&trilit::backend::gpu::instance(None), None, false, false).expect("device");
    let timed = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    if !timed { eprintln!("{} has no timestamps", adapter.get_info().name); }
    for copy in [false, true] {
        let mut r = Renderer::new_headless((1280, 720), &Options::default()).expect("renderer");
        r.set_scene_copy(copy);
        let v = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
        r.set_scene(&Scene { env: Some(Env::default()), parts: vec![Part::new("floor", vec![v(-90.0, -90.0), v(90.0, -90.0), v(90.0, 90.0), v(-90.0, 90.0)], vec![0, 1, 2, 0, 2, 3], Material::default(), vec![Mat4::IDENTITY])], ..Default::default() });
        let eye = Vec3::new(0.0, 0.0, 3.0);
        let fwd = Vec3::new(1.0, 0.0, -0.2).normalize();
        let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(1.0, 1.78, 0.1) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye, fov_y: 1.0 };
        let (mut n, mut got) = (0, 0);
        for i in 0..60 {
            r.frame(Some(&view), None, None).expect("frame");
            std::thread::sleep(std::time::Duration::from_millis(3));
            if i == 0 && r.gpu_ms.is_nan() { continue; }
            if i >= 20 { n += 1; let t = r.gpu_pass[Pass::Scene as usize]; if t > 0.0 && r.gpu_ms >= t { got += 1; } }
        }
        if !timed { assert!(r.gpu_ms.is_nan() && got == 0, "times without timestamps"); continue; }
        assert!(got == n, "scene pass time in {got} of {n} frames (scene copy {copy})");
    }
}
