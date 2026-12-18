//! GPU verification tests for particle back-to-front bitonic sorting and scene depth-buffer collision.
//!   cargo test --release --test particles_advanced
use glam::{Mat4, Quat, Vec3};
use trilit::particles::{Forces, Look, Spawn};
use trilit::render::{Options, Renderer, View};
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

fn dark_scene() -> Scene {
    Scene {
        env: Some(Env { sun: [0.0; 3], hemi_sky: [0.0; 3], hemi_ground: [0.0; 3], zenith: [0.0; 3], horizon: [0.0; 3], sun_disc: [0.0; 3], shadow: false, ..Env::default() }),
        ..Default::default()
    }
}

/// Near red particle spawned BEFORE far blue particle:
/// unsorted draws blue on top (center is blue); bitonic sort draws far blue first then near red on top (center is red).
#[test]
fn bitonic_sort_orders_overlapping_particles_back_to_front() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let run = |sort: bool, tag: &str| -> [u8; 4] {
        let mut r = Renderer::new_headless((W, H), &Options::default()).expect("renderer");
        r.set_scene(&dark_scene());
        let look = Look {
            size: [3.0, 3.0],
            color: [[1.0, 0.0, 0.0, 0.9], [0.0, 0.0, 1.0, 0.9]], // birth = red, near death = blue
            lit: 0.0,
            ..Default::default()
        };
        let forces = Forces { accel: [0.0; 3], ..Default::default() };
        let pid = r.add_particles(16, look, forces);
        r.set_particle_sort(pid, sort);
        // Slot 0: NEAR particle (y = 3, long life -> stays red!)
        // Slot 1: FAR particle (y = 5, short life -> becomes blue after 0.09s!)
        r.emit_particles(pid, &[
            Spawn { pos: [0.0, 3.0, 0.0], vel: [0.0; 3], life: 10.0, size: 1.0 },
            Spawn { pos: [0.0, 5.0, 0.0], vel: [0.0; 3], life: 0.1, size: 1.0 },
        ]);
        r.advance_particles(0.09);
        let vw = view(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 5.0, 0.0));
        let out = std::env::temp_dir().join(format!("trilit_psort_{tag}.png"));
        for k in 0..3 { r.frame(Some(&vw), None, (k == 2).then_some(out.as_path())).expect("frame"); }
        image::open(&out).expect("read shot").to_rgba8().get_pixel(W / 2, H / 2).0
    };
    let unsorted = run(false, "unsorted");
    let sorted = run(true, "sorted");
    eprintln!("particle sort: unsorted={unsorted:?}, sorted={sorted:?}");
    assert!(unsorted[2] > unsorted[0], "unsorted should wrongly draw far blue over near red (got {unsorted:?})");
    assert!(sorted[0] > sorted[2] + 100, "sorted should draw near red over far blue (got {sorted:?})");
}

/// Particle flying into an opaque wall (no collision plane) is killed when `Forces::depth_collision < 0.0`.
#[test]
fn depth_buffer_collision_kills_particles_hitting_scene_wall() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let run = |dcol: f32, tag: &str| -> u8 {
        let mut sc = dark_scene();
        let (cv, ci) = cube();
        // Opaque dark wall at y = 4.0 (thin slab)
        sc.parts.push(Part::new(
            "wall", cv, ci,
            Material { base: [0.005, 0.005, 0.005, 1.0], unlit: true, ..Default::default() },
            vec![Mat4::from_scale_rotation_translation(Vec3::new(10.0, 0.2, 10.0), Quat::IDENTITY, Vec3::new(0.0, 4.0, 0.0))],
        ));
        let mut opt = Options::default();
        opt.tune.scene_copy = true;
        let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
        r.set_scene(&sc);
        let vw = view(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 6.0, 0.0));
        // Render 2 frames first so the wall depth is in depth_copy and prev_vp is populated
        for _ in 0..2 { r.frame(Some(&vw), None, None).expect("warmup"); }

        let look = Look { size: [1.2, 1.2], color: [[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]], lit: 0.0, ..Default::default() };
        let forces = Forces { accel: [0.0; 3], ..Default::default() };
        let pid = r.add_particles(16, look, forces);
        r.set_particle_depth_collision(pid, dcol);
        // Spawn in front of wall at y = 3.5 flying toward wall (vy = +10) -> crosses wall at y=4.0, then bounces/dies or passes through!
        // With bounce = 0.8 it bounces back in front of the wall (visible green); with kill = -1.0 it dies (dark)!
        r.emit_particles(pid, &[Spawn { pos: [0.0, 3.5, 0.0], vel: [0.0, 10.0, 0.0], life: 5.0, size: 1.0 }]);
        r.frame(Some(&vw), None, None).expect("inject");
        r.advance_particles(0.08); // moves from 3.5 -> 4.3 (crosses wall at 4.0!)
        let out = std::env::temp_dir().join(format!("trilit_pdcol_{tag}.png"));
        r.frame(Some(&vw), None, Some(out.as_path())).expect("step");
        image::open(&out).expect("read shot").to_rgba8().get_pixel(W / 2, H / 2)[1]
    };
    let bounced = run(0.8, "bounce");
    let killed = run(-1.0, "kill");
    eprintln!("particle depth collision: bounce_green={bounced}, kill_green={killed}");
    assert!(bounced > 180 && killed < 40, "depth collision should bounce (>0) and kill (<0) particles at wall (bounced={bounced}, killed={killed})");
}
