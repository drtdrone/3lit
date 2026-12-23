//! Planar water reflections (`set_water_reflection`, `set_water_reflection_auto`): the mirror image of a red wall lies where a real wall
//! turned upside down under the water would be seen, for a rolled camera, tilted water and water at several heights; what is under water
//! does not show in it, and things that moved are mirrored where they are now.
//!   cargo test --release --test water_planar
use glam::{Mat4, Quat, Vec3};
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};

const W: u32 = 320;
const H: u32 = 240;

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
/// Box between two corners
fn block(name: &str, c: [f32; 3], lo: Vec3, hi: Vec3) -> Part {
    let (v, i) = cube();
    Part::new(name, v, i, Material { base: [c[0], c[1], c[2], 1.0], unlit: true, ..Default::default() }, vec![Mat4::from_translation((lo + hi) * 0.5) * Mat4::from_scale(hi - lo)])
}
const RED: [f32; 3] = [0.9, 0.02, 0.02];
fn water(m: Mat4, y: [f32; 2]) -> Part {
    let q = |x: f32, y: f32| Vertex { pos: [x, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [8.0, 0.0, 0.0, 0.0], ext: [0.0; 4] };
    let mat = Material { base: [0.01, 0.02, 0.03, 1.0], blend: true, double: true, mode: 5, swap: [1.0, 0.0], imp: [0.01, 0.02, 0.03, 0.7], layer: 1, ..Default::default() };
    Part::new("water", vec![q(-60.0, y[0]), q(60.0, y[0]), q(60.0, y[1]), q(-60.0, y[1])], vec![0, 1, 2, 0, 2, 3], mat, vec![m])
}
/// Wall 8 m wide, 4 m high, 20 m ahead of the camera, standing on the water plane `m` (`-1` = turned upside down below it)
fn wall(m: Mat4, side: f32) -> Part {
    let mut p = block("wall", RED, Vec3::new(-4.0, 19.75, 0.0), Vec3::new(4.0, 20.25, 4.0));
    p.instances[0] = m * Mat4::from_scale(Vec3::new(1.0, 1.0, side)) * p.instances[0];
    if side < 0.0 { p.prims[0].mat.double = true; }
    p
}
/// Camera 1.5 m over the origin of plane `m`, looking level along it, rolled
fn view(m: Mat4, roll: f32) -> View {
    let eye = m.transform_point3(Vec3::new(0.0, 0.0, 1.5));
    let fwd = m.transform_vector3(Vec3::new(0.0, 1.0, -0.05)).normalize();
    let up = Quat::from_axis_angle(fwd, roll) * m.transform_vector3(Vec3::Z);
    let proj = Mat4::perspective_infinite_reverse_rh(50f32.to_radians(), W as f32 / H as f32, 0.05);
    View { view_proj: proj * Mat4::look_to_rh(eye, fwd, up), eye, fwd, focus: eye, fov_y: 50f32.to_radians() }
}
#[derive(Clone, Copy, PartialEq)]
enum How { Off, At(f32), Auto }
fn renderer(how: How, parts: Vec<Part>) -> Renderer {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, H), &opt).expect("renderer");
    r.set_scene_copy(true);
    match how { How::Off => {} How::At(z) => r.set_water_reflection(Some(z)), How::Auto => r.set_water_reflection_auto(true) }
    r.set_scene(&Scene { env: Some(Env::default()), parts, ..Default::default() });
    r
}
fn shoot(r: &mut Renderer, v: &View, tag: &str) -> image::RgbaImage {
    let out = std::env::temp_dir().join(format!("trilit_water_planar_{tag}.png"));
    for _ in 0..10 { r.frame(Some(v), None, None).expect("frame"); }
    r.frame(Some(v), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgba8()
}
fn red(p: &image::Rgba<u8>) -> bool { p[0] as i32 > p[1] as i32 + 30 && p[0] as i32 > p[2] as i32 + 30 }
/// Red pixels of the picture, without those of the picture of the wall alone
fn image_of(img: &image::RgbaImage, alone: &image::RgbaImage) -> Vec<bool> { img.pixels().zip(alone.pixels()).map(|(a, b)| red(a) && !red(b)).collect() }
/// Shared part of two masks: intersection over union
fn overlap(a: &[bool], b: &[bool]) -> f32 {
    let (i, u) = a.iter().zip(b).fold((0, 0), |(i, u), (x, y)| (i + (*x && *y) as u32, u + (*x || *y) as u32));
    i as f32 / u.max(1) as f32
}
/// Overlap of the mirror image in water on plane `m` with the real upside-down wall
fn fit(m: Mat4, roll: f32, how: How, tag: &str) -> f32 {
    let v = view(m, roll);
    let alone = shoot(&mut renderer(How::Off, vec![wall(m, 1.0)]), &v, &format!("{tag}_alone"));
    let truth = shoot(&mut renderer(How::Off, vec![wall(m, 1.0), wall(m, -1.0)]), &v, &format!("{tag}_truth"));
    let img = shoot(&mut renderer(how, vec![wall(m, 1.0), water(m, [-5.0, 60.0])]), &v, tag);
    let (a, b) = (image_of(&img, &alone), image_of(&truth, &alone));
    assert!(b.iter().filter(|x| **x).count() > 300, "the test needs a visible mirror image");
    overlap(&a, &b)
}

#[test]
fn the_image_follows_the_roll_of_the_camera() {
    let (level, rolled, over) = (fit(Mat4::IDENTITY, 0.0, How::At(0.0), "level"), fit(Mat4::IDENTITY, 0.7, How::At(0.0), "rolled"), fit(Mat4::IDENTITY, 3.0, How::At(0.0), "over"));
    eprintln!("overlap with the real upside-down wall: level {level:.2}, rolled 40° {rolled:.2}, 172° {over:.2}");
    assert!(level > 0.75 && rolled > 0.75 && over > 0.75);
}

#[test]
fn the_plane_is_found_at_any_height_and_tilt() {
    let high = Mat4::from_translation(Vec3::new(0.0, 0.0, 37.0));
    let tilted = Mat4::from_translation(Vec3::new(300.0, 0.0, 12.0)) * Mat4::from_rotation_y(0.05) * Mat4::from_rotation_x(0.03);
    let (a, b) = (fit(high, 0.3, How::Auto, "auto_high"), fit(tilted, 0.3, How::Auto, "auto_tilted"));
    eprintln!("overlap: 37 m up {a:.2}, tilted 3° {b:.2}");
    assert!(a > 0.75 && b > 0.75);
}

/// Two waters, the far one 25 m higher: each camera gets the mirror of the water in front of it, and the other water never shows that picture
#[test]
fn the_water_in_view_is_the_one_mirrored() {
    let far = Mat4::from_translation(Vec3::new(0.0, 200.0, 25.0));
    let parts = || vec![wall(Mat4::IDENTITY, 1.0), water(Mat4::IDENTITY, [-5.0, 60.0]), wall(far, 1.0), water(far, [-5.0, 60.0])];
    let mut r = renderer(How::Auto, parts());
    for (m, tag) in [(Mat4::IDENTITY, "near"), (far, "far"), (Mat4::IDENTITY, "back")] {
        let v = view(m, 0.0);
        let img = shoot(&mut r, &v, &format!("two_{tag}"));
        let alone = shoot(&mut renderer(How::Off, vec![wall(m, 1.0)]), &v, "two_alone");
        let truth = shoot(&mut renderer(How::Off, vec![wall(m, 1.0), wall(m, -1.0)]), &v, "two_truth");
        let o = overlap(&image_of(&img, &alone), &image_of(&truth, &alone));
        eprintln!("{tag}: overlap {o:.2}");
        assert!(o > 0.75, "{tag}");
    }
    // the picture of one level is not used on water at another
    let v = view(far, 0.0);
    let (img, off) = (shoot(&mut renderer(How::At(0.0), parts()), &v, "two_wrong"), shoot(&mut renderer(How::Off, parts()), &v, "two_off"));
    let worst = img.pixels().zip(off.pixels()).map(|(a, b)| (0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap()).max().unwrap();
    assert!(worst <= 2, "water 25 m above the mirrored level changes by {worst}");
}

/// The part of a post under water is not in the mirrored picture, where it would hide the image of the post and the sky behind it
#[test]
fn what_is_under_water_is_not_mirrored() {
    let post = |bottom: f32| block("post", [0.02, 0.9, 0.02], Vec3::new(-0.3, 8.0, bottom), Vec3::new(0.3, 8.6, 1.0));
    let shot = |bottom: f32, tag: &str| {
        let mut r = renderer(How::At(0.0), vec![post(bottom), water(Mat4::IDENTITY, [-5.0, 60.0])]);
        r.set_scene_copy(false); // no foam or refraction around the post, only its reflection
        shoot(&mut r, &view(Mat4::IDENTITY, 0.0), tag)
    };
    let (dry, deep) = (shot(-0.05, "post_dry"), shot(-6.0, "post_deep"));
    let n = dry.pixels().zip(deep.pixels()).filter(|(a, b)| (0..3).any(|c| (a[c] as i32 - b[c] as i32).abs() > 12)).count();
    eprintln!("pixels changed by the part under water: {n}");
    assert!(n < 20, "the part under water shows in the reflection: {n} pixels");
}

#[test]
fn a_moved_object_is_mirrored_where_it_is() {
    let v = view(Mat4::IDENTITY, 0.0);
    let to = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0));
    let mut r = renderer(How::At(0.0), vec![wall(Mat4::IDENTITY, 1.0), water(Mat4::IDENTITY, [-5.0, 60.0])]);
    shoot(&mut r, &v, "moved_before");
    let id = r.part("wall").expect("wall");
    r.update_instances(id, 0, &[to * wall(Mat4::IDENTITY, 1.0).instances[0]]);
    let img = shoot(&mut r, &v, "moved");
    let alone = shoot(&mut renderer(How::Off, vec![wall(to, 1.0)]), &v, "moved_alone");
    let truth = shoot(&mut renderer(How::Off, vec![wall(to, 1.0), wall(to, -1.0)]), &v, "moved_truth");
    let o = overlap(&image_of(&img, &alone), &image_of(&truth, &alone));
    eprintln!("overlap after moving 5 m: {o:.2}");
    assert!(o > 0.75);
}

/// Only the part of the picture that water reads is drawn: a small pond shows the same as with more water beside it, which widens that part
#[test]
fn a_small_pond_reflects_like_part_of_a_large_water() {
    let sheet = |x: [f32; 2], y: [f32; 2]| {
        let mut p = water(Mat4::IDENTITY, y);
        let v = &mut p.prims[0].verts;
        for (k, x) in [(0, x[0]), (1, x[1]), (2, x[1]), (3, x[0])] { v[k].pos[0] = x; }
        p
    };
    let v = view(Mat4::IDENTITY, 0.4);
    let pond = || vec![wall(Mat4::IDENTITY, 1.0), sheet([-1.0, 2.5], [5.0, 12.0])];
    let mut more = pond();
    more.push(sheet([-60.0, -6.0], [-5.0, 60.0]));
    more.push(sheet([6.0, 60.0], [-5.0, 60.0]));
    let (small, large) = (shoot(&mut renderer(How::Auto, pond()), &v, "pond"), shoot(&mut renderer(How::Auto, more), &v, "pond_more"));
    let dry = shoot(&mut renderer(How::Off, vec![wall(Mat4::IDENTITY, 1.0)]), &v, "pond_dry");
    let (mut n, mut mirrored, mut worst) = (0, 0, 0);
    for ((a, b), d) in small.pixels().zip(large.pixels()).zip(dry.pixels()) {
        if a == d { continue; } // not the pond
        n += 1;
        mirrored += (red(a) && !red(d)) as u32;
        worst = worst.max((0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).max().unwrap());
    }
    eprintln!("pond pixels {n}, of the wall's image {mirrored}, largest difference {worst}");
    assert!(n > 1000 && mirrored > 300);
    assert!(worst <= 2, "the pond changes by {worst} when more of the picture is drawn");
}

/// A river whose far part lies 0.3 m lower than the mirrored near part keeps the image of a wall behind it whole
#[test]
fn a_small_step_far_off_does_not_cut_the_image() {
    // Wall 3 m high, 100 m off: seen from 1.5 m up its image begins 33 m off. The water from 32 m on lies `step` lower
    let shot = |step: f32, how: How, tag: &str| {
        let mut w = block("wall", RED, Vec3::new(-12.0, 99.0, -1.0), Vec3::new(12.0, 100.0, 3.0));
        w.prims[0].mat.double = true;
        let mut r = renderer(how, vec![water(Mat4::IDENTITY, [-5.0, 32.0]), water(Mat4::from_translation(Vec3::new(0.0, 0.0, -step)), [32.0, 99.0]), w]);
        shoot(&mut r, &view(Mat4::IDENTITY, 0.0), tag)
    };
    let red_px = |img: &image::RgbaImage| img.pixels().filter(|p| red(p)).count();
    let (none, flat, stepped) = (red_px(&shot(0.0, How::Off, "step_off")), red_px(&shot(0.0, How::At(0.0), "step_flat")), red_px(&shot(0.3, How::At(0.0), "step")));
    assert!(flat > none + 200, "no image to look at: {flat} {none}");
    let (whole, left) = ((flat - none) as f32, stepped as f32 - none as f32);
    assert!(left > 0.8 * whole, "the image shrank from {whole} to {left} pixels");
}
