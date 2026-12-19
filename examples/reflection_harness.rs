//! Reflection acceptance harness: a mirror tower on flat ground with coloured ground markings, filmed by a moving camera.
//! For every frame it finds each marking's reflection in each tower face and compares its screen position with the exact
//! planar-mirror answer (mirror the marking in the face plane, project it, clip it to the face). It also reports shimmer
//! (frame-to-frame change on the faces) with the camera still and moving. Runs headless on any GPU.
//!   cargo run --release --example reflection_harness -- --out <dir> [--clips climb,strafe,orbit] [--modes sky,single,ground,probe,panes]
//!       [--frames 600] [--size 1600x900] [--mp4]
//! Two buildings stand across the street from the tower with coloured fronts facing it; their fronts are scored like the markings.
//! Clips (10 s at 60 fps by default): climb = vertical 2 → 80 m, 30 m in front of a face; strafe = 40 m along a face at 10 m;
//! orbit = around a corner of the tower. Modes: sky = sky only (no `Reflections`), single = one infinite-distance probe at the
//! tower centre (as a single cubemap would show it), ground = `Reflections::ground` (ground plane from the surface point),
//! probe = ground plane plus one box-projected probe (`Renderer::set_probes`) whose box is the street between tower and buildings,
//! panes = probe with the glass split into 1.5 × 3 m panes that each tilt and bow a little (`Material::panes`): the error against
//! the flat mirror is then the intended pane-to-pane break-up; shimmer shows whether it stays stable.
//! --mp4 encodes each frame folder with ffmpeg (if found) and puts the modes of one clip side by side
//! (`<clip>_<modes>.mp4`, left to right in the order given). Results: `<dir>/results.csv` and a table on stdout.
//! Reflections seen almost edge-on (expected strip under `SLIVER_PX` wide) are listed as `sliver` and not scored; strips under
//! `NARROW_PX` wide are scored across their long axis only, and the largest error along them is reported apart (`along max`).
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::path::{Path, PathBuf};
use trilit::ext::ShaderExt;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Material, Panes, Part, Probe, ReflGround, Reflections, Scene, Vertex};

/// Ground markings: centre (x, y), linear colour. Squares MARK m wide
const MARKS: [(f32, f32, [f32; 3], &str); 4] = [
    (-12.0, 0.0, [0.8, 0.02, 0.02], "red"), (-20.0, -16.0, [0.02, 0.7, 0.02], "green"),
    (-6.0, 7.0, [0.7, 0.02, 0.7], "magenta"), (6.0, -24.0, [0.75, 0.7, 0.02], "yellow")];
const MARK: f32 = 3.0;
/// Tower: x 0..20, y -10..10, z 0..100; faces as (point, outward normal, edge u, edge v)
const TOWER: ([f32; 3], [f32; 3]) = ([0.0, -10.0, 0.0], [20.0, 10.0, 100.0]);
const GROUND_ALBEDO: [f32; 3] = [0.3, 0.3, 0.3];
/// Buildings across the street (min, max, colour of the front facing the tower, name); their fronts lie in the plane x = -45
const BLOCKS: [([f32; 3], [f32; 3], [f32; 3], &str); 2] = [
    ([-55.0, -8.0, 0.0], [-45.0, 2.0, 30.0], [0.02, 0.02, 0.8], "blue"),
    ([-58.0, 10.0, 0.0], [-45.0, 24.0, 45.0], [0.02, 0.6, 0.6], "cyan")];
/// The probe of mode `probe`: capture point and box (the street between the tower's -X face and the building fronts)
const PROBE: Probe = Probe { pos: [-22.0, 4.0, 8.0], min: [-45.0, -40.0, 0.0], max: [0.0, 40.0, 100.0], margin: 2.0 };
const FOV_Y: f32 = 1.0;

const WGSL: &str = r#"
fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool { return false; }
// Ground: light 5 m grid (parallax cue) and the four coloured markings (same table as MARKS in the harness)
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> {
  let g = abs(fract(p / 5.0 + 0.5) - 0.5) * 5.0;
  var c = mix(d, d * 1.6, f32(min(g.x, g.y) < 0.08));
  let m = array<vec4<f32>, 4>(vec4<f32>(-12.0, 0.0, 0.0, 0.0), vec4<f32>(-20.0, -16.0, 1.0, 0.0), vec4<f32>(-6.0, 7.0, 2.0, 0.0), vec4<f32>(6.0, -24.0, 3.0, 0.0));
  let col = array<vec3<f32>, 4>(vec3<f32>(0.8, 0.02, 0.02), vec3<f32>(0.02, 0.7, 0.02), vec3<f32>(0.7, 0.02, 0.7), vec3<f32>(0.75, 0.7, 0.02));
  for (var k = 0; k < 4; k++) { if (all(abs(p - m[k].xy) < vec2<f32>(1.5))) { c = col[k]; } }
  return c;
}
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool { return true; }
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
// The test ground is cheap, so reflections show the same paint
fn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return ext_ground(p, d); }
"#;

fn quad(a: Vec3, u: Vec3, v: Vec3, n: Vec3) -> (Vec<Vertex>, Vec<u32>) {
    let vs = [a, a + u, a + u + v, a + v].iter().zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).map(|(p, uv)| Vertex { pos: (*p).into(), nrm: n.into(), uv, col: [1.0; 4], ext: [0.0; 4] }).collect();
    (vs, vec![0, 1, 2, 0, 2, 3])
}

/// Tower faces: (corner, edge u, edge v, outward normal)
fn faces() -> Vec<(Vec3, Vec3, Vec3, Vec3)> { sides(Vec3::from(TOWER.0), Vec3::from(TOWER.1)) }
/// Four sides of a box standing on the ground, as (corner, edge u, edge v, outward normal = u × v): -X, -Y, +X, +Y
fn sides(lo: Vec3, hi: Vec3) -> Vec<(Vec3, Vec3, Vec3, Vec3)> {
    let h = Vec3::Z * (hi.z - lo.z);
    vec![
        (Vec3::new(lo.x, hi.y, 0.0), Vec3::new(0.0, lo.y - hi.y, 0.0), h, -Vec3::X),
        (Vec3::new(lo.x, lo.y, 0.0), Vec3::new(hi.x - lo.x, 0.0, 0.0), h, -Vec3::Y),
        (Vec3::new(hi.x, lo.y, 0.0), Vec3::new(0.0, hi.y - lo.y, 0.0), h, Vec3::X),
        (Vec3::new(hi.x, hi.y, 0.0), Vec3::new(lo.x - hi.x, 0.0, 0.0), h, Vec3::Y),
    ]
}

/// Panes of mode `panes`
const PANES: Panes = Panes { size: [1.5, 3.0], tilt: 0.006, bow: 0.004 };

fn scene(panes: bool) -> Scene {
    let mut sc = Scene::default();
    let (gv, gi) = quad(Vec3::new(-400.0, -400.0, 0.0), Vec3::X * 800.0, Vec3::Y * 800.0, Vec3::Z);
    sc.parts.push(Part::new("ground", gv, gi, Material { base: [GROUND_ALBEDO[0], GROUND_ALBEDO[1], GROUND_ALBEDO[2], 1.0], ground: true, ..Default::default() }, vec![Mat4::IDENTITY]));
    let glass = Material { base: [0.92, 0.92, 0.92, 1.0], metal: 1.0, roughness: 0.04, panes: if panes { PANES } else { Panes::default() }, ..Default::default() };
    for (k, (a, u, v, n)) in faces().into_iter().enumerate() {
        let (fv, fi) = quad(a, u, v, n);
        sc.parts.push(Part::new(&format!("face{k}"), fv, fi, glass.clone(), vec![Mat4::IDENTITY]));
    }
    let (lo, hi) = (Vec3::from(TOWER.0), Vec3::from(TOWER.1));
    let (rv, ri) = quad(Vec3::new(lo.x, lo.y, hi.z), Vec3::X * (hi.x - lo.x), Vec3::Y * (hi.y - lo.y), Vec3::Z);
    sc.parts.push(Part::new("roof", rv, ri, Material { base: [0.25, 0.25, 0.27, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
    for (lo, hi, col, name) in BLOCKS {
        let (lo, hi) = (Vec3::from(lo), Vec3::from(hi));
        for (k, (a, u, v, n)) in sides(lo, hi).into_iter().enumerate() {
            let c = if k == 2 { col } else { [0.45, 0.45, 0.45] };
            let (fv, fi) = quad(a, u, v, n);
            sc.parts.push(Part::new(&format!("{name}{k}"), fv, fi, Material { base: [c[0], c[1], c[2], 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
        }
        let (rv, ri) = quad(Vec3::new(lo.x, lo.y, hi.z), Vec3::X * (hi.x - lo.x), Vec3::Y * (hi.y - lo.y), Vec3::Z);
        sc.parts.push(Part::new(&format!("{name}-roof"), rv, ri, Material { base: [0.45, 0.45, 0.45, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]));
    }
    sc
}

/// Scored targets: (name, colour class for `is_mark`, world quad): the ground markings, then the building fronts
fn targets() -> Vec<(&'static str, usize, [Vec3; 4])> {
    let mut t: Vec<_> = MARKS.iter().enumerate().map(|(k, (mx, my, _, name))| {
        let c = |sx: f32, sy: f32| Vec3::new(mx + sx * MARK * 0.5, my + sy * MARK * 0.5, 0.0);
        (*name, k, [c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)])
    }).collect();
    for (k, (lo, hi, _, name)) in BLOCKS.iter().enumerate() {
        let (a, u, v, _) = sides(Vec3::from(*lo), Vec3::from(*hi))[2];
        t.push((*name, 4 + k, [a, a + u, a + u + v, a + v]));
    }
    t
}

/// Camera of a clip at t in 0..1: (eye, look-at)
fn camera(clip: &str, t: f32) -> (Vec3, Vec3) {
    match clip {
        "climb" => { let z = 2.0 + 78.0 * t; (Vec3::new(-30.0, 0.0, z), Vec3::new(0.0, 0.0, (z * 0.4).max(1.0))) }
        "strafe" => { let y = -20.0 + 40.0 * t; (Vec3::new(-30.0, y, 10.0), Vec3::new(0.0, y, 5.0)) }
        "still" => (Vec3::new(-30.0, 0.0, 20.0), Vec3::new(0.0, 0.0, 8.0)),
        _ => { let a = (165.0 + 120.0 * t).to_radians(); let c = Vec3::new(0.0, -10.0, 0.0); (c + Vec3::new(a.cos() * 40.0, a.sin() * 40.0, 12.0), c + Vec3::Z * 12.0) }
    }
}

fn view(eye: Vec3, at: Vec3, w: u32, h: u32) -> View {
    let proj = Mat4::perspective_infinite_reverse_rh(FOV_Y, w as f32 / h as f32, 0.1);
    View { view_proj: proj * Mat4::look_at_rh(eye, at, Vec3::Z), eye, fwd: (at - eye).normalize(), focus: at, fov_y: FOV_Y }
}

/// Projects a world polygon, clipped first to the part in front of the camera (clip-space w > 0.1)
fn project_poly(vp: &Mat4, pts: &[Vec3], w: u32, h: u32) -> Vec<Vec2> {
    let q: Vec<Vec4> = pts.iter().map(|p| *vp * p.extend(1.0)).collect();
    let mut c = vec![];
    for i in 0..q.len() {
        let (a, b) = (q[i], q[(i + 1) % q.len()]);
        let (ia, ib) = (a.w > 0.1, b.w > 0.1);
        if ia { c.push(a); }
        if ia != ib { let t = (0.1 - a.w) / (b.w - a.w); c.push(a + (b - a) * t); }
    }
    c.iter().map(|q| Vec2::new((q.x / q.w * 0.5 + 0.5) * w as f32, (0.5 - q.y / q.w * 0.5) * h as f32)).collect()
}

/// Mean width of a polygon (area over half the perimeter): about w for a long w-wide strip
fn width(p: &[Vec2]) -> f32 { area(p).abs() / ((0..p.len()).map(|i| p[i].distance(p[(i + 1) % p.len()])).sum::<f32>() * 0.5).max(1e-3) }
/// Expected reflections narrower than this are not scored: a target seen almost edge-on in the mirror is a 1–2 px strip
/// whose found pixels cover only part of its length, so the centroid error measures the strip, not the reflection
const SLIVER_PX: f32 = 3.0;
/// Expected reflections narrower than this (but at least SLIVER_PX) are scored across their long axis only. Along a narrow
/// strip the found centroid follows how much of the strip keeps the target's colour (probe texels at a building's edge
/// blend into its side wall), not where the reflection is
const NARROW_PX: f32 = 8.0;
/// Direction of a polygon's longest edge
fn long_axis(p: &[Vec2]) -> Vec2 { (0..p.len()).map(|i| p[(i + 1) % p.len()] - p[i]).max_by(|a, b| a.length().total_cmp(&b.length())).unwrap_or(Vec2::X).normalize_or(Vec2::X) }
fn area(p: &[Vec2]) -> f32 { (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f32>() * 0.5 }
fn centroid(p: &[Vec2]) -> Vec2 {
    let a = area(p);
    let mut c = Vec2::ZERO;
    for i in 0..p.len() { let (u, v) = (p[i], p[(i + 1) % p.len()]); c += (u + v) * u.perp_dot(v); }
    c / (6.0 * a)
}
/// Sutherland–Hodgman: subject clipped by a convex polygon
fn clip_poly(subject: &[Vec2], by: &[Vec2]) -> Vec<Vec2> {
    let s = area(by).signum();
    let mut out = subject.to_vec();
    for i in 0..by.len() {
        let (a, b) = (by[i], by[(i + 1) % by.len()]);
        let inside = |p: Vec2| (b - a).perp_dot(p - a) * s >= 0.0;
        let inp = std::mem::take(&mut out);
        for j in 0..inp.len() {
            let (p, q) = (inp[j], inp[(j + 1) % inp.len()]);
            let (ip, iq) = (inside(p), inside(q));
            if ip { out.push(p); }
            if ip != iq { let d = (b - a).perp_dot(q - p); if d.abs() > 1e-9 { let t = (b - a).perp_dot(a - p) / d; out.push(p + (q - p) * t); } }
        }
        if out.is_empty() { break; }
    }
    out
}
fn inside_convex(p: Vec2, poly: &[Vec2]) -> bool {
    let s = area(poly).signum();
    (0..poly.len()).all(|i| (poly[(i + 1) % poly.len()] - poly[i]).perp_dot(p - poly[i]) * s >= 0.0)
}

fn is_mark(k: usize, px: &image::Rgba<u8>) -> bool {
    let (r, g, b) = (px[0] as f32, px[1] as f32, px[2] as f32);
    match k {
        0 => r > 20.0 && r > 2.2 * g && r > 2.2 * b,
        1 => g > 20.0 && g > 1.8 * r && g > 1.8 * b,
        2 => r > 20.0 && b > 20.0 && r > 1.8 * g && b > 1.8 * g,
        3 => r > 20.0 && g > 20.0 && r > 1.8 * b && g > 1.8 * b && (r - g).abs() < 0.35 * r,
        4 => b > 20.0 && b > 3.0 * r && b > 3.0 * g,
        _ => g > 20.0 && b > 20.0 && g > 3.0 * r && b > 3.0 * r && (g - b).abs() < 0.3 * g,
    }
}

#[derive(Default)]
struct Stats { n: u32, sum: f64, max: f64, missed: u32, spurious: u32, sliver: u32, narrow: u32, along_max: f64, shimmer: f64, shimmer_n: u32, gpu: f64, gpu_n: u32 }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "reflection_harness".into()));
    let clips: Vec<String> = arg("--clips").unwrap_or_else(|| "climb,strafe,orbit".into()).split(',').map(String::from).collect();
    let modes: Vec<String> = arg("--modes").unwrap_or_else(|| "sky,single,ground,probe,panes".into()).split(',').map(String::from).collect();
    let frames: u32 = arg("--frames").and_then(|s| s.parse().ok()).unwrap_or(600);
    let (w, h) = arg("--size").and_then(|s| { let (a, b) = s.split_once('x')?; Some((a.parse().ok()?, b.parse().ok()?)) }).unwrap_or((1600u32, 900u32));
    let mp4 = args.iter().any(|a| a == "--mp4");
    std::fs::create_dir_all(&out).expect("output folder");
    let ext = ShaderExt { name: "reflection-harness".into(), wgsl: WGSL.into(), bindings: vec![], blend_modes: vec![] };
    let opt = Options { ext: Some(ext), ..Options::default() };
    let mut r = Renderer::new_headless((w, h), &opt).expect("renderer");
    println!("GPU: {}", r.info);
    let mut csv = String::from("clip,mode,frame,face,mark,expected_x,expected_y,found_x,found_y,error_px\n");
    let mut table = vec![];
    let targets = targets();
    for clip in &clips {
        for mode in &modes {
            r.set_scene(&scene(mode == "panes"));
            r.set_reflections(match mode.as_str() {
                "sky" => Reflections::default(),
                "single" => Reflections { ground: Some(ReflGround { z: 0.0, albedo: GROUND_ALBEDO }), single_origin: Some([10.0, 0.0, 50.0]) },
                _ => Reflections { ground: Some(ReflGround { z: 0.0, albedo: GROUND_ALBEDO }), single_origin: None },
            });
            if mode == "probe" || mode == "panes" {
                r.set_probes(&[PROBE], 256);
                let (eye, at) = camera("still", 0.0);
                // GPU time arrives a few frames late: keep drawing a few frames after the capture and take the largest
                let (mut worst, mut base) = (0.0f32, f32::NAN);
                for k in 0..40 {
                    r.frame(Some(&view(eye, at, w, h)), None, None).expect("frame");
                    if r.gpu_ms.is_finite() { if k < 10 { worst = worst.max(r.gpu_ms); } else { base = r.gpu_ms; } }
                }
                println!("probe capture: largest frame {worst:.2} ms GPU during the 6 capture frames, {base:.2} ms after ({}x{} faces)", 256, 256);
            } else { r.set_probes(&[], 0); }
            let dir = out.join(format!("{clip}_{mode}"));
            std::fs::create_dir_all(&dir).expect("frame folder");
            let mut st = Stats::default();
            let mut prev: Option<image::RgbaImage>;
            let t0 = std::time::Instant::now();
            // still camera first (shimmer only), then the moving clip
            for (pass, n) in [("still", 30u32), (clip.as_str(), frames)] {
                prev = None;
                let mut still = Stats::default();
                for f in 0..n {
                    let t = if n > 1 { f as f32 / (n - 1) as f32 } else { 0.0 };
                    let (eye, at) = camera(pass, t);
                    let v = view(eye, at, w, h);
                    let png = if pass == "still" { out.join("still.png") } else { dir.join(format!("{f:04}.png")) };
                    r.frame(Some(&v), None, Some(&png)).expect("frame");
                    if pass != "still" && r.gpu_ms.is_finite() && f > 8 { st.gpu += r.gpu_ms as f64; st.gpu_n += 1; }
                    let img = image::open(&png).expect("read frame").to_rgba8();
                    let polys: Vec<(usize, Vec<Vec2>, Vec3, Vec3)> = faces().into_iter().enumerate().filter_map(|(k, (a, u, vv, nrm))| {
                        if (eye - a).dot(nrm) <= 0.0 { return None; }
                        let p = project_poly(&v.view_proj, &[a, a + u, a + u + vv, a + vv], w, h);
                        (p.len() >= 3).then_some((k, p, a, nrm))
                    }).collect();
                    // shimmer: mean |Δ| (0..255) on the visible faces between consecutive frames
                    if let Some(pi) = &prev {
                        let (mut s, mut c) = (0.0f64, 0u64);
                        for (x, y, px) in img.enumerate_pixels() {
                            if x % 2 == 1 || y % 2 == 1 { continue; }
                            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                            if polys.iter().any(|(_, poly, _, _)| inside_convex(p, poly)) {
                                let q = pi.get_pixel(x, y);
                                s += (0..3).map(|i| (px[i] as f64 - q[i] as f64).abs()).sum::<f64>() / 3.0; c += 1;
                            }
                        }
                        if c > 0 { let d = s / c as f64; if pass == "still" { still.shimmer += d; still.shimmer_n += 1; } else { st.shimmer += d; st.shimmer_n += 1; } }
                    }
                    if pass != "still" {
                        for (fk, poly, a, nrm) in &polys {
                            for (name, mk, quad) in &targets {
                                let mk = *mk;
                                // exact answer: the target mirrored in the face plane, projected, clipped to the face
                                let mirror = |p: Vec3| p - 2.0 * (p - *a).dot(*nrm) * *nrm;
                                let world: Vec<Vec3> = quad.iter().map(|p| mirror(*p)).collect();
                                let corners = project_poly(&v.view_proj, &world, w, h);
                                let screen = [Vec2::ZERO, Vec2::new(w as f32, 0.0), Vec2::new(w as f32, h as f32), Vec2::new(0.0, h as f32)];
                                let exp = (corners.len() >= 3).then(|| clip_poly(&clip_poly(&corners, poly), &screen)).filter(|c| c.len() >= 3 && area(c).abs() > 40.0);
                                // found: pixels of the marking's colour on this face
                                let (mut sum, mut cnt) = (Vec2::ZERO, 0u32);
                                for (x, y, px) in img.enumerate_pixels() {
                                    let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                                    if is_mark(mk, px) && inside_convex(p, poly) { sum += p; cnt += 1; }
                                }
                                let found = (cnt >= 20).then(|| sum / cnt as f32);
                                if let (Some(e), Ok(o)) = (&exp, std::env::var("HARNESS_OUTLINE")) { if o == f.to_string() {
                                    let mut im = image::open(dir.join(format!("outline_{f}.png"))).map(|i| i.to_rgba8()).unwrap_or_else(|_| img.clone());
                                    for i in 0..e.len() { let (p, q) = (e[i], e[(i + 1) % e.len()]); for k in 0..400 { let x = p + (q - p) * (k as f32 / 400.0); if x.x >= 0.0 && x.y >= 0.0 && (x.x as u32) < w && (x.y as u32) < h { im.put_pixel(x.x as u32, x.y as u32, image::Rgba([255, 255, 255, 255])); } } }
                                    im.save(dir.join(format!("outline_{f}.png"))).expect("outline");
                                } }
                                if let Some(e) = exp.as_ref().filter(|e| width(e) < SLIVER_PX) {
                                    st.sliver += 1;
                                    let ec = centroid(e);
                                    csv += &format!("{clip},{mode},{f},{fk},{name},{:.1},{:.1},{},{},sliver\n", ec.x, ec.y, found.map_or(String::new(), |p| format!("{:.1}", p.x)), found.map_or(String::new(), |p| format!("{:.1}", p.y)));
                                    continue;
                                }
                                match (exp, found) {
                                    (Some(e), Some(fp)) => {
                                        let ec = centroid(&e);
                                        let err = if width(&e) < NARROW_PX { st.narrow += 1; st.along_max = st.along_max.max((fp - ec).dot(long_axis(&e)).abs() as f64); (fp - ec).perp_dot(long_axis(&e)).abs() as f64 } else { ec.distance(fp) as f64 };
                                        st.n += 1; st.sum += err; st.max = st.max.max(err);
                                        csv += &format!("{clip},{mode},{f},{fk},{name},{:.1},{:.1},{:.1},{:.1},{err:.2}\n", ec.x, ec.y, fp.x, fp.y);
                                    }
                                    (Some(e), None) => { st.missed += 1; let ec = centroid(&e); csv += &format!("{clip},{mode},{f},{fk},{name},{:.1},{:.1},,,\n", ec.x, ec.y); }
                                    (None, Some(fp)) => { st.spurious += 1; csv += &format!("{clip},{mode},{f},{fk},{name},,,{:.1},{:.1},\n", fp.x, fp.y); }
                                    (None, None) => {}
                                }
                            }
                        }
                    }
                    prev = Some(img);
                }
                if pass == "still" { table.push((clip.clone(), mode.clone(), "still".to_string(), if still.shimmer_n > 0 { still.shimmer / still.shimmer_n as f64 } else { 0.0 })); }
            }
            let mean = if st.n > 0 { st.sum / st.n as f64 } else { f64::NAN };
            let sh = if st.shimmer_n > 0 { st.shimmer / st.shimmer_n as f64 } else { 0.0 };
            println!("{clip:>6} {mode:>6}: error mean {mean:6.2} px, max {:6.2} px over {} hits, missed {}, spurious {}, slivers {}, narrow {} (along max {:.1} px), moving Δ {sh:.2}/255, still Δ {:.3}/255, GPU {:.2} ms ({:.1} s)",
                st.max, st.n, st.missed, st.spurious, st.sliver, st.narrow, st.along_max, table.last().map(|t| t.3).unwrap_or(0.0), if st.gpu_n > 0 { st.gpu / st.gpu_n as f64 } else { f64::NAN }, t0.elapsed().as_secs_f32());
            csv += &format!("{clip},{mode},summary,,,,,,mean={mean:.2} max={:.2} hits={} missed={} spurious={} slivers={} narrow={} along_max={:.2} moving_delta={sh:.2},\n", st.max, st.n, st.missed, st.spurious, st.sliver, st.narrow, st.along_max);
            if mp4 { encode(&dir, &out.join(format!("{clip}_{mode}.mp4"))); }
        }
        if mp4 && modes.len() > 1 { stack(&modes.iter().map(|m| out.join(format!("{clip}_{m}.mp4"))).collect::<Vec<_>>(), &out.join(format!("{clip}_{}.mp4", modes.join("-")))); }
    }
    std::fs::write(out.join("results.csv"), csv).expect("write results");
    let _ = std::fs::remove_file(out.join("still.png"));
}

fn ffmpeg() -> Option<&'static str> { std::process::Command::new("ffmpeg").arg("-version").output().ok().map(|_| "ffmpeg") }
fn encode(dir: &Path, mp4: &Path) {
    let Some(ff) = ffmpeg() else { eprintln!("ffmpeg not found: frames stay in {}", dir.display()); return };
    let ok = std::process::Command::new(ff).args(["-y", "-loglevel", "error", "-framerate", "60", "-i"]).arg(dir.join("%04d.png"))
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]).arg(mp4).status().map(|s| s.success()).unwrap_or(false);
    if !ok { eprintln!("ffmpeg failed for {}", dir.display()); }
}
fn stack(inputs: &[PathBuf], mp4: &Path) {
    let Some(ff) = ffmpeg() else { return };
    let mut c = std::process::Command::new(ff);
    c.args(["-y", "-loglevel", "error"]);
    for i in inputs { c.arg("-i").arg(i); }
    let f = (0..inputs.len()).map(|k| format!("[{k}:v]scale=iw/2:ih/2[v{k}];")).collect::<String>() + &(0..inputs.len()).map(|k| format!("[v{k}]")).collect::<String>() + &format!("hstack=inputs={}", inputs.len());
    let ok = c.args(["-filter_complex", &f, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]).arg(mp4).status().map(|s| s.success()).unwrap_or(false);
    if !ok { eprintln!("ffmpeg stack failed for {}", mp4.display()); }
}
