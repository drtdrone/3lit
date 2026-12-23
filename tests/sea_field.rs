//! Sea::field, Sea::bend and Sea::absorb: the drawn surface is Sea::height with both grids, neutral grids change no pixel, short waves do
//! not bend, and a bright bottom shows deeper in clear water.
//!   cargo test --release --test sea_field
use glam::{Mat4, Vec3};
use std::sync::Arc;
use trilit::render::{Options, Renderer, View};
use trilit::scene::{Env, Material, Part, Scene, Vertex};
use trilit::sea::{Sea, SeaBend, SeaField, SeaWave};

const W: u32 = 300;
fn quad(z: f32, base: [f32; 4]) -> Part {
    let v = |x: f32, y: f32| Vertex { pos: [x, y, z], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    Part::new("quad", vec![v(-300.0, -300.0), v(300.0, -300.0), v(300.0, 300.0), v(-300.0, 300.0)], vec![0, 1, 2, 0, 2, 3], Material { base, ..Default::default() }, vec![Mat4::IDENTITY])
}
fn renderer(z: f32, base: [f32; 4]) -> Renderer {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene_copy(true);
    r.set_scene(&Scene { env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], ..Default::default() }), parts: vec![quad(z, base)], ..Default::default() });
    r
}
/// From straight above: 1 pixel = 0.4 m at the level of the sea
fn view() -> View {
    let eye = Vec3::new(0.0, 0.0, 60.0);
    let fov = std::f32::consts::FRAC_PI_2;
    View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, -Vec3::Z, Vec3::Y), eye, fwd: -Vec3::Z, focus: eye, fov_y: fov }
}
fn shot(r: &mut Renderer, s: &Sea, name: &str) -> image::RgbImage {
    r.set_sea(Some(s));
    let out = std::env::temp_dir().join(format!("trilit_sea_field_{name}.png"));
    r.frame(Some(&view()), None, None).expect("frame");
    r.frame(Some(&view()), None, Some(out.as_path())).expect("frame");
    image::open(&out).expect("read shot").to_rgb8()
}
fn grids(height: impl Fn(f32, f32) -> f32, delay: impl Fn(f32, f32) -> f32) -> (Arc<SeaField>, Arc<SeaBend>) {
    let (n, c, o) = (61usize, 4.0f32, -120.0f32);
    let v = |f: &dyn Fn(f32, f32) -> f32| (0..n * n).map(|q| f(o + c * (q % n) as f32, o + c * (q / n) as f32)).collect::<Vec<_>>();
    (Arc::new(SeaField { origin: [o; 2], cell: c, cols: n as u32, rows: n as u32, height: v(&height), limit: vec![] }),
     Arc::new(SeaBend { origin: [o; 2], cell: c, cols: n as u32, rows: n as u32, delay: v(&delay), dir: [1.0, 0.0] }))
}

/// A plane just above the mean level hides the sea except where waves rise through it: that edge must be where Sea::height says
#[test]
fn drawn_surface_is_height() {
    let k = std::f64::consts::TAU / 30.0;
    let wave = SeaWave { bend: 1.0, ..SeaWave::at([1.0, 0.0], k, 1.0, 1.0, 0.4, 0.0, [0.0; 2]) };
    let (field, bend) = grids(|x, _| 0.6 + 0.4 * (x * 0.03).sin(), |x, y| 12.0 * (y * 0.05).sin() + 0.1 * x);
    let sea = Sea { waves: vec![wave], field: Some(field), bend: Some(bend), ..Default::default() };
    let mut r = renderer(0.3, [1.0, 0.0, 0.0, 1.0]);
    let img = shot(&mut r, &sea, "height");
    let (mut bad, mut n, mut wet) = (0, 0, 0);
    for (px, py, c) in img.enumerate_pixels() {
        let (x, y) = ((px as f32 + 0.5 - 150.0) * 59.7 / 150.0, (150.0 - py as f32 - 0.5) * 59.7 / 150.0);
        // Look only where a tenth of a metre more or less, and a pixel aside, makes no difference
        let h = sea.height(x, y);
        if (h - 0.3).abs() < 0.12 { continue; }
        n += 1;
        let water = (c[0] as i32) < c[1] as i32 + c[2] as i32 || c[0] < 120;
        if h > 0.3 { wet += 1; }
        if water != (h > 0.3) { bad += 1; }
    }
    assert!(wet > n / 10 && wet < n * 9 / 10, "test view shows no edge: {wet} of {n}");
    assert!(bad * 200 < n, "{bad} of {n} pixels are not where Sea::height says");
    // The bend matters: the crests are elsewhere without it
    let straight = Sea { bend: None, ..sea.clone() };
    assert!((-100..100).any(|i| (straight.height(i as f32 * 0.5, 30.0) - sea.height(i as f32 * 0.5, 30.0)).abs() > 0.5));
}

/// The same with water too shallow for the waves: high and low ones, on both sides of the limit
#[test]
fn drawn_surface_is_height_under_a_limit() {
    let k = std::f64::consts::TAU / 30.0;
    let waves = vec![SeaWave { bend: 1.0, ..SeaWave::at([1.0, 0.0], k, 1.0, 1.0, 0.4, 0.0, [0.0; 2]) }, SeaWave::at([0.0, 1.0], 2.0 * k, 1.4, 0.3, 0.0, 0.0, [0.0; 2])];
    let (field, bend) = grids(|x, _| 0.8 + 0.2 * (x * 0.03).sin(), |_, y| 0.1 * y);
    let mut field = (*field).clone();
    field.limit = (0..61 * 61).map(|q| ((q / 61) as f32 - 20.0).max(0.0) * 0.15).collect();
    let sea = Sea { waves, field: Some(Arc::new(field.clone())), bend: Some(bend), ..Default::default() };
    let hs = sea.significant();
    assert!((hs - 4.0 * (0.5f32 + 0.045).sqrt()).abs() < 1e-5);
    assert!(field.limited(0.0, -55.0, hs) < 0.6 * field.factor(0.0, -55.0) && field.limited(0.0, 55.0, hs) == field.factor(0.0, 55.0));
    let mut r = renderer(0.3, [1.0, 0.0, 0.0, 1.0]);
    let img = shot(&mut r, &sea, "limit");
    let free = Sea { field: Some(Arc::new(SeaField { limit: vec![], ..field })), ..sea.clone() };
    let (mut bad, mut n, mut cut) = (0, 0, 0);
    for (px, py, c) in img.enumerate_pixels() {
        let (x, y) = ((px as f32 + 0.5 - 150.0) * 59.7 / 150.0, (150.0 - py as f32 - 0.5) * 59.7 / 150.0);
        let h = sea.height(x, y);
        if (h - 0.3).abs() < 0.12 { continue; }
        n += 1;
        let water = (c[0] as i32) < c[1] as i32 + c[2] as i32 || c[0] < 120;
        if water != (h > 0.3) { bad += 1; }
        if (free.height(x, y) > 0.3) != (h > 0.3) { cut += 1; }
    }
    assert!(cut * 50 > n, "the limit moves no edge: {cut} of {n}");
    assert!(bad * 200 < n, "{bad} of {n} pixels are not where Sea::height says");
}

/// Factor f under ratio r draws the sea of factor F: the shader has the same formula
#[test]
fn shader_limits_the_height() {
    let waves = vec![SeaWave::at([0.6, 0.8], 0.2, 1.4, 0.4, 1.0, 0.0, [0.0; 2]), SeaWave::at([1.0, 0.0], 0.7, 2.6, 0.1, 2.0, 0.0, [0.0; 2])];
    let plain = Sea { waves, ..Default::default() };
    let hs = plain.significant();
    // So far down that no wave breaks
    let mut r = renderer(-40.0, [0.5, 0.45, 0.35, 1.0]);
    shot(&mut r, &plain, "limit_first");
    let mut draw = |f: f32, limit: Option<f32>| {
        let (g, _) = grids(|_, _| f, |_, _| 0.0);
        let g = SeaField { limit: limit.map_or(vec![], |l| vec![l; 61 * 61]), ..(*g).clone() };
        shot(&mut r, &Sea { field: Some(Arc::new(g)), ..plain.clone() }, "limited")
    };
    let worst = |a: &image::RgbImage, b: &image::RgbImage| a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    for (f, ratio, want) in [(1.0, 0.5, 0.5), (1.0, 1.0, 0.875), (2.0, 2.0, 1.75), (0.8, 1.0, 0.775), (1.0, 1.5001, 1.0), (0.0, 0.1, 0.0)] {
        let (a, b) = (draw(f, Some((ratio - 0.1) * hs)), draw(want, None));
        assert!(worst(&a, &b) <= 2, "{f} {ratio}: {}", worst(&a, &b));
        if f - want > 0.1 { assert!(worst(&draw(f, None), &b) > 4, "{f} {ratio}: the test sees no difference"); }
    }
}

#[test]
fn neutral_grids_change_nothing() {
    let waves = || vec![SeaWave { bend: 1.0, ..SeaWave::at([0.6, 0.8], 0.2, 1.4, 0.4, 1.0, 0.0, [0.0; 2]) }, SeaWave::at([1.0, 0.0], 0.7, 2.6, 0.1, 2.0, 0.0, [0.0; 2])];
    let plain = Sea { waves: waves(), ..Default::default() };
    let (one, none) = grids(|_, _| 1.0, |_, _| 0.0);
    let mut r = renderer(-6.0, [0.5, 0.45, 0.35, 1.0]);
    // The first pictures of a sea (one, up to three when the GPU is busy) may round a value or two differently from all that follow
    let mut a = shot(&mut r, &plain, "plain");
    let mut same = 0;
    for _ in 0..20 {
        let b = shot(&mut r, &plain, "plain");
        same = if a == b { same + 1 } else { 0 };
        a = b;
        if same == 3 { break; }
    }
    assert_eq!(same, 3, "the same sea never draws the same picture");
    assert!(a == shot(&mut r, &Sea { field: Some(one.clone()), bend: Some(none), ..plain.clone() }, "neutral"));
    // Neither does a limit that deep water never reaches
    assert!(a == shot(&mut r, &Sea { field: Some(Arc::new(SeaField { limit: vec![60.0; 61 * 61], ..(*one).clone() })), ..plain.clone() }, "deep"));
    // A bend that no wave takes (bend = 0) does nothing either
    let (_, bend) = grids(|_, _| 1.0, |x, y| 0.3 * x + 0.2 * y);
    let short = Sea { waves: waves().into_iter().map(|w| SeaWave { bend: 0.0, ..w }).collect(), bend: Some(bend.clone()), ..plain.clone() };
    assert!(a == shot(&mut r, &short, "short"));
    assert!(a != shot(&mut r, &Sea { bend: Some(bend), ..plain.clone() }, "bent"));
    // Taken away again, the sea is as before
    assert!(a == shot(&mut r, &plain, "again"));
}

/// The wave vector of the shading is the slope of the delay as `SeaBend::slope` gives it
#[test]
fn slope_of_the_delay() {
    let (_, b) = grids(|_, _| 1.0, |x, y| 0.001 * x * x - 0.4 * y);
    for (x, y) in [(3.0f32, 5.0f32), (-41.3, 77.7), (90.0, -11.0)] {
        let g = b.slope(x, y);
        assert!((g[0] - 0.002 * x).abs() < 1e-3 && (g[1] + 0.4).abs() < 1e-3, "{g:?} at {x} {y}");
    }
}

#[test]
fn clear_water_shows_the_bottom() {
    let mean = |z: f32, absorb: Option<[f32; 3]>| {
        let img = shot(&mut renderer(z, [0.7, 0.66, 0.55, 1.0]), &Sea { absorb, turbidity: 0.05, ..Default::default() }, "clear");
        let mut s = [0.0f32; 3];
        for p in img.pixels() { for i in 0..3 { s[i] += p[i] as f32 / (W * W) as f32; } }
        s
    };
    let coral = Some([0.35, 0.05, 0.03]);
    let (thin, mid, deep) = (mean(-1.0, coral), mean(-6.0, coral), mean(-60.0, coral));
    // Red goes first, so the sand turns turquoise, then blue; the bottom at 6 m is still far brighter than deep water
    assert!(thin[0] > mid[0] + 30.0 && mid[1] > mid[0] + 40.0 && mid[2] > mid[0] + 40.0, "{thin:?} {mid:?}");
    assert!(mid[1] > deep[1] + 40.0, "{mid:?} {deep:?}");
    let muddy = mean(-6.0, None);
    assert!(mid[1] > muddy[1] + 15.0, "{mid:?} {muddy:?}");
}

/// Behind the outline of a ridge on the bottom the ground lies far off: no wave breaks there, the water is deep on both sides
#[test]
fn ridges_far_down_break_no_wave() {
    let mut opt = Options::default();
    opt.tune.msaa = Some(false);
    let mut r = Renderer::new_headless((W, W), &opt).expect("renderer");
    r.set_scene_copy(true);
    let v = |x: f32, y: f32, z: f32| Vertex { pos: [x, y, z], nrm: [0.0, 0.0, 1.0], uv: [0.0; 2], col: [1.0; 4], ext: [0.0; 4] };
    let (mut vs, mut ix) = (vec![], vec![]);
    // Ridges across the view, 15 m under water, 12 m high, slanting a little
    for i in 0..60 {
        let (y, z) = (i as f32 * 6.0, if i % 2 == 0 { -27.0 } else { -15.0 });
        vs.extend([v(-300.0, y - 40.0, z), v(300.0, y + 40.0, z)]);
        if i > 0 { let b = 2 * i as u32; ix.extend([b - 2, b - 1, b + 1, b - 2, b + 1, b]); }
    }
    let bed = Part::new("bed", vs, ix, Material { base: [0.02, 0.02, 0.02, 1.0], ..Default::default() }, vec![Mat4::IDENTITY]);
    r.set_scene(&Scene { env: Some(Env { shadow: false, sun: [0.0; 3], hemi_sky: [3.0; 3], hemi_ground: [3.0; 3], horizon: [0.0; 3], zenith: [0.0; 3], ..Default::default() }), parts: vec![bed], ..Default::default() });
    let wave = SeaWave::at([1.0, 0.0], 0.05, 0.7, 2.0, 0.0, 0.0, [0.0; 2]);
    let sea = Sea { waves: vec![wave], whitecaps: 0.0, deep: [0.0; 3], shallow: [0.0; 3], absorb: Some([0.05; 3]), ..Default::default() };
    r.set_sea(Some(&sea));
    let (eye, fwd, fov) = (Vec3::new(0.0, -60.0, 25.0), Vec3::new(0.0, 0.93, -0.36).normalize(), 0.9f32);
    let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(fov, 1.0, 0.1) * Mat4::look_to_rh(eye, fwd, Vec3::Z), eye, fwd, focus: eye, fov_y: fov };
    let out = std::env::temp_dir().join("trilit_sea_field_ridge.png");
    r.frame(Some(&view), None, None).expect("frame");
    r.frame(Some(&view), None, Some(out.as_path())).expect("frame");
    let img = image::open(&out).expect("read shot").to_rgb8();
    let white = img.enumerate_pixels().filter(|(_, y, p)| *y > 60 && p[0] > 150).count();
    assert!(white == 0, "{white} white pixels");
}

/// `Sea::trails` adds foam and light where waves break, and nothing to a sea without waves
#[test]
fn trails_need_breaking_waves() {
    let mut r = renderer(-0.8, [0.5, 0.45, 0.35, 1.0]);
    let still = Sea { trails: false, ..Default::default() };
    let rough = Sea { waves: vec![SeaWave::at([1.0, 0.0], 0.15, 1.2, 0.7, 0.0, 0.0, [0.0; 2])], ..still.clone() };
    for _ in 0..4 { shot(&mut r, &still, "trails"); }
    let mut diff = |s: &Sea| {
        let (a, b) = (shot(&mut r, s, "trails_off"), shot(&mut r, &Sea { trails: true, ..s.clone() }, "trails_on"));
        a.pixels().zip(b.pixels()).filter(|(a, b)| (0..3).any(|k| a[k].abs_diff(b[k]) > 12)).count()
    };
    assert_eq!(diff(&still), 0);
    let n = diff(&rough);
    assert!(n > (W * W / 20) as usize, "{n}");
}
