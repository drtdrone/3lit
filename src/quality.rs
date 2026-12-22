// Quality tiers and automatic resolution scaling.
// The scene is drawn at (window logical size x scale) and stretched to the surface size. The overlay (menus, OSD) is always at surface resolution.

/// One quality tier. ratio: device scale cap, cap_mp: draw size cap \[megapixels\], msaa, shadow map size, px_cull: objects smaller than this on screen are culled \[pixels\],
/// macro_layers: number of large-scale ground pattern layers, shadow_lod: how many LOD levels coarser than the view each shadow map draws casters
/// (sun cascades 0, 1, 2, then spot shadows; [`SHADOW_LOD_COARSEST`] = coarsest level). Coarser casters thin foliage, so trees lose self-shadowing
/// and ground shadows thin out; lower tiers trade that for a cheaper shadow pass. shape_lod: the main view may draw shape-only LOD levels
/// (`Part::lod_shape`: texture coordinates and normals not preserved, so textures and shading shift on nearby objects). cloud_checker: volumetric
/// clouds ray-march one pixel of each 2x2 block per frame and reuse history for the rest (cheaper, but the sky crawls when the camera moves slowly)
#[derive(Clone, Copy, Debug)]
pub struct Quality { pub name: &'static str, pub ratio: f32, pub cap_mp: f32, pub msaa: bool, pub shadow: u32, pub px_cull: f32, pub macro_layers: u32, pub shadow_lod: [u8; 4], pub shape_lod: bool, pub cloud_checker: bool,
    /// Pixels per direction in baked tree impostors (from the next `set_scene`)
    pub imp_cell: u32 }

/// `Quality::shadow_lod` value meaning the coarsest LOD level
pub const SHADOW_LOD_COARSEST: u8 = u8::MAX;

pub const QUALITY: [Quality; 4] = [
    Quality { name: "low", ratio: 1.0, cap_mp: 1.0, msaa: false, shadow: 1024, px_cull: 2.0, macro_layers: 0, shadow_lod: [1, 2, SHADOW_LOD_COARSEST, 1], shape_lod: true, cloud_checker: true, imp_cell: 64 },
    Quality { name: "medium", ratio: 1.5, cap_mp: 2.1, msaa: true, shadow: 1024, px_cull: 1.0, macro_layers: 1, shadow_lod: [1, 2, SHADOW_LOD_COARSEST, 1], shape_lod: true, cloud_checker: true, imp_cell: 96 },
    Quality { name: "high", ratio: 2.0, cap_mp: 3.7, msaa: true, shadow: 2048, px_cull: 1.0, macro_layers: 2, shadow_lod: [0, 0, 1, 0], shape_lod: false, cloud_checker: false, imp_cell: 96 },
    Quality { name: "native", ratio: f32::INFINITY, cap_mp: f32::INFINITY, msaa: true, shadow: 2048, px_cull: 1.0, macro_layers: 2, shadow_lod: [0, 0, 1, 0], shape_lod: false, cloud_checker: false, imp_cell: 96 },
];

/// Weak GPU (integrated graphics, software): decided by adapter name
pub fn weak_gpu(name: &str) -> bool {
    let n = name.to_lowercase();
    if ["swiftshader", "llvmpipe", "softpipe", "software", "microsoft basic render"].iter().any(|k| n.contains(k)) { return true; }
    if n.contains("intel") && !n.split(|c: char| !c.is_alphanumeric()).any(|w| w == "arc") { return true; }
    if ["radeon(tm) graphics", "radeon graphics", "radeon vega", "mali", "adreno", "powervr"].iter().any(|k| n.contains(k)) { return true; }
    false
}

/// Name (auto|low|medium|high|native) -> tier. auto is low on a weak GPU, otherwise high
pub fn pick(name: &str, gpu: &str) -> Quality {
    let want = if name == "auto" { if weak_gpu(gpu) { "low" } else { "high" } } else { name };
    QUALITY.iter().copied().find(|q| q.name == want).unwrap_or(QUALITY[2])
}

/// Next lower tier for automatic step-down (native -> high -> medium -> low). None at low
pub fn lower(name: &str) -> Option<&'static str> {
    match name { "native" => Some("high"), "high" => Some("medium"), "medium" => Some("low"), _ => None }
}

pub const SCALE_MIN: f32 = 0.5;
pub const SCALE_MAX: f32 = 1.0;
const SCALE_STEP: f32 = 0.05;

/// Scene draw size \[pixels\]. Window physical pixels (pw, ph), device scale dpr (Mac Retina 2), resolution scale scale (0.5~1)
pub fn render_size(pw: u32, ph: u32, dpr: f32, q: &Quality, scale: f32) -> (u32, u32) {
    let (cw, ch) = (pw as f32 / dpr, ph as f32 / dpr); // logical (CSS) size
    let capped = dpr.min(q.ratio).min((q.cap_mp * 1e6 / (cw * ch).max(1.0)).sqrt());
    let r = capped * scale.clamp(SCALE_MIN, SCALE_MAX);
    (((cw * r).round() as u32).clamp(1, pw), ((ch * r).round() as u32).clamp(1, ph))
}

/// Automatic scale. Every 0.5 s, decided from the p90 frame time of the last 0.75 s.
/// If p90 > target x 1.2, lower by 0.05; if p90 < target x 1.05 for 2 s in a row, raise by 0.05. A lowered scale is not raised again for 10 s (doubles on repeat, max 60 s).
/// If GPU time is known, lower only when the GPU uses 85 % or more of the target (if it is lighter but still slow, pixels are not the cause),
/// If the scale is already at its minimum and frames stay slow and GPU-bound for 3 s, sets tier_down (the caller lowers the quality tier and clears it).
/// raise only when the predicted GPU time at the raised scale (∝ scale²) is below 85 % of the target; if the prediction is below 60 %, ignore the failed-scale wait
pub struct AutoScale {
    pub scale: f32,
    t: [f64; 256], f: [f32; 256], g: [f32; 256], head: usize, n: usize, buf: [f32; 256], gbuf: [f32; 256],
    last_decide: f64, hold_until: f64, up: u32, failed_scale: f32, failed_until: f64, backoff: f64, changed_at: f64,
    pub changes: u32,
    /// Decisions in a row at minimum scale that were still slow and GPU-bound
    floor_slow: u32,
    /// Set when a lower quality tier is needed; the caller clears it with take_tier_down
    pub tier_down: bool,
}

impl AutoScale {
    pub fn new(scale: f32) -> Self {
        Self { scale, t: [0.0; 256], f: [0.0; 256], g: [f32::NAN; 256], head: 0, n: 0, buf: [0.0; 256], gbuf: [0.0; 256], last_decide: f64::NEG_INFINITY, hold_until: 0.0, up: 0,
            failed_scale: f32::INFINITY, failed_until: 0.0, backoff: 10.0, changed_at: f64::NEG_INFINITY, changes: 0, floor_slow: 0, tier_down: false }
    }
    /// One frame: interval ms, GPU time gpu (NaN if unknown)
    pub fn frame(&mut self, t: f64, ms: f32, gpu: f32) {
        self.t[self.head] = t; self.f[self.head] = ms; self.g[self.head] = gpu;
        self.head = (self.head + 1) % 256; self.n = (self.n + 1).min(256);
    }
    /// true once after a step-down was requested (clears the flag)
    pub fn take_tier_down(&mut self) -> bool { std::mem::take(&mut self.tier_down) }
    /// Window resized: no decision for 1 s
    pub fn settle(&mut self, t: f64) { self.hold_until = t + 1.0; self.up = 0; self.changed_at = t; }
    /// Decide. target_ms = display refresh period. true if changed
    pub fn update(&mut self, t: f64, target_ms: f32) -> bool {
        if t - self.last_decide < 0.5 || t < self.hold_until { return false; }
        self.last_decide = t;
        let (mut k, mut gn) = (0, 0);
        for j in 0..self.n {
            let i = (self.head + 256 - 1 - j) % 256;
            if t - self.t[i] > 0.75 || self.t[i] <= self.changed_at { break; }
            self.buf[k] = self.f[i]; k += 1;
            if !self.g[i].is_nan() { self.gbuf[gn] = self.g[i]; gn += 1; }
        }
        if k < 5 { return false; }
        let s = &mut self.buf[..k];
        s.sort_unstable_by(|a, b| a.total_cmp(b));
        let p90 = s[(k - 1).min((0.9 * k as f32) as usize)];
        // GPU time arrives a few frames late and is noisy, so use the median
        let gpu = if gn > 0 { let g = &mut self.gbuf[..gn]; g.sort_unstable_by(|a, b| a.total_cmp(b)); g[gn / 2] } else { f32::NAN };
        let known = !gpu.is_nan();
        // Scale cannot go lower: after 6 slow decisions in a row (3 s), ask for a lower tier and wait 2 s before judging again
        if self.scale <= SCALE_MIN && p90 > target_ms * 1.2 && !(known && gpu < target_ms * 0.85) {
            self.floor_slow += 1;
            if self.floor_slow >= 6 { self.floor_slow = 0; self.tier_down = true; self.hold_until = t + 2.0; self.changed_at = t; }
            return false;
        }
        self.floor_slow = 0;
        if p90 > target_ms * 1.2 && self.scale > SCALE_MIN && !(known && gpu < target_ms * 0.85) {
            let repeat = self.scale >= self.failed_scale && t < self.failed_until + 60.0;
            self.backoff = if repeat { (self.backoff * 2.0).min(60.0) } else { 10.0 };
            self.failed_scale = self.scale; self.failed_until = t + self.backoff;
            self.scale = r2(self.scale - SCALE_STEP).max(SCALE_MIN);
            self.up = 0; self.changes += 1; self.changed_at = t;
            return true;
        }
        let next = r2(self.scale + SCALE_STEP).min(SCALE_MAX);
        let gnext = gpu * (next / self.scale) * (next / self.scale);
        let banned = t < self.failed_until && next >= self.failed_scale && !(known && gnext < target_ms * 0.6);
        if p90 < target_ms * 1.05 && (!known || gnext < target_ms * 0.85) && self.scale < SCALE_MAX && !banned {
            self.up += 1;
            if self.up >= 4 { self.scale = next; self.up = 0; self.changes += 1; self.changed_at = t; return true; }
        } else { self.up = 0; }
        false
    }
}

fn r2(x: f32) -> f32 { (x * 100.0).round() / 100.0 }

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `secs` of frames at `ms` each (GPU time `gpu`), deciding every frame like the app does
    fn run(a: &mut AutoScale, t0: f64, secs: f64, ms: f32, gpu: f32) -> f64 {
        let mut t = t0;
        while t < t0 + secs { t += ms as f64 / 1e3; a.frame(t, ms, gpu); a.update(t, 16.67); }
        t
    }

    #[test]
    fn steps_tier_down_only_at_minimum_scale() {
        let mut a = AutoScale::new(SCALE_MAX);
        // 30 ms GPU-bound frames: the scale falls to the minimum first, then a tier step-down is requested
        let t = run(&mut a, 0.0, 6.0, 30.0, 29.0);
        assert!(!a.tier_down, "no step-down before the scale reaches its minimum");
        let t = run(&mut a, t, 6.0, 30.0, 29.0);
        assert_eq!(a.scale, SCALE_MIN);
        assert!(a.take_tier_down() && !a.tier_down);
        // CPU-bound (GPU light) at minimum scale: lowering the tier would not help
        let mut b = AutoScale::new(SCALE_MIN);
        run(&mut b, t, 10.0, 30.0, 5.0);
        assert!(!b.tier_down);
        // Fast frames: never
        let mut c = AutoScale::new(SCALE_MIN);
        run(&mut c, 0.0, 10.0, 10.0, 8.0);
        assert!(!c.tier_down);
    }

    #[test]
    fn lower_chain() {
        assert_eq!(lower("native"), Some("high"));
        assert_eq!(lower("high"), Some("medium"));
        assert_eq!(lower("medium"), Some("low"));
        assert_eq!(lower("low"), None);
    }

    #[test]
    fn shadow_lod_never_finer_on_lower_tiers() {
        // high and native draw near and middle sun cascades at the view's LOD (foliage keeps its self-shadowing)
        for q in QUALITY.iter().filter(|q| q.name == "high" || q.name == "native") { assert_eq!(q.shadow_lod[..2], [0, 0], "{}", q.name); assert!(!q.shape_lod && !q.cloud_checker, "{}", q.name); }
        for w in QUALITY.windows(2) {
            for c in 0..4 { assert!(w[0].shadow_lod[c] >= w[1].shadow_lod[c], "{} draws finer shadow casters than {}", w[0].name, w[1].name); }
        }
    }
}
