//! View from below a water surface (`Renderer::set_underwater`; the open sea switches it on by itself): light dies away with distance and
//! depth, colour by colour, and the water shines with the daylight it scatters. The surface seen from below shows the world above
//! bent into a round window (Snell), and around it the mirrored deep
use crate::render::FrameU;

/// Water to look through while the camera is below `level`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Underwater {
    /// Height of the surface over the camera \[m\]
    pub level: f32,
    /// How far waves rise above `level` at most \[m\]; things up to there count as in the water
    pub waves: f32,
    /// Light lost along a line of sight per metre, for red, green and blue. A dark thing vanishes at about 4.6 / attenuation
    pub attenuation: [f32; 3],
    /// Share of the daylight the water sends to the eye when looking level just below the surface, for red, green and blue: its own colour
    pub scatter: [f32; 3],
    /// Shafts of sunlight that the waves gather, 0 (none) .. 1
    pub shafts: f32,
}
impl Underwater {
    /// Lake or pond at `level`: `turbidity` 0 (clear, one sees 15 m) .. 1 (3 m). Green goes farthest
    pub fn lake(level: f32, turbidity: f32) -> Self {
        let t = turbidity.clamp(0.0, 1.0);
        let c = 0.3 + 1.3 * t;
        let s = 0.12 + 0.18 * t;
        Self { level, waves: 0.05, attenuation: [1.6 * c, 0.85 * c, 1.15 * c], scatter: [0.45 * s, 1.0 * s, 0.8 * s], shafts: 0.4 }
    }
    /// Sea water at `level` whose colour from above is `deep` (as in [`crate::sea::Sea::deep`]): `turbidity` 0 (one sees 60 m) .. 1 (4 m).
    /// Blue goes farthest in clear water, green in muddy water
    pub fn sea(level: f32, turbidity: f32, deep: [f32; 3]) -> Self {
        let t = turbidity.clamp(0.0, 1.0);
        let c = 0.07 + 1.0 * t;
        Self { level, waves: 0.0, attenuation: [c + 0.25, c * 0.95 + 0.02, c * (0.85 + 0.35 * t)], scatter: deep.map(|d| d * 4.0), shafts: 0.4 }
    }
    /// Daylight dies away with depth at this share of the attenuation along a line of sight (part of the scattered light still goes down)
    const DEPTH: f32 = 0.35;
    /// Write the shader values for a camera at height `z`; off when the camera is above the water or there is none
    pub(crate) fn fill(w: Option<&Self>, f: &mut FrameU, z: f32) {
        let Some(w) = w.filter(|w| z < w.level) else { f.under = [[0.0; 4]; 3]; return };
        let sun_up = f.sun_dir[2].max(0.0);
        let light = |k: usize| (f.sun_col[k] * sun_up + f.hemi_sky[k]) * std::f32::consts::FRAC_1_PI;
        let s = [0, 1, 2].map(|k| w.scatter[k] * light(k));
        let a = w.attenuation.map(|a| a.max(1e-3));
        // Shafts need the sun itself, high enough to light the water steeply
        let shafts = w.shafts.clamp(0.0, 1.0) * f.sun_disc[3].clamp(0.0, 1.0) * (sun_up * 4.0).min(1.0);
        f.under = [[a[0] * Self::DEPTH, a[1] * Self::DEPTH, a[2] * Self::DEPTH, 1.0 + shafts], [s[0], s[1], s[2], w.level], [a[0], a[1], a[2], w.waves.max(0.0) + 1e-3]];
    }
}
