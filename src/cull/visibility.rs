//! Visibility selection: per instance, pick a LOD mesh by screen-space error, cull instances outside the frustum or shadow box and small-pixel instances,
//! then sort visible instances per LOD level front-to-back (blended parts back-to-front) into scratch. Called every frame without allocation (capacity reserved up front).
use crate::render::PartGpu;
use glam::{Mat4, Vec3};

pub(crate) struct Params {
    pub eye: Vec3,
    /// Main view frustum planes, shadow box planes (frustum)
    pub planes: [[glam::Vec4; 6]; crate::render::VIEWS],
    /// Shadow passes present (cascade 0, cascade 1, cascade 2)
    pub shadow: [bool; 3],
    /// World-space texel size [m] per sun shadow cascade (0 = skip texel culling)
    pub shadow_texel: [f32; 3],
    /// LOD levels coarser than the view for shadow casters: sun cascades 0, 1, 2, spot shadows (`Quality::shadow_lod`)
    pub shadow_lod: [u8; 4],
    /// Main view may use shape-only LOD levels (`Quality::shape_lod`)
    pub shape_lod: bool,
    /// Spot shadow views in use (views 4..4 + spots)
    pub spots: usize,
    /// Culling on (when off, single-LOD parts use the original buffer as is)
    pub cull: bool,
    /// Screen height in pixels / (2 tan(fov/2)): world length / distance -> pixels
    pub kpx: f32,
    /// Pick the coarsest LOD level with screen error \[pixels\] below this
    pub lod_px: f32,
    /// Cull instances whose on-screen diameter is smaller than this many pixels (0 = off)
    pub px_cull: f32,
}

/// Fill lv, vis and far per part and collect visible instance matrices into scratch. Returns = (instances drawn on screen, triangle count)
pub(crate) fn select(parts: &mut [PartGpu], scratch: &mut Vec<[f32; 20]>, q: &Params) -> (u32, u64) {
    scratch.clear();
    let mut drawn = (0u32, 0u64);
    for p in parts.iter_mut() {
        let nlev = p.lod_err.len();
        p.far = 0.0;
        if nlev > 1 {
            for (i, s) in p.sph.iter().enumerate() {
                let d = (Vec3::new(s[0], s[1], s[2]).distance(q.eye) - s[3]).max(0.01);
                let allow = q.lod_px * d / (q.kpx * p.scl[i]);
                let mut l = nlev - 1;
                while l > 0 && p.lod_err[l] > allow { l -= 1; }
                if !q.shape_lod { while l > 0 && (p.lod_shape >> l) & 1 == 1 { l -= 1; } }
                p.lv[i] = l as u8;
            }
        }
        for k in 0..crate::render::VIEWS {
            let n = p.data.len() as u32;
            // If there is no such LOD level, leave the entry empty (not drawn)
            if (k == 2 && !q.shadow[1]) || (k == 3 && !q.shadow[2]) || (k >= 4 && k - 4 >= q.spots) { for l in 0..nlev { p.vis[l][k] = (0, 0, false); } continue; }
            if (!q.cull && nlev == 1 && !p.moving) || (k == 1 && !q.shadow[0]) { p.vis[0][k] = (0, n, true); for l in 1..nlev { p.vis[l][k] = (0, 0, false); } continue; }
            let sh_texel = if (1..=3).contains(&k) { q.shadow_texel[k - 1] } else { 0.0 };
            for l in 0..nlev {
                // Sort this LOD level's visible instances front-to-back (occluded surfaces drawn later, less overdraw)
                p.keys.clear();
                for (i, s) in p.sph.iter().enumerate() {
                    let lv_use = if k == 0 { p.lv[i] as usize } else { (p.lv[i] as usize).saturating_add(q.shadow_lod[(k - 1).min(3)] as usize).min(nlev - 1) };
                    if lv_use != l || (q.cull && !inside(&q.planes[k], s)) { continue; }
                    // Skip sub-texel shadow casters in far sun cascades (diameter < 1.5 shadow texels)
                    if sh_texel > 0.0 && 2.0 * s[3] < 1.5 * sh_texel { continue; }
                    let d2 = Vec3::new(s[0], s[1], s[2]).distance_squared(q.eye);
                    if k == 0 && q.px_cull > 0.0 && 2.0 * s[3] * q.kpx < q.px_cull * (d2.sqrt() - s[3]) { continue; }
                    p.keys.push((d2, i as u32));
                }
                let cnt = p.keys.len() as u32;
                if k == 0 { for &(d2, _) in &p.keys { p.far = p.far.max(d2); } }
                if nlev == 1 && cnt == n && !p.blend && !p.moving { p.vis[l][k] = (0, n, true); continue; }
                if k == 0 { if p.blend { p.keys.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); } else { p.keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)); } }
                let start = scratch.len() as u32;
                for &(_, i) in &p.keys { scratch.push(p.data[i as usize]); }
                p.vis[l][k] = (start, cnt, false);
            }
        }
        if p.show { for l in 0..nlev { drawn.0 += p.vis[l][0].1; drawn.1 += p.lod_tris[l] * p.vis[l][0].1 as u64; } }
    }
    drawn
}

/// Clip planes from a projection matrix (normalized ax+by+cz+d ≥ 0 is inside). Frustum (reverse-Z, infinite far): four side planes + near plane (z ≤ w).
/// ortho = shadow box: four side planes + near and far (0 ≤ z ≤ w)
pub(crate) fn frustum(m: &Mat4, ortho: bool) -> [glam::Vec4; 6] {
    let r = |i: usize| m.row(i);
    let n = |p: glam::Vec4| p / p.truncate().length().max(1e-12);
    let far = if ortho { n(r(2)) } else { glam::Vec4::new(0.0, 0.0, 0.0, 1.0) }; // infinite far: an always-true plane
    [n(r(3) + r(0)), n(r(3) - r(0)), n(r(3) + r(1)), n(r(3) - r(1)), n(r(3) - r(2)), far]
}

pub(crate) fn inside(pl: &[glam::Vec4; 6], s: &[f32; 4]) -> bool {
    let c = glam::Vec4::new(s[0], s[1], s[2], 1.0);
    pl.iter().all(|p| p.dot(c) >= -s[3])
}
