//! Moon surface map for `NightSky`'s moon (`Renderer::set_moon_map`): an equirectangular colour map and optional heights,
//! packed into one two-layer texture array with mipmaps. Layer 0 = colour (sRGB bytes, decoded in the shader), layer 1 =
//! surface slopes toward east and north from the heights (RG, ±0.5 mapped to 0..255) for relief at the terminator.

use crate::scene::MOON_RADIUS;

/// An equirectangular moon map: longitude −180° to 180° from left to right (0° = the mean near-side centre), latitude 90° at
/// the top. `color` is RGBA8 sRGB, `w` x `h`. `height` = heights \[m\] on their own grid (any size, same projection)
pub struct MoonMap { pub w: u32, pub h: u32, pub color: Vec<u8>, pub height: Option<(u32, u32, Vec<f32>)> }

/// Slope scale stored in layer 1: byte = 127.5 + 127.5 · clamp(SLOPE_K · slope, −1, 1)
pub(crate) const SLOPE_K: f32 = 2.0;

/// Bilinear height at map coordinates (u, v) in 0..1 (u wraps, v clamps)
fn height_at(hw: u32, hh: u32, h: &[f32], u: f32, v: f32) -> f32 {
    let x = u * hw as f32 - 0.5;
    let y = (v * hh as f32 - 0.5).clamp(0.0, hh as f32 - 1.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let xi = |k: i64| k.rem_euclid(hw as i64) as usize;
    let yi = |k: i64| (k.clamp(0, hh as i64 - 1)) as usize;
    let at = |xx: i64, yy: i64| h[yi(yy) * hw as usize + xi(xx)];
    let (x0, y0) = (x0 as i64, y0 as i64);
    let a = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
    let b = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
    a + (b - a) * fy
}

/// Slopes (east, north) on the colour grid as RG bytes
fn slopes(m: &MoonMap) -> Vec<u8> {
    let (w, h) = (m.w as usize, m.h as usize);
    let mut out = vec![128u8; w * h * 4];
    let Some((hw, hh, hv)) = &m.height else { return out };
    let (du, dv) = (1.0 / m.w as f32, 1.0 / m.h as f32);
    let (dlon, dlat) = (std::f32::consts::TAU * du, std::f32::consts::PI * dv);
    let enc = |s: f32| (127.5 + 127.5 * (SLOPE_K * s).clamp(-1.0, 1.0)).round() as u8;
    for j in 0..h {
        let v = (j as f32 + 0.5) * dv;
        let lat = (0.5 - v) * std::f32::consts::PI;
        let ce = MOON_RADIUS * lat.cos().max(0.05) * 2.0 * dlon; // near the poles a longitude step shrinks to nothing
        let cn = MOON_RADIUS * 2.0 * dlat;
        for i in 0..w {
            let u = (i as f32 + 0.5) * du;
            let f = |uu: f32, vv: f32| height_at(*hw, *hh, hv, uu, vv);
            let se = (f(u + du, v) - f(u - du, v)) / ce;
            let sn = (f(u, v - dv) - f(u, v + dv)) / cn;
            let k = (j * w + i) * 4;
            out[k] = enc(se);
            out[k + 1] = enc(sn);
            out[k + 3] = 255;
        }
    }
    out
}

/// Halves an RGBA8 image (box filter, odd edges repeat)
fn half(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            for c in 0..4 {
                let px = |xx: u32, yy: u32| src[((yy.min(h - 1) * w + xx.min(w - 1)) * 4 + c) as usize] as u32;
                let s = px(2 * x, 2 * y) + px(2 * x + 1, 2 * y) + px(2 * x, 2 * y + 1) + px(2 * x + 1, 2 * y + 1);
                out[((y * nw + x) * 4 + c) as usize] = ((s + 2) / 4) as u8;
            }
        }
    }
    (out, nw, nh)
}

/// Mean linear brightness of the colour map (the shader divides by it, so `NightSky::moon_color` sets the average colour)
fn mean_lin(c: &[u8]) -> f32 {
    let lin = |b: u8| { let x = b as f32 / 255.0; if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) } };
    let n = c.len() / 4;
    let s: f64 = c.chunks_exact(4).map(|p| (0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2])) as f64).sum();
    (s / n.max(1) as f64) as f32
}

/// Builds the two-layer texture array with mipmaps; returns its view and 1 / mean brightness (0 if the map is empty)
pub(crate) fn upload(device: &wgpu::Device, queue: &wgpu::Queue, m: Option<&MoonMap>) -> (wgpu::Texture, wgpu::TextureView, f32) {
    let (w, h, layers, scale) = match m {
        Some(m) if m.w > 0 && m.h > 0 && m.color.len() == (m.w * m.h * 4) as usize => (m.w, m.h, Some([m.color.clone(), slopes(m)]), 1.0 / mean_lin(&m.color).max(1e-4)),
        _ => (1, 1, None, 0.0),
    };
    let mips = 32 - w.max(h).leading_zeros();
    let tex = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("moon-map"), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 2 },
        mip_level_count: mips, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
    let layers = layers.unwrap_or([vec![255, 255, 255, 255], vec![128, 128, 128, 255]]);
    for (z, base) in layers.into_iter().enumerate() {
        let (mut img, mut lw, mut lh) = (base, w, h);
        for lvl in 0..mips {
            queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: lvl, origin: wgpu::Origin3d { x: 0, y: 0, z: z as u32 }, aspect: wgpu::TextureAspect::All },
                &img, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
                wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 });
            if lvl + 1 < mips { let (n, nw, nh) = half(&img, lw, lh); img = n; lw = nw; lh = nh; }
        }
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    (tex, view, scale)
}
