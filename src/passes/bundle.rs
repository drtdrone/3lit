//! Render bundles: record opaque and shadow draws once when the scene or parts change, and each frame rewrite only one indirect argument buffer.
//! Thousands of draws are not re-recorded each frame, which cuts CPU time and heap allocations (wgpu command lists) (large effect on PCs with weak CPUs).
//! Two argument entries per draw and LOD level: if all instances are visible, the part buffer as is; otherwise a range (first_instance) of the visible instance buffer (vis_buf).
//! Invisible entries get zero arguments (not drawn). Blended materials change distance order each frame, so they are not put in bundles.
//!
//! Measurement (2026-12-15, MacBook M6 macOS 27.2, wgpu 24 Metal, headless 1600x900, 300 steady frames): heap allocations drop, but CPU draw command time and fps get worse, so it is off by default.
//!   Field: allocations 143 -> 122, 0.76 -> 0.09 MB / frame, draw commands 0.39 -> 1.15 ms, 718 -> 537 fps
//!   Valley: allocations 121 -> 102, 0.41 -> 0.16 MB, draw commands 0.28 -> 0.91 ms, 547 -> 523 fps
//!   Reason: wgpu-hal re-expands bundles into Metal commands every frame, and bundles contain all draws and LOD levels including invisible ones (direct drawing never records culled draws).
//!   Windows (DX12, Vulkan) may differ; enable with NATIVE_BUNDLE=1 to compare.
use crate::render::{SceneGpu, P_CUT};

#[derive(Clone, Copy)]
struct Slot { di: u32, l: u8, k: u8, full: bool }

pub(crate) struct Bundles { pub scene: wgpu::RenderBundle, pub shadow: Vec<wgpu::RenderBundle>, buf: wgpu::Buffer, slots: Vec<Slot>, args: Vec<[u32; 5]> }

/// Inputs for building bundles: shared and per-material-kind pipelines, alpha-cut depth pre-pass, texture formats
pub(crate) struct Spec<'a> {
    pub pipes: &'a [Option<wgpu::RenderPipeline>], pub spec: &'a [wgpu::RenderPipeline], pub dpipes: &'a [Option<wgpu::RenderPipeline>], pub dspec: &'a [Option<wgpu::RenderPipeline>], pub sky: &'a wgpu::RenderPipeline, pub cut_pre: bool, pub scene_bg: &'a wgpu::BindGroup,
    pub color: wgpu::TextureFormat, pub depth: wgpu::TextureFormat, pub msaa: u32, pub shadow_pipe: &'a wgpu::RenderPipeline,
}

fn part<'a>(be: &mut wgpu::RenderBundleEncoder<'a>, sc: &'a SceneGpu, buf: &'a wgpu::Buffer, slots: &mut Vec<Slot>, di: usize, k: u8) {
    let d = &sc.draws[di];
    let p = &sc.parts[d.inst];
    be.set_bind_group(1, &d.mat.bg, &[]);
    be.set_vertex_buffer(0, d.vb.slice(..));
    for (l, (ib, ni)) in d.lods.iter().enumerate() {
        if *ni == 0 { continue; }
        be.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        for full in [true, false] {
            be.set_vertex_buffer(1, if full { p.buf.slice(..) } else { sc.vis_buf.slice(..) });
            be.draw_indexed_indirect(buf, (slots.len() * 20) as u64);
            slots.push(Slot { di: di as u32, l: l as u8, k, full });
        }
    }
}

impl Bundles {
    pub fn build(device: &wgpu::Device, sc: &SceneGpu, s: &Spec) -> Self {
        // Count entries first to allocate the buffer once: at most four per draw (alpha-cut depth pre-pass + main view + two shadow cascades)
        let n: usize = sc.draws.iter().map(|d| d.lods.iter().filter(|x| x.1 > 0).count() * 2).sum::<usize>() * 4;
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("indirect"), size: (n.max(1) * 20) as u64, usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut slots = Vec::with_capacity(n);
        let nopaque = sc.draws.partition_point(|d| d.pipe < crate::render::P_BLEND);
        let poff = if sc.outdoor { 0 } else { 6 };
        let mut be = device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor { label: Some("opaque"), color_formats: &[Some(s.color)],
            depth_stencil: Some(wgpu::RenderBundleDepthStencil { format: s.depth, depth_read_only: false, stencil_read_only: true }), sample_count: s.msaa, multiview: None });
        be.set_bind_group(0, &sc.frame_bg, &[]);
        be.set_bind_group(2, s.scene_bg, &[]);
        if sc.outdoor && !sc.draws.is_empty() { be.set_pipeline(s.sky); be.set_bind_group(1, &sc.draws[0].mat.bg, &[]); be.draw(0..3, 0..1); }
        let pre = sc.outdoor && s.cut_pre;
        let (mut cur, mut pre_done) = (usize::MAX, false);
        for di in 0..nopaque {
            let d = &sc.draws[di];
            if !d.show { continue; }
            if pre && d.pipe == P_CUT {
                if !pre_done {
                    be.set_pipeline(super::scene::base(s.pipes, 12));
                    for d2 in 0..nopaque { let x = &sc.draws[d2]; if x.pipe == P_CUT && x.show && !x.dith { part(&mut be, sc, &buf, &mut slots, d2, 0); } }
                    if let Some(p) = &s.dpipes[12] { be.set_pipeline(p); for d2 in 0..nopaque { let x = &sc.draws[d2]; if x.pipe == P_CUT && x.show && x.dith { part(&mut be, sc, &buf, &mut slots, d2, 0); } } }
                    cur = usize::MAX; pre_done = true;
                }
                let (id, dp) = if d.dith { (usize::MAX - 2, s.dpipes[13].as_ref()) } else { (usize::MAX - 1, None) };
                if cur != id { be.set_pipeline(dp.unwrap_or(super::scene::base(s.pipes, 13))); cur = id; }
                part(&mut be, sc, &buf, &mut slots, di, 0);
                continue;
            }
            let id = d.pso.map_or(d.pipe, |i| 100 + i) | if d.dith { 1 << 30 } else { 0 };
            if cur != id { be.set_pipeline(crate::passes::scene::pick(s.pipes, s.spec, s.dpipes, s.dspec, d, poff)); cur = id; }
            part(&mut be, sc, &buf, &mut slots, di, 0);
        }
        let scene = be.finish(&wgpu::RenderBundleDescriptor { label: Some("opaque") });
        let ncas = sc.shadow.as_ref().map_or(0, |s| if s.4 > 0.0 { 3 } else if s.3 > 0.0 { 2 } else { 1 });
        let shadow = (0..ncas).map(|c| {
            let mut be = device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor { label: Some("shadow"), color_formats: &[],
                depth_stencil: Some(wgpu::RenderBundleDepthStencil { format: s.depth, depth_read_only: false, stencil_read_only: true }), sample_count: 1, multiview: None });
            be.set_pipeline(s.shadow_pipe);
            be.set_bind_group(0, match c { 0 => &sc.shadow_bg, 1 => &sc.shadow_bg2, _ => &sc.shadow_bg3 }, &[]);
            for di in 0..sc.draws.len() { let d = &sc.draws[di]; if d.cast && !(d.ray && sc.parts[d.inst].rayed) { part(&mut be, sc, &buf, &mut slots, di, 1 + c as u8); } }
            be.finish(&wgpu::RenderBundleDescriptor { label: Some("shadow") })
        }).collect();
        let args = vec![[0u32; 5]; slots.len()];
        Bundles { scene, shadow, buf, slots, args }
    }
    /// Fill arguments from this frame's selected instances (vis) and upload in one go (no allocation)
    pub fn fill(&mut self, queue: &wgpu::Queue, sc: &SceneGpu) {
        for (a, s) in self.args.iter_mut().zip(&self.slots) {
            let d = &sc.draws[s.di as usize];
            let (off, n, full) = sc.parts[d.inst].vis[s.l as usize][s.k as usize];
            let ni = d.lods[s.l as usize].1;
            *a = if n > 0 && full == s.full { [ni, n, 0, 0, if full { 0 } else { off }] } else { [0; 5] };
        }
        if !self.args.is_empty() { queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&self.args)); }
    }
}
