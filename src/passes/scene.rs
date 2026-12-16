//! Scene pass: sky -> opaque (pipelines in material-kind order) -> alpha-cut materials (depth pre-pass -> equal depth only) -> grass and cloud composite -> blended and additive materials (far to near) -> GPU particles.
//! With scene copy (grab) on, the pass is split after the grass and cloud composite, color and depth are copied, then drawing continues:
//! blended materials (water refraction and thickness, heat haze) read the copy in group(2). With it off, a single pass is kept (depth is not stored out of tile memory).
use crate::render::{Draw, SceneGpu, P_CUT};

/// Pipelines and overlays used by the scene pass. pipes = shared (outdoor 0~5, indoor 6~11, alpha-cut depth pre-pass 12, equal depth 13), spec = per material kind
pub(crate) struct Res<'a> {
    pub pipes: &'a [wgpu::RenderPipeline],
    pub spec: &'a [wgpu::RenderPipeline],
    pub sky: &'a wgpu::RenderPipeline,
    pub grass: Option<&'a crate::grass::Grass>,
    pub clouds: Option<&'a crate::clouds::Clouds>,
    /// Alpha-cut material depth pre-pass (disable with NATIVE_NOPRE)
    pub cut_pre: bool,
    /// group(2): scene copy (color, depth). With copy off, a 1-pixel empty texture
    pub scene_bg: &'a wgpu::BindGroup,
    /// GPU particles, drawn after blended materials
    pub particles: Option<&'a crate::particles::Particles>,
}

/// Scene copy: drawn target (single-sample color, depth) -> copy
pub(crate) struct Grab<'a> { pub color: &'a wgpu::Texture, pub depth: &'a wgpu::Texture, pub color_copy: &'a wgpu::Texture, pub depth_copy: &'a wgpu::Texture }

/// color = (target, resolve target, store op): with MSAA, resolve the multisample target into a single-sample target. grab disables MSAA (blocked at creation)
pub(crate) fn record(enc: &mut wgpu::CommandEncoder, sc: &mut SceneGpu, r: &Res, color: (&wgpu::TextureView, Option<&wgpu::TextureView>, wgpu::StoreOp), depth: &wgpu::TextureView, clear: [f64; 3], ts: Option<wgpu::RenderPassTimestampWrites>, grab: Option<Grab>) {
    let (cv, rv, st) = color;
    let begin = |enc: &mut wgpu::CommandEncoder, first: bool, ts: Option<wgpu::RenderPassTimestampWrites>| {
        let cl = if first { wgpu::LoadOp::Clear(wgpu::Color { r: clear[0], g: clear[1], b: clear[2], a: 1.0 }) } else { wgpu::LoadOp::Load };
        let dl = if first { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load };
        let ds = if first && grab.is_some() { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
        enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None,
            label: Some(if first { "scene" } else { "scene-after-grab" }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: cv, resolve_target: rv, ops: wgpu::Operations { load: cl, store: st } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: dl, store: ds }), stencil_ops: None }),
            timestamp_writes: ts, occlusion_query_set: None,
        }).forget_lifetime()
    };
    // Timing must span from the first pass start to the last pass end, so when split, write only the start in the first pass and only the end in the second
    let (ts_a, ts_b) = match (ts, grab.is_some()) {
        (Some(t), true) => (Some(wgpu::RenderPassTimestampWrites { query_set: t.query_set, beginning_of_pass_write_index: t.beginning_of_pass_write_index, end_of_pass_write_index: None }),
                            Some(wgpu::RenderPassTimestampWrites { query_set: t.query_set, beginning_of_pass_write_index: None, end_of_pass_write_index: t.end_of_pass_write_index })),
        (t, _) => (t, None),
    };
    let mut rp = begin(enc, true, ts_a);
    rp.set_bind_group(0, &sc.frame_bg, &[]);
    rp.set_bind_group(2, r.scene_bg, &[]);
    let bundled = sc.bundles.is_some();
    if !bundled && sc.outdoor && !sc.draws.is_empty() { rp.set_pipeline(r.sky); rp.set_bind_group(1, &sc.draws[0].mat, &[]); rp.draw(0..3, 0..1); } // The sky uses no material, but the layout is shared, so one group is bound
    let poff = if sc.outdoor { 0 } else { 6 };
    let mut cur = usize::MAX;
    {
        let (parts, draws) = (&sc.parts, &sc.draws);
        sc.blend_order.sort_unstable_by(|&a, &b| parts[draws[b].inst].far.total_cmp(&parts[draws[a].inst].far).then(a.cmp(&b))); // A stable sort allocates a buffer, so the order is fixed by index
    }
    let nopaque = sc.draws.len() - sc.blend_order.len();
    let draw_one = |rp: &mut wgpu::RenderPass, d: &Draw| super::draw_part(rp, &sc.parts, &sc.vis_buf, d, 0);
    let visible = |d: &Draw| d.show && !sc.parts[d.inst].vis.iter().all(|v| v[0].1 == 0);
    // Alpha-cut materials: outdoors, draw a depth pre-pass once, then shade only pixels with equal depth (disable with NATIVE_NOPRE)
    let pre = sc.outdoor && r.cut_pre;
    let mut pre_done = false;
    let mut draw = |rp: &mut wgpu::RenderPass, di: usize, cur: &mut usize| {
        let d = &sc.draws[di];
        if !visible(d) { return; }
        if pre && d.pipe == P_CUT {
            if !pre_done {
                rp.set_pipeline(&r.pipes[12]);
                for d2 in sc.draws.iter().filter(|d2| d2.pipe == P_CUT && visible(d2)) { draw_one(rp, d2); }
                rp.set_pipeline(&r.pipes[13]); *cur = usize::MAX - 1; pre_done = true;
            }
            draw_one(rp, d);
            return;
        }
        let id = d.pso.map_or(d.pipe, |i| 100 + i);
        if *cur != id { rp.set_pipeline(match d.pso { Some(i) => &r.spec[i], None => &r.pipes[d.pipe + poff] }); *cur = id; }
        draw_one(rp, d);
    };
    // With render bundles, sky and opaque in one go (passes/bundle.rs, arguments filled each frame). Pass state is empty after executing bundles, so rebind below
    if let Some(b) = &sc.bundles { rp.execute_bundles(std::iter::once(&b.scene)); } else { for di in 0..nopaque { draw(&mut rp, di, &mut cur); } }
    // Cloud composite: after opaque, before translucent 
    if let Some(g) = r.grass { g.draw(&mut rp); cur = usize::MAX; }
    if let Some(cl) = r.clouds { cl.composite(&mut rp); cur = usize::MAX; }
    rp.set_bind_group(0, &sc.frame_bg, &[]);
    rp.set_bind_group(2, r.scene_bg, &[]);
    if let Some(g) = &grab {
        drop(rp);
        let ext = g.color.size();
        enc.copy_texture_to_texture(g.color.as_image_copy(), g.color_copy.as_image_copy(), ext);
        enc.copy_texture_to_texture(g.depth.as_image_copy(), g.depth_copy.as_image_copy(), ext);
        rp = begin(enc, false, ts_b);
        rp.set_bind_group(0, &sc.frame_bg, &[]);
        rp.set_bind_group(2, r.scene_bg, &[]);
        cur = usize::MAX;
    }
    for i in 0..sc.blend_order.len() { let di = sc.blend_order[i]; draw(&mut rp, di, &mut cur); }
    if let Some(p) = r.particles { p.draw(&mut rp, r.scene_bg); }
}
