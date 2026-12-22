//! Scene pass: sky -> opaque (pipelines in material-kind order) -> alpha-cut materials (depth pre-pass -> equal depth only) -> grass and cloud composite -> light pools (from above the clouds: composite after what is below them) -> blended and additive materials (far to near) -> GPU particles.
//! With scene copy (grab) on, the pass is split after the grass and cloud composite, color and depth are copied, then drawing continues:
//! blended materials (water refraction and thickness, heat haze) read the copy in group(2). With it off, a single pass is kept (depth is not stored out of tile memory).
use crate::lightpoints::Side;
use crate::render::{Draw, SceneGpu, P_BLEND, P_CUT};

/// Pipelines and overlays used by the scene pass. pipes = shared (outdoor 0~5, indoor 6~11, alpha-cut depth pre-pass 12, equal depth 13), spec = per material kind
pub(crate) struct Res<'a> {
    pub pipes: &'a [Option<wgpu::RenderPipeline>],
    pub spec: &'a [wgpu::RenderPipeline],
    /// Dithered variants of pipes and spec (None until a group fade first needs them)
    pub dpipes: &'a [Option<wgpu::RenderPipeline>], pub dspec: &'a [Option<wgpu::RenderPipeline>],
    /// Display-space blending: variants ([blend, add] outdoor, then indoor) and the non-sRGB views (colour, resolve) of the scene images
    pub disp_pipes: &'a [Option<wgpu::RenderPipeline>; 4], pub disp_target: Option<(&'a wgpu::TextureView, Option<&'a wgpu::TextureView>)>,
    pub sky: &'a wgpu::RenderPipeline,
    pub grass: Option<&'a crate::grass::Grass>,
    pub clouds: Option<&'a crate::clouds::Clouds>,
    /// Alpha-cut material depth pre-pass (disable with NATIVE_NOPRE)
    pub cut_pre: bool,
    /// Sort opaque draws front-to-back by distance to maximize Early-Z rejection
    pub front_to_back: bool,
    /// group(2): scene copy (color, depth). With copy off, a 1-pixel empty texture
    pub scene_bg: &'a wgpu::BindGroup,
    /// GPU particles, drawn after blended materials
    pub particles: Option<&'a crate::particles::Particles>,
    /// Light points, drawn after particles
    pub points: Option<&'a crate::lightpoints::LightPoints>,
    /// Light pools and the glow channel gains (batches on a channel at 0 are skipped), drawn after grass and clouds
    pub pools: Option<(&'a crate::lightpools::LightPools, &'a [[f32; 4]; 4])>,
    /// When true, half-res mist particles are skipped here and rendered in the half-res bilateral upsample pass
    pub half_res_mist: bool,
}

/// Pipeline for a draw: its dithered variant while a group fade asks for one, else the shared or per-kind pipeline
/// Shared pipeline `k`; built by the renderer before any draw that uses it is uploaded (`Renderer::ensure_base`)
pub(crate) fn base(pipes: &[Option<wgpu::RenderPipeline>], k: usize) -> &wgpu::RenderPipeline { pipes[k].as_ref().expect("shared pipeline built before upload") }
pub(crate) fn pick<'a>(pipes: &'a [Option<wgpu::RenderPipeline>], spec: &'a [wgpu::RenderPipeline], dpipes: &'a [Option<wgpu::RenderPipeline>], dspec: &'a [Option<wgpu::RenderPipeline>], d: &Draw, poff: usize) -> &'a wgpu::RenderPipeline {
    let dv = if d.dith { match d.pso { Some(i) => dspec.get(i).and_then(|p| p.as_ref()), None => dpipes[d.pipe + poff].as_ref() } } else { None };
    dv.unwrap_or(match d.pso { Some(i) => &spec[i], None => base(pipes, d.pipe + poff) })
}

/// Scene copy: drawn target (single-sample resolved color, depth) -> copy (supports MSAA via depth resolve pass)
pub(crate) struct Grab<'a> {
    pub color: &'a wgpu::Texture,
    pub depth: &'a wgpu::Texture,
    pub color_copy: &'a wgpu::Texture,
    pub depth_copy: &'a wgpu::Texture,
    pub msaa_resolve: Option<(&'a crate::passes::post::PostPass, &'a wgpu::BindGroup, &'a wgpu::TextureView)>,
    pub half_copy: Option<(&'a crate::passes::post::PostPass, &'a wgpu::BindGroup, &'a wgpu::TextureView, &'a wgpu::TextureView)>,
}

/// color = (target, resolve target, store op): with MSAA, resolve the multisample target into a single-sample target
pub(crate) fn record(enc: &mut wgpu::CommandEncoder, sc: &mut SceneGpu, r: &Res, color: (&wgpu::TextureView, Option<&wgpu::TextureView>, wgpu::StoreOp), depth: &wgpu::TextureView, clear: [f64; 3], ts: Option<wgpu::RenderPassTimestampWrites>, grab: Option<Grab>) {
    let (cv, rv, st) = color;
    // A display pass follows: keep colour and depth for it
    let disp = r.disp_target.is_some() && !sc.disp_order.is_empty();
    let st = if disp { wgpu::StoreOp::Store } else { st };
    let begin = |enc: &mut wgpu::CommandEncoder, first: bool, ts: Option<wgpu::RenderPassTimestampWrites>| {
        let cl = if first { wgpu::LoadOp::Clear(wgpu::Color { r: clear[0], g: clear[1], b: clear[2], a: 1.0 }) } else { wgpu::LoadOp::Load };
        let dl = if first { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load };
        let cs = if first && grab.is_some() { wgpu::StoreOp::Store } else { st };
        let ds = if (first && grab.is_some()) || disp || r.half_res_mist { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
        enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None,
            label: Some(if first { "scene" } else { "scene-after-grab" }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: cv, resolve_target: rv, ops: wgpu::Operations { load: cl, store: cs } })],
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
    if !bundled && sc.outdoor && !sc.draws.is_empty() { rp.set_pipeline(r.sky); rp.set_bind_group(1, &sc.draws[0].mat.bg, &[]); rp.draw(0..3, 0..1); } // The sky uses no material, but the layout is shared, so one group is bound
    let poff = if sc.outdoor { 0 } else { 6 };
    let mut cur = usize::MAX;
    {
        let (parts, draws) = (&sc.parts, &sc.draws);
        if r.front_to_back {
            // Near to far in bands (each twice as far as the last), and by pipeline and material inside a band: exact distance order would
            // switch material on almost every draw. far is a squared distance >= 0, so its float exponent / 2 is the band and its bits sort by size
            sc.opaque_order.sort_unstable_by_key(|&i| { let d = &draws[i]; let f = parts[d.inst].far.to_bits(); (f >> 24, d.pipe, d.pso, d.dith, d.mat.id, f, i) });
        }
        sc.blend_order.sort_unstable_by(|&a, &b| parts[draws[b].inst].sea.cmp(&parts[draws[a].inst].sea).then(parts[draws[b].inst].far.total_cmp(&parts[draws[a].inst].far)).then(a.cmp(&b))); // A stable sort allocates a buffer, so the order is fixed by index
        sc.disp_order.sort_unstable_by(|&a, &b| parts[draws[b].inst].far.total_cmp(&parts[draws[a].inst].far).then(a.cmp(&b)));
    }
    // Draws are sorted by pipeline kind, so opaque kinds come first
    let nopaque = sc.draws.partition_point(|d| d.pipe < P_BLEND);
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
                rp.set_pipeline(base(r.pipes, 12));
                for d2 in sc.draws.iter().filter(|d2| d2.pipe == P_CUT && !d2.dith && visible(d2)) { draw_one(rp, d2); }
                if let Some(p) = &r.dpipes[12] { rp.set_pipeline(p); for d2 in sc.draws.iter().filter(|d2| d2.pipe == P_CUT && d2.dith && visible(d2)) { draw_one(rp, d2); } }
                *cur = usize::MAX; pre_done = true;
            }
            let (id, dp) = if d.dith { (usize::MAX - 2, r.dpipes[13].as_ref()) } else { (usize::MAX - 1, None) };
            if *cur != id { rp.set_pipeline(dp.unwrap_or(base(r.pipes, 13))); *cur = id; }
            draw_one(rp, d);
            return;
        }
        let id = d.pso.map_or(d.pipe, |i| 100 + i) | if d.dith { 1 << 30 } else { 0 };
        if *cur != id { rp.set_pipeline(pick(r.pipes, r.spec, r.dpipes, r.dspec, d, poff)); *cur = id; }
        draw_one(rp, d);
    };
    // With render bundles, sky and opaque in one go (passes/bundle.rs, arguments filled each frame). Pass state is empty after executing bundles, so rebind below
    if let Some(b) = &sc.bundles {
        rp.execute_bundles(std::iter::once(&b.scene));
    } else if r.front_to_back {
        for i in 0..sc.opaque_order.len() { draw(&mut rp, sc.opaque_order[i], &mut cur); }
        for di in 0..nopaque {
            if sc.draws[di].pipe == P_CUT { draw(&mut rp, di, &mut cur); }
        }
    } else {
        for di in 0..nopaque { draw(&mut rp, di, &mut cur); }
    }
    // Cloud composite: after opaque, before translucent. From above the cloud base the clouds lie in front of what is below it, so light
    // pools and translucent parts down there (water) come first; the scene copy then has no clouds in it
    let over = r.clouds.is_some() && sc.frame_u.cam[2] > crate::clouds::Clouds::BASE;
    if let Some(g) = r.grass { g.draw(&mut rp); cur = usize::MAX; }
    if let (Some(cl), false) = (r.clouds, over) { cl.composite(&mut rp); cur = usize::MAX; }
    rp.set_bind_group(0, &sc.frame_bg, &[]);
    if let Some((p, glow)) = r.pools { p.draw(&mut rp, glow); cur = usize::MAX; }
    rp.set_bind_group(2, r.scene_bg, &[]);
    if let Some(g) = &grab {
        drop(rp);
        if let Some((post, bg, dc, dd)) = g.half_copy {
            post.half_copy(enc, bg, dc, dd);
        } else {
            let ext = g.color.size();
            enc.copy_texture_to_texture(g.color.as_image_copy(), g.color_copy.as_image_copy(), ext);
            if let Some((post, bg, dst)) = g.msaa_resolve {
                post.resolve_depth(enc, bg, dst);
            } else {
                enc.copy_texture_to_texture(g.depth.as_image_copy(), g.depth_copy.as_image_copy(), ext);
            }
        }
        rp = begin(enc, false, ts_b);
        rp.set_bind_group(0, &sc.frame_bg, &[]);
        rp.set_bind_group(2, r.scene_bg, &[]);
        cur = usize::MAX;
    }
    if let (Some(cl), true) = (r.clouds, over) {
        let low = |di: usize| sc.parts[sc.draws[di].inst].below(crate::clouds::Clouds::BASE);
        for &di in &sc.blend_order { if low(di) { draw(&mut rp, di, &mut cur); } }
        // half-resolution mist too: far below, it covers few pixels
        if let Some(p) = r.particles { p.draw_filtered(&mut rp, r.scene_bg, None, Side::Low); }
        if let Some(p) = r.points { rp.set_bind_group(0, &sc.frame_bg, &[]); p.draw(&mut rp, Side::Low); }
        cl.composite(&mut rp); cur = usize::MAX;
        rp.set_bind_group(0, &sc.frame_bg, &[]);
        rp.set_bind_group(2, r.scene_bg, &[]);
        for &di in &sc.blend_order { if !low(di) { draw(&mut rp, di, &mut cur); } }
    } else {
        for &di in &sc.blend_order { draw(&mut rp, di, &mut cur); }
    }
    let side = if over { Side::High } else { Side::All };
    if let Some(p) = r.particles { p.draw_filtered(&mut rp, r.scene_bg, if r.half_res_mist { Some(false) } else { None }, side); }
    if let Some(p) = r.points { rp.set_bind_group(0, &sc.frame_bg, &[]); p.draw(&mut rp, side); }
    // Display pass: same images through non-sRGB views, so blending works on the stored display values (as WebGL does)
    if let (true, Some((cu, ru))) = (disp, r.disp_target) {
        drop(rp);
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("display-blend"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: cu, resolve_target: ru, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: if ru.is_some() { color.2 } else { wgpu::StoreOp::Store } } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }), stencil_ops: None }),
            timestamp_writes: None, occlusion_query_set: None });
        rp.set_bind_group(0, &sc.frame_bg, &[]);
        rp.set_bind_group(2, r.scene_bg, &[]);
        let ioff = if sc.outdoor { 0 } else { 2 };
        let mut cur = usize::MAX;
        for &di in &sc.disp_order {
            let d = &sc.draws[di];
            if !visible(d) { continue; }
            let k = d.pipe - P_BLEND + ioff;
            let Some(p) = &r.disp_pipes[k] else { continue };
            if cur != k { rp.set_pipeline(p); cur = k; }
            draw_one(&mut rp, d);
        }
    }
}
