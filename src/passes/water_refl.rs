//! Half-resolution planar water reflection pass (`Renderer::set_water_reflection`).
//! Renders the scene (sky, opaque, alpha-cut) from a camera mirrored across `z = plane_z`
//! into a single half-resolution target, throttled to every 2nd frame unless the camera moves
//! or rotates significantly. Because `look_to_rh(eye_m, fwd_m, +Z)` preserves right-handedness,
//! front-face winding and back-face culling stay intact without extra pipelines.
use crate::render::{FrameU, SceneGpu, View, DEPTH, P_BLEND};
use glam::{Mat4, Vec3};

/// Half-res planar reflection target, mirrored frame uniform buffer, and throttle state.
pub(crate) struct WaterRefl {
    pub(crate) tex: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    ms: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    pub(crate) size: (u32, u32),
    pub(crate) frame_buf: wgpu::Buffer,
    pub(crate) frame_bg: Option<wgpu::BindGroup>,
    last_eye: Vec3,
    last_fwd: Vec3,
    last_z: f32,
    last_frame: u64,
    dirty: bool,
}

impl WaterRefl {
    pub(crate) fn new(device: &wgpu::Device, fmt: wgpu::TextureFormat, msaa: u32, rsize: (u32, u32)) -> Self {
        let size = ((rsize.0 + 1) / 2, (rsize.1 + 1) / 2);
        let (tex, view, ms, depth) = Self::alloc(device, fmt, msaa, size);
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water-refl-frame"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            tex,
            view,
            ms,
            depth,
            size,
            frame_buf,
            frame_bg: None,
            last_eye: Vec3::ZERO,
            last_fwd: Vec3::X,
            last_z: 0.0,
            last_frame: u64::MAX,
            dirty: true,
        }
    }

    fn alloc(
        device: &wgpu::Device,
        fmt: wgpu::TextureFormat,
        msaa: u32,
        size: (u32, u32),
    ) -> (wgpu::Texture, wgpu::TextureView, Option<wgpu::TextureView>, wgpu::TextureView) {
        let ext = wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-refl"),
            size: ext,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        let mk = |format, label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: ext,
                mip_level_count: 1,
                sample_count: msaa,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }).create_view(&Default::default())
        };
        let ms = (msaa > 1).then(|| mk(fmt, "water-refl-ms"));
        let depth = mk(DEPTH, "water-refl-depth");
        (tex, view, ms, depth)
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, fmt: wgpu::TextureFormat, msaa: u32, rsize: (u32, u32)) {
        let size = ((rsize.0 + 1) / 2, (rsize.1 + 1) / 2);
        if self.size == size && self.ms.is_some() == (msaa > 1) {
            return;
        }
        let (tex, view, ms, depth) = Self::alloc(device, fmt, msaa, size);
        self.tex = tex;
        self.view = view;
        self.ms = ms;
        self.depth = depth;
        self.size = size;
        self.dirty = true;
    }

    pub(crate) fn invalidate(&mut self) {
        self.dirty = true;
    }
}

/// Record the half-res planar reflection pass when needed (every 2 frames or on camera motion).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    enc: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    sc: &SceneGpu,
    wr: &mut WaterRefl,
    r: &super::probes::Res,
    dummy_scene_bg: &wgpu::BindGroup,
    v: &View,
    rsize: (u32, u32),
    plane_z: f32,
    frame_n: u64,
) {
    let Some(frame_bg) = &wr.frame_bg else { return };
    // Only reflect when the camera is above the water plane.
    if v.eye.z <= plane_z + 0.05 {
        return;
    }
    let moved = v.eye.distance_squared(wr.last_eye) > 0.0625 || v.fwd.dot(wr.last_fwd) < 0.999 || (plane_z - wr.last_z).abs() > 1e-3;
    let due = wr.dirty || moved || wr.last_frame == u64::MAX || frame_n.wrapping_sub(wr.last_frame) >= 2;
    if !due {
        return;
    }
    wr.last_eye = v.eye;
    wr.last_fwd = v.fwd;
    wr.last_z = plane_z;
    wr.last_frame = frame_n;
    wr.dirty = false;

    let eye_m = Vec3::new(v.eye.x, v.eye.y, 2.0 * plane_z - v.eye.z);
    let fwd_m = Vec3::new(v.fwd.x, v.fwd.y, -v.fwd.z);
    let aspect = rsize.0.max(1) as f32 / rsize.1.max(1) as f32;
    let vp = Mat4::perspective_infinite_reverse_rh(v.fov_y, aspect, 0.1) * Mat4::look_to_rh(eye_m, fwd_m, Vec3::Z);

    let mut f = sc.frame_u;
    f.view_proj = vp.to_cols_array_2d();
    f.inv_vp = (vp.as_dmat4() * glam::DMat4::from_translation(eye_m.as_dvec3())).inverse().as_mat4().to_cols_array_2d();
    f.cam = [eye_m.x, eye_m.y, eye_m.z, 1.0];
    f.cam_fwd = [fwd_m.x, fwd_m.y, fwd_m.z, 0.0];
    f.nlight[0] = f.nlight[0].min(24.0);
    f.hist = [0.0; 4]; // the scene copy is not bound here
    f.nlight[3] = 0.0; // clusters belong to the main camera; iterate capped brightest lights
    f.probe = [0.0, 0.0, 1.0, plane_z]; // signal planar reflection pass (skip probe reads, impostors & LOD cross-fade dither)
    queue.write_buffer(&wr.frame_buf, 0, bytemuck::bytes_of(&f));

    let poff = if sc.outdoor { 0 } else { 6 };
    let (cv, rv) = match &wr.ms { Some(m) => (m, Some(&wr.view)), None => (&wr.view, None) };
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        multiview_mask: None,
        label: Some("water-refl"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            depth_slice: None,
            view: cv,
            resolve_target: rv,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color { r: r.clear[0], g: r.clear[1], b: r.clear[2], a: 1.0 }),
                store: if rv.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &wr.depth,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    rp.set_bind_group(0, frame_bg, &[]);
    rp.set_bind_group(2, dummy_scene_bg, &[]);
    if sc.outdoor && !sc.draws.is_empty() {
        rp.set_pipeline(r.sky);
        rp.set_bind_group(1, &sc.draws[0].mat, &[]);
        rp.draw(0..3, 0..1);
    }
    for d in sc.draws.iter().filter(|d| d.pipe < P_BLEND && d.show && !d.disp) {
        let part = &sc.parts[d.inst];
        let n = part.data.len() as u32;
        if n == 0 || part.gen == 0 {
            continue;
        }
        let Some((ib, ni)) = d.lods.last() else { continue };
        if *ni == 0 {
            continue;
        }
        rp.set_pipeline(super::scene::pick(r.pipes, r.spec, r.dpipes, r.dspec, d, poff));
        rp.set_bind_group(1, &d.mat, &[]);
        rp.set_vertex_buffer(0, d.vb.slice(..));
        rp.set_vertex_buffer(1, part.buf.slice(..));
        rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..*ni, 0, 0..n);
    }
}
