//! Post-processing & MSAA depth resolve passes:
//! - MSAA 4x depth resolve (so `set_scene_copy(true)` works with MSAA enabled)
//! - HDR bloom (quarter-res bright extract + separable Gaussian blur)
//! - Tone mapping (None, Reinhard, ACES, AgX) + optional FXAA
use crate::options::{Post, ToneMap};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostU {
    p0: [f32; 4], // (exposure, bloom, threshold, tone_map)
    p1: [f32; 4], // (fxaa, inv_w, inv_h, blur_dx)
    p2: [f32; 4], // (blur_dy, 0, 0, 0)
}

/// Quarter-resolution bloom ping-pong textures (created lazily when bloom > 0 or resized).
struct BloomTex {
    size: (u32, u32),
    a: wgpu::TextureView,
    b: wgpu::TextureView,
    bg_h: wgpu::BindGroup,
    bg_v: wgpu::BindGroup,
}

/// Full-resolution intermediate texture for FXAA (holds bloom-composited, tone-mapped output).
struct FxaaTex {
    size: (u32, u32),
    view: wgpu::TextureView,
    bg: wgpu::BindGroup,
}

pub(crate) struct PostPass {
    /// MSAA depth resolve pipeline & layout
    depth_resolve_pipe: wgpu::RenderPipeline,
    depth_resolve_bgl: wgpu::BindGroupLayout,
    /// Single-pass half-resolution scene copy downsample (color + reverse-Z max depth)
    half_copy_bgl: wgpu::BindGroupLayout,
    half_copy_pipe: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    half_copy_shader: wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
    /// Bloom, composite, and standalone FXAA pipelines
    out_format: wgpu::TextureFormat,
    bloom_format: wgpu::TextureFormat,
    bgl: wgpu::BindGroupLayout,
    extract_pipe: wgpu::RenderPipeline,
    blur_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,
    fxaa_pipe: wgpu::RenderPipeline,
    /// Uniform buffers: [extract, blur_h, blur_v, composite]
    u_extract: wgpu::Buffer,
    u_blur_h: wgpu::Buffer,
    u_blur_v: wgpu::Buffer,
    u_comp: wgpu::Buffer,
    black: wgpu::TextureView,
    bloom: Option<BloomTex>,
    fxaa: Option<FxaaTex>,
    /// Cached per-target bind groups (invalidated on retarget -> zero allocations per frame)
    bg_ext: Option<wgpu::BindGroup>,
    bg_comp: Option<(bool, wgpu::BindGroup)>,
}

impl PostPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, out_format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });
        let depth_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("msaa-depth-resolve"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: true,
                },
                count: None,
            }],
        });
        let dr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msaa-depth-resolve"),
            bind_group_layouts: &[Some(&depth_resolve_bgl)],
            immediate_size: 0,
        });
        let depth_resolve_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("msaa-depth-resolve"),
            layout: Some(&dr_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_depth_resolve"), compilation_options: Default::default(), targets: &[] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let fv = wgpu::ShaderStages::FRAGMENT;
        let tex_e = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: fv,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                tex_e(0),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: fv, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                tex_e(2),
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: fv, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mk = |label, entry, fmt| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let bloom_format = if device.features().contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let extract_pipe = mk("bloom-extract", "fs_bloom_extract", bloom_format);
        let blur_pipe = mk("bloom-blur", "fs_bloom_blur", bloom_format);
        let comp_pipe = mk("post-composite", "fs_composite", out_format);
        let fxaa_pipe = mk("post-fxaa", "fs_fxaa", out_format);

        let mk_ubo = |label| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of::<PostU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let black_tex = device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("post-black"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &black_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &[0u8, 0, 0, 255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let half_copy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("half-copy"),
            entries: &[
                tex_e(0),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: fv, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fv,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        Self {
            depth_resolve_pipe,
            depth_resolve_bgl,
            half_copy_bgl,
            half_copy_pipe: None,
            half_copy_shader: shader,
            depth_format,
            out_format,
            bloom_format,
            bgl,
            extract_pipe,
            blur_pipe,
            comp_pipe,
            fxaa_pipe,
            u_extract: mk_ubo("post-u-extract"),
            u_blur_h: mk_ubo("post-u-blur-h"),
            u_blur_v: mk_ubo("post-u-blur-v"),
            u_comp: mk_ubo("post-u-comp"),
            black: black_tex.create_view(&Default::default()),
            bloom: None,
            fxaa: None,
            bg_ext: None,
            bg_comp: None,
        }
    }

    pub fn make_depth_resolve_bg(&self, device: &wgpu::Device, ms_depth: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("msaa-depth-resolve"),
            layout: &self.depth_resolve_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ms_depth) }],
        })
    }

    /// Resolve a 4x MSAA depth texture into a single-sample depth texture (`dst`).
    pub fn resolve_depth(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, dst: &wgpu::TextureView) {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("msaa-depth-resolve"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: dst,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_pipeline(&self.depth_resolve_pipe);
        rp.set_bind_group(0, bg, &[]);
        rp.draw(0..3, 0..1);
    }

    pub fn make_half_copy_bg(&self, device: &wgpu::Device, src_col: &wgpu::TextureView, smp: &wgpu::Sampler, src_dep: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("half-copy"),
            layout: &self.half_copy_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_col) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src_dep) },
            ],
        })
    }

    pub fn ensure_half_copy(&mut self, device: &wgpu::Device, col_format: wgpu::TextureFormat) {
        if self.half_copy_pipe.as_ref().is_some_and(|(f, _)| *f == col_format) { return; }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("half-copy"),
            bind_group_layouts: &[Some(&self.half_copy_bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("half-copy"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &self.half_copy_shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &self.half_copy_shader,
                entry_point: Some("fs_half_copy"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: col_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: self.depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        self.half_copy_pipe = Some((col_format, pipe));
    }

    /// Downsample color and depth simultaneously into half-resolution targets (`dst_col`, `dst_dep`).
    pub fn half_copy(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, dst_col: &wgpu::TextureView, dst_dep: &wgpu::TextureView) {
        let Some((_, pipe)) = self.half_copy_pipe.as_ref() else { return };
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("scene-half-copy"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                depth_slice: None,
                view: dst_col,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: dst_dep,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Invalidate cached bind groups referencing the scene offscreen target (call on `Renderer::retarget`).
    pub fn invalidate_bgs(&mut self) {
        self.bg_ext = None;
        self.bg_comp = None;
    }

    fn ensure_fxaa(&mut self, device: &wgpu::Device, smp: &wgpu::Sampler, rsize: (u32, u32)) {
        if self.fxaa.as_ref().is_some_and(|f| f.size == rsize) { return; }
        let view = device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("post-fxaa-src"),
            size: wgpu::Extent3d { width: rsize.0.max(1), height: rsize.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }).create_view(&Default::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-fxaa"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.black) },
                wgpu::BindGroupEntry { binding: 3, resource: self.u_comp.as_entire_binding() },
            ],
        });
        self.fxaa = Some(FxaaTex { size: rsize, view, bg });
    }

    fn ensure_bloom(&mut self, device: &wgpu::Device, smp: &wgpu::Sampler, rsize: (u32, u32)) {
        let bw = (rsize.0 / 4).max(1);
        let bh = (rsize.1 / 4).max(1);
        if self.bloom.as_ref().is_some_and(|b| b.size == (bw, bh)) { return; }
        self.bg_comp = None;
        let mk_tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                texture_binding_view_dimension: None,
                label: Some(label),
                size: wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.bloom_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }).create_view(&Default::default())
        };
        let a = mk_tex("bloom-a");
        let b = mk_tex("bloom-b");
        let mk_bg = |src: &wgpu::TextureView, ubo: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.black) },
                    wgpu::BindGroupEntry { binding: 3, resource: ubo.as_entire_binding() },
                ],
            })
        };
        let bg_h = mk_bg(&a, &self.u_blur_h);
        let bg_v = mk_bg(&b, &self.u_blur_v);
        self.bloom = Some(BloomTex { size: (bw, bh), a, b, bg_h, bg_v });
    }

    /// Uniform buffer and bind group for `composite_into` (live screens: source image with no bloom)
    pub(crate) fn comp_buffer(device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some("screen-comp"), size: std::mem::size_of::<PostU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    pub(crate) fn comp_bind(&self, device: &wgpu::Device, src: &wgpu::TextureView, smp: &wgpu::Sampler, u: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("screen-comp"), layout: &self.bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.black) },
            wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
        ] })
    }
    /// Exposure and tone mapping of `post` (no bloom, no FXAA) from the image bound in `bg` into `dst` (output format):
    /// live screens drawn by a second camera look like the main view without needing its size-bound bloom and FXAA images
    pub(crate) fn composite_into(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, u: &wgpu::Buffer, dst: &wgpu::TextureView, post: Post) {
        let tm = match post.tone_map { ToneMap::None => 0.0, ToneMap::Reinhard => 1.0, ToneMap::Aces => 2.0, ToneMap::Agx => 3.0 };
        queue.write_buffer(u, 0, bytemuck::bytes_of(&PostU { p0: [post.exposure, 0.0, post.bloom_threshold, tm], p1: [0.0; 4], p2: [0.0; 4] }));
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("screen-comp"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: dst, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None });
        rp.set_pipeline(&self.comp_pipe);
        rp.set_bind_group(0, bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Run optional HDR bloom + exposure + tone mapping + standalone FXAA from `src` into `dst`.
    /// Bind groups are cached across frames (zero allocations per frame).
    #[allow(clippy::too_many_arguments)]
    pub fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
                  src: &wgpu::TextureView, dst: &wgpu::TextureView, smp: &wgpu::Sampler,
                  rsize: (u32, u32), post: Post, ts: Option<wgpu::RenderPassTimestampWrites>) {
        let tm = match post.tone_map { ToneMap::None => 0.0, ToneMap::Reinhard => 1.0, ToneMap::Aces => 2.0, ToneMap::Agx => 3.0 };
        let use_bloom = post.bloom > 0.0;
        fn run_pass(enc: &mut wgpu::CommandEncoder, label: &str, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, out: &wgpu::TextureView, tsw: Option<wgpu::RenderPassTimestampWrites>) {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    depth_slice: None,
                    view: out,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: tsw,
                occlusion_query_set: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if use_bloom {
            self.ensure_bloom(device, smp, rsize);
            if self.bg_ext.is_none() {
                self.bg_ext = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bloom-extract"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.black) },
                        wgpu::BindGroupEntry { binding: 3, resource: self.u_extract.as_entire_binding() },
                    ],
                }));
            }
            let b = self.bloom.as_ref().unwrap();
            let (inv_bw, inv_bh) = (1.0 / b.size.0 as f32, 1.0 / b.size.1 as f32);
            let ue = PostU { p0: [post.exposure, post.bloom, post.bloom_threshold, tm], p1: [0.0, inv_bw, inv_bh, 0.0], p2: [0.0; 4] };
            let uh = PostU { p0: ue.p0, p1: [0.0, inv_bw, inv_bh, 1.0], p2: [0.0; 4] };
            let uv = PostU { p0: ue.p0, p1: [0.0, inv_bw, inv_bh, 0.0], p2: [1.0, 0.0, 0.0, 0.0] };
            queue.write_buffer(&self.u_extract, 0, bytemuck::bytes_of(&ue));
            queue.write_buffer(&self.u_blur_h, 0, bytemuck::bytes_of(&uh));
            queue.write_buffer(&self.u_blur_v, 0, bytemuck::bytes_of(&uv));

            run_pass(enc, "bloom-extract", &self.extract_pipe, self.bg_ext.as_ref().unwrap(), &b.a, None);
            run_pass(enc, "bloom-blur-h", &self.blur_pipe, &b.bg_h, &b.b, None);
            run_pass(enc, "bloom-blur-v", &self.blur_pipe, &b.bg_v, &b.a, None);
        }
        let uc = PostU {
            p0: [post.exposure, post.bloom.max(0.0), post.bloom_threshold, tm],
            p1: [if post.fxaa { 1.0 } else { 0.0 }, 1.0 / rsize.0.max(1) as f32, 1.0 / rsize.1.max(1) as f32, 0.0],
            p2: [0.0; 4],
        };
        queue.write_buffer(&self.u_comp, 0, bytemuck::bytes_of(&uc));
        if self.bg_comp.as_ref().is_none_or(|(b, _)| *b != use_bloom) {
            let bloom_v = if use_bloom { &self.bloom.as_ref().unwrap().a } else { &self.black };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post-comp"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(bloom_v) },
                    wgpu::BindGroupEntry { binding: 3, resource: self.u_comp.as_entire_binding() },
                ],
            });
            self.bg_comp = Some((use_bloom, bg));
        }
        if post.fxaa { self.ensure_fxaa(device, smp, rsize); }
        let bg_comp = &self.bg_comp.as_ref().unwrap().1;
        if post.fxaa {
            let fx = self.fxaa.as_ref().unwrap();
            run_pass(enc, "post-grade", &self.comp_pipe, bg_comp, &fx.view, None);
            run_pass(enc, "post-fxaa", &self.fxaa_pipe, &fx.bg, dst, ts);
        } else {
            run_pass(enc, "post", &self.comp_pipe, bg_comp, dst, ts);
        }
    }
}
