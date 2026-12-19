//! Half-resolution offscreen render + depth-based bilateral upsample pass.
//! Used for large soft/mist particle systems (`set_particle_half_res`) to cut fill-rate by ~3-4x
//! while preserving crisp edges against foreground geometry via reverse-Z depth weighting.

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    cfg: [f32; 4],
}

pub(crate) struct HalfResPass {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::RenderPipeline,
    ubuf: wgpu::Buffer,
    smp: wgpu::Sampler,
    /// Half-res color + depth target (lazily created/resized on demand)
    size: (u32, u32),
    color_v: Option<wgpu::TextureView>,
    depth_v: Option<wgpu::TextureView>,
    /// Cached bind group keyed by full-res depth view creation count
    bg: Option<wgpu::BindGroup>,
}

impl HalfResPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, out_fmt: wgpu::TextureFormat) -> Self {
        let fs = wgpu::ShaderStages::FRAGMENT;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("half-res-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fs,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("half-res-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("half_res.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("half-res-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        };
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("half-res-bilateral"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_bilateral"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: out_fmt, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("half-res-u"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&Params { cfg: [64.0, 1.0, 1.0, 0.0] }));
        let smp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { bgl, pipe, ubuf, smp, size: (0, 0), color_v: None, depth_v: None, bg: None }
    }

    /// Ensure half-res color & depth textures exist for full resolution `(w, h)`.
    pub fn ensure(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32) -> (&wgpu::TextureView, &wgpu::TextureView) {
        let hw = (w / 2).max(1);
        let hh = (h / 2).max(1);
        if self.size != (hw, hh) || self.color_v.is_none() || self.depth_v.is_none() {
            let ext = wgpu::Extent3d { width: hw, height: hh, depth_or_array_layers: 1 };
            let col = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("half-res-col"),
                size: ext,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let dep = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("half-res-dep"),
                size: ext,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.color_v = Some(col.create_view(&Default::default()));
            self.depth_v = Some(dep.create_view(&Default::default()));
            self.size = (hw, hh);
            self.bg = None;
            queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&Params { cfg: [64.0, 1.0 / hw as f32, 1.0 / hh as f32, 0.0] }));
        }
        (self.color_v.as_ref().unwrap(), self.depth_v.as_ref().unwrap())
    }

    /// Record a full-res bilateral upsample composite from the half-res buffers using `full_depth`.
    pub fn upsample(&mut self, device: &wgpu::Device, rp: &mut wgpu::RenderPass, full_depth: &wgpu::TextureView) {
        let (Some(cv), Some(dv)) = (&self.color_v, &self.depth_v) else { return };
        let bg = self.bg.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("half-res-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(cv) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(dv) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(full_depth) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.smp) },
                ],
            })
        });
        rp.set_pipeline(&self.pipe);
        rp.set_bind_group(0, &*bg, &[]);
        rp.draw(0..3, 0..1);
    }

    pub fn invalidate_bg(&mut self) {
        self.bg = None;
    }
}
