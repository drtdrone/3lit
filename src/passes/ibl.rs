//! Procedural Sky IBL: prefiltered 64x64x6 cubemap (5 roughness mips) + 128x128 GGX BRDF LUT.
//! Baked on the GPU from the procedural sky & ground colours (no external HDRI asset needed).
use crate::scene::Env;

const ENV_SIZE: u32 = 64;
const ENV_MIPS: u32 = 5;
const BRDF_SIZE: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct IblEnvU {
    sun_dir: [f32; 4],
    zenith: [f32; 4],
    horizon: [f32; 4],
    sun_disc: [f32; 4],
    cloud: [f32; 4],
    hemi_gnd: [f32; 4],
    params: [f32; 4], // (roughness, face_size, 0, 0)
}

pub(crate) struct IblPass {
    env_pipe: wgpu::ComputePipeline,
    pub(crate) env_view: wgpu::TextureView,
    pub(crate) brdf_view: wgpu::TextureView,
    mip_ubos: Vec<wgpu::Buffer>,
    mip_bgs: Vec<wgpu::BindGroup>,
}

impl IblPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ibl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ibl.wgsl").into()),
        });
        let cs = wgpu::ShaderStages::COMPUTE;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ibl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mk_pipe = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let brdf_pipe = mk_pipe("bake_brdf");
        let env_pipe = mk_pipe("bake_env");

        let env_tex = device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
            label: Some("ibl-env"),
            size: wgpu::Extent3d { width: ENV_SIZE, height: ENV_SIZE, depth_or_array_layers: 6 },
            mip_level_count: ENV_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let env_view = env_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let brdf_tex = device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("ibl-brdf"),
            size: wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let brdf_view = brdf_tex.create_view(&Default::default());
        let brdf_storage = brdf_tex.create_view(&Default::default());

        let mut mip_views = Vec::with_capacity(ENV_MIPS as usize);
        let mut mip_ubos = Vec::with_capacity(ENV_MIPS as usize);
        let mut mip_bgs = Vec::with_capacity(ENV_MIPS as usize);
        for m in 0..ENV_MIPS {
            let v = env_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: m,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(6),
                ..Default::default()
            });
            let ubo = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ibl-env-u"),
                size: std::mem::size_of::<IblEnvU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ibl-mip"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&brdf_storage) },
                ],
            });
            mip_views.push(v);
            mip_ubos.push(ubo);
            mip_bgs.push(bg);
        }

        // Bake BRDF LUT once at startup + initial default sky cubemap
        let pass = Self { env_pipe, env_view, brdf_view, mip_ubos, mip_bgs };
        let _ = (bgl, mip_views, brdf_storage);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ibl-init") });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ibl-brdf"), timestamp_writes: None });
            cp.set_pipeline(&brdf_pipe);
            cp.set_bind_group(0, &pass.mip_bgs[0], &[]);
            cp.dispatch_workgroups(BRDF_SIZE.div_ceil(8), BRDF_SIZE.div_ceil(8), 1);
        }
        pass.bake_env_into(queue, &mut enc, &Env::default());
        queue.submit([enc.finish()]);
        pass
    }

    /// Re-bake the 5-mip prefiltered environment cubemap from `env` (called on `set_scene` / `set_lighting`).
    pub fn bake_env(&self, device: &wgpu::Device, queue: &wgpu::Queue, env: &Env) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ibl-env") });
        self.bake_env_into(queue, &mut enc, env);
        queue.submit([enc.finish()]);
    }

    fn bake_env_into(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, e: &Env) {
        for m in 0..ENV_MIPS {
            let size = (ENV_SIZE >> m).max(1);
            let rough = m as f32 / (ENV_MIPS - 1) as f32;
            let u = IblEnvU {
                sun_dir: [e.sun_dir[0], e.sun_dir[1], e.sun_dir[2], 1.0],
                zenith: [e.zenith[0], e.zenith[1], e.zenith[2], 0.0],
                horizon: [e.horizon[0], e.horizon[1], e.horizon[2], 0.0],
                sun_disc: [e.sun_disc[0], e.sun_disc[1], e.sun_disc[2], e.sun_visible * e.sun_above()],
                cloud: [e.cloud[0], e.cloud[1], e.cloud[2], e.veil],
                hemi_gnd: [e.hemi_ground[0], e.hemi_ground[1], e.hemi_ground[2], 0.0],
                params: [rough, size as f32, 0.0, 0.0],
            };
            queue.write_buffer(&self.mip_ubos[m as usize], 0, bytemuck::bytes_of(&u));
        }
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ibl-env"), timestamp_writes: None });
        cp.set_pipeline(&self.env_pipe);
        for m in 0..ENV_MIPS {
            let size = (ENV_SIZE >> m).max(1);
            cp.set_bind_group(0, &self.mip_bgs[m as usize], &[]);
            cp.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }
    }
}
