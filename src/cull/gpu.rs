//! GPU compute frustum culling + `draw_indexed_indirect` / `multi_draw_indexed_indirect` helper.
//!
//! Works on desktop and WebGPU/WASM using standard `draw_indexed_indirect`. When the adapter
//! supports `wgpu::Features::MULTI_DRAW_INDIRECT`, multiple indirect argument records can be
//! dispatched in a single call via [`GpuCuller::multi_draw`].

use glam::{Mat4, Vec4};

/// 16-byte aligned `DrawIndexedIndirectArgs` layout matching WebGPU / wgpu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CullUniform {
    planes: [[f32; 4]; 6],
    cfg: [f32; 4],
}

/// Extract 6 inward-pointing, normalized frustum planes (Gribb-Hartmann) from a view-projection matrix.
pub fn extract_frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let raw = [
        r3 + r0, // left
        r3 - r0, // right
        r3 + r1, // bottom
        r3 - r1, // top
        r2,      // near (WebGPU / DX12 [0, 1] Z)
        r3 - r2, // far
    ];
    let mut out = [[0.0f32; 4]; 6];
    for (i, p) in raw.iter().enumerate() {
        let len = Vec4::new(p.x, p.y, p.z, 0.0).length().max(1e-8);
        out[i] = [p.x / len, p.y / len, p.z / len, p.w / len];
    }
    out
}

/// Reusable GPU frustum culler that compacts visible 80-byte instance records and fills indirect draw args.
pub struct GpuCuller {
    pipe: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub multi_draw_supported: bool,
}

/// Per-batch GPU buffers consumed and updated by [`GpuCuller`].
pub struct CullBatch {
    pub count: u32,
    pub radius: f32,
    pub index_count: u32,
    ubuf: wgpu::Buffer,
    pub out_instances: wgpu::Buffer,
    pub args_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

impl GpuCuller {
    pub fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu-cull-bgl"),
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
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu-cull-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("frustum_cull.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu-cull-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-cull-pipe"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipe,
            bgl,
            multi_draw_supported: device.features().contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        }
    }

    /// Create a reusable culling batch for `in_instances` (80 bytes per instance, `STORAGE` usage).
    pub fn create_batch(
        &self,
        device: &wgpu::Device,
        in_instances: &wgpu::Buffer,
        count: u32,
        radius: f32,
        index_count: u32,
    ) -> CullBatch {
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-cull-u"),
            size: std::mem::size_of::<CullUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_size = (count.max(1) as u64) * 80;
        let out_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-cull-out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-cull-args"),
            size: std::mem::size_of::<DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu-cull-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_instances.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_instances.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: args_buf.as_entire_binding() },
            ],
        });
        CullBatch { count, radius, index_count, ubuf, out_instances, args_buf, bg }
    }

    /// Reset indirect `instance_count` to 0 and dispatch GPU frustum culling for a batch.
    pub fn cull(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, batch: &CullBatch, vp: Mat4) {
        let reset = DrawIndexedIndirectArgs { index_count: batch.index_count, instance_count: 0, first_index: 0, base_vertex: 0, first_instance: 0 };
        queue.write_buffer(&batch.args_buf, 0, bytemuck::bytes_of(&reset));
        let u = CullUniform {
            planes: extract_frustum_planes(vp),
            cfg: [batch.count as f32, batch.radius, batch.index_count as f32, 0.0],
        };
        queue.write_buffer(&batch.ubuf, 0, bytemuck::bytes_of(&u));
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gpu-frustum-cull"), timestamp_writes: None });
        cp.set_pipeline(&self.pipe);
        cp.set_bind_group(0, &batch.bg, &[]);
        cp.dispatch_workgroups(batch.count.div_ceil(64), 1, 1);
    }

    /// Emit `multi_draw_indexed_indirect` when supported by the adapter, falling back to `draw_indexed_indirect` loop.
    pub fn multi_draw(&self, rp: &mut wgpu::RenderPass, args_buf: &wgpu::Buffer, count: u32) {
        if self.multi_draw_supported && count > 1 {
            rp.multi_draw_indexed_indirect(args_buf, 0, count);
        } else {
            let stride = std::mem::size_of::<DrawIndexedIndirectArgs>() as u64;
            for i in 0..count {
                rp.draw_indexed_indirect(args_buf, i as u64 * stride);
            }
        }
    }
}
