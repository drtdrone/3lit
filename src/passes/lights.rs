//! Clustered Forward+ dynamic light culling compute pass.
//! Divides the view frustum into a 16x9x24 logarithmic-depth cluster grid and assigns
//! active dynamic lights to clusters before the main scene pass.

/// Cluster grid dimensions (must match `lights_cull.wgsl` and `shader.wgsl`).
pub const CLUSTER_X: u32 = 16;
pub const CLUSTER_Y: u32 = 9;
pub const CLUSTER_Z: u32 = 24;
pub const NUM_CLUSTERS: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
pub const MAX_PER_CLUSTER: u32 = 128;
/// Near depth [m] where logarithmic slicing starts (fragments closer than this fall into slice 0).
pub const CLUSTER_Z_NEAR: f32 = 0.5;

/// Compute pipeline and storage buffers for clustered dynamic light culling.
pub(crate) struct LightCuller {
    pipe: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub(crate) counts_buf: wgpu::Buffer,
    pub(crate) indices_buf: wgpu::Buffer,
}

impl LightCuller {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lights-cull"),
            source: wgpu::ShaderSource::Wgsl(include_str!("lights_cull.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lights-cull"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lights-cull"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lights-cull"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light-cluster-counts"),
            size: (NUM_CLUSTERS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light-cluster-indices"),
            size: (NUM_CLUSTERS as u64) * (MAX_PER_CLUSTER as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Self { pipe, bgl, counts_buf, indices_buf }
    }

    /// Create the compute bind group for a scene's frame uniform buffer.
    pub fn make_bg(&self, device: &wgpu::Device, frame_buf: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lights-cull"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.indices_buf.as_entire_binding() },
            ],
        })
    }

    /// Dispatch light culling for all 16x9x24 clusters.
    pub fn cull(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, ts: Option<wgpu::ComputePassTimestampWrites>) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lights-cull"),
            timestamp_writes: ts,
        });
        cp.set_pipeline(&self.pipe);
        cp.set_bind_group(0, bg, &[]);
        cp.dispatch_workgroups(CLUSTER_X.div_ceil(4), CLUSTER_Y.div_ceil(4), CLUSTER_Z.div_ceil(4));
    }
}

/// Compute logarithmic depth slice parameters `(z_near, inv_log_ratio)` for a given maximum light reach [m].
pub(crate) fn depth_params(max_reach: f32) -> (f32, f32) {
    let z_far = max_reach.max(50.0);
    (CLUSTER_Z_NEAR, 1.0 / (z_far / CLUSTER_Z_NEAR).ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice_of(z: f32, z_near: f32, inv_log_ratio: f32) -> u32 {
        if z <= z_near {
            return 0;
        }
        let t = (z / z_near).ln() * inv_log_ratio;
        (t * CLUSTER_Z as f32).floor().clamp(0.0, (CLUSTER_Z - 1) as f32) as u32
    }

    fn slice_bounds(cz: u32, z_near: f32, inv_log_ratio: f32) -> (f32, f32) {
        let log_ratio = 1.0 / inv_log_ratio;
        let d0 = if cz == 0 { 0.0 } else { z_near * ((cz as f32 / CLUSTER_Z as f32) * log_ratio).exp() };
        let d1 = z_near * (((cz + 1) as f32 / CLUSTER_Z as f32) * log_ratio).exp();
        (d0, d1)
    }

    #[test]
    fn depth_slice_lookup_matches_cluster_bounds() {
        for &reach in &[10.0f32, 50.0, 250.0, 2000.0] {
            let (zn, inv_lr) = depth_params(reach);
            for cz in 0..CLUSTER_Z {
                let (d0, d1) = slice_bounds(cz, zn, inv_lr);
                assert!(d1 > d0, "slice {cz} must have positive thickness");
                let mid = 0.5 * (d0 + d1);
                assert_eq!(slice_of(mid, zn, inv_lr), cz, "midpoint {mid} of slice {cz} must map back to {cz}");
            }
            // Very near points fall in slice 0, far points beyond reach clamp to last slice
            assert_eq!(slice_of(0.05, zn, inv_lr), 0);
            assert_eq!(slice_of(reach.max(50.0) * 1.5, zn, inv_lr), CLUSTER_Z - 1);
            let (_, last_d1) = slice_bounds(CLUSTER_Z - 1, zn, inv_lr);
            assert!((last_d1 - reach.max(50.0)).abs() < 1e-3 * reach.max(50.0));
        }
    }
}
