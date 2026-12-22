//! Render graph: pass order for one frame and per-pass GPU timing.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// One pass in a frame (a node of the render graph). Order is PASSES; GPU time is in the same index of Renderer::gpu_pass
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pass { Shadow, GrassBake, CloudMarch, Particles, LightCull, Reflect, Scene, Blit }
pub const NPASS: usize = 8;
pub const PASSES: [Pass; NPASS] = [Pass::Shadow, Pass::GrassBake, Pass::CloudMarch, Pass::Particles, Pass::LightCull, Pass::Reflect, Pass::Scene, Pass::Blit];
impl Pass {
    pub fn name(self) -> &'static str { match self { Pass::Shadow => "shadow", Pass::GrassBake => "grass-bare", Pass::CloudMarch => "clouds", Pass::Particles => "particles", Pass::LightCull => "light-cull", Pass::Reflect => "reflect", Pass::Scene => "scene", Pass::Blit => "blit" } }
}

/// Slot count: reading back GPU timestamps takes a few frames, so slots are rotated
const TS_SLOTS: usize = 3;

/// GPU timing: write two timestamps per pass boundary into three rotating slots, read them once the readback buffer is mapped (no waiting)
pub(crate) struct GpuTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: Vec<wgpu::Buffer>,
    /// Slot state: 0 empty, 1 waiting for map, 2 readable
    state: Vec<Arc<AtomicU8>>,
    period_ns: f32,
    /// Per slot, the passes that wrote timestamps this time (bits): unwritten entries hold stale values, so they are not read
    ran: [std::cell::Cell<u32>; TS_SLOTS],
}

impl GpuTimer {
    /// None if the device does not support timestamps
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| GpuTimer {
            qs: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("ts"), ty: wgpu::QueryType::Timestamp, count: (TS_SLOTS * 2 * NPASS) as u32 }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor { label: Some("ts"), size: (TS_SLOTS * NPASS * 256) as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
            read: (0..TS_SLOTS).map(|_| device.create_buffer(&wgpu::BufferDescriptor { label: Some("ts"), size: (2 * NPASS * 8) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })).collect(),
            state: (0..TS_SLOTS).map(|_| Arc::new(AtomicU8::new(0))).collect(),
            period_ns: queue.get_timestamp_period(), ran: Default::default(),
        })
    }
    /// Read timestamps of past frames into pass (ms per pass, NaN for passes not drawn) and total (first start ~ last end, ms), then pick this frame's slot (None if all are busy)
    pub fn begin(&self, device: &wgpu::Device, pass: &mut [f32; NPASS], total: &mut f32) -> Option<usize> {
        let _ = device.poll(wgpu::PollType::Poll);
        for k in 0..TS_SLOTS {
            if self.state[k].load(Ordering::Acquire) != 2 { continue; }
            {
                let d = self.read[k].slice(..).get_mapped_range().expect("map readback buffer");
                let v: &[u64] = bytemuck::cast_slice(&d);
                let (mut lo, mut hi) = (u64::MAX, 0u64);
                let ran = self.ran[k].get();
                for i in 0..NPASS {
                    let (b, e) = (v[2 * i], v[2 * i + 1]);
                    pass[i] = if ran & (1 << i) != 0 && e > b { lo = lo.min(b); hi = hi.max(e); (e - b) as f32 * self.period_ns * 1e-6 } else { f32::NAN };
                }
                if hi > lo { *total = (hi - lo) as f32 * self.period_ns * 1e-6; }
            }
            self.read[k].unmap(); self.state[k].store(0, Ordering::Release);
        }
        let slot = (0..TS_SLOTS).find(|&k| self.state[k].load(Ordering::Acquire) == 0);
        if let Some(k) = slot { self.ran[k].set(0); }
        slot
    }
    /// Query indices for the start and end timestamps of pass p
    pub fn writes(&self, slot: usize, p: Pass) -> wgpu::RenderPassTimestampWrites<'_> {
        self.ran[slot].set(self.ran[slot].get() | 1 << p as u32);
        let i = (slot * 2 * NPASS + 2 * p as usize) as u32;
        wgpu::RenderPassTimestampWrites { query_set: &self.qs, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }
    }
    /// Same as writes, for a compute pass
    pub fn cwrites(&self, slot: usize, p: Pass) -> wgpu::ComputePassTimestampWrites<'_> {
        let w = self.writes(slot, p);
        wgpu::ComputePassTimestampWrites { query_set: w.query_set, beginning_of_pass_write_index: w.beginning_of_pass_write_index, end_of_pass_write_index: w.end_of_pass_write_index }
    }
    /// Commands that copy this frame's timestamps to the readback buffer (before submit)
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder, slot: usize) {
        let q0 = (slot * 2 * NPASS) as u32;
        // Resolve only passes that ran this frame: resolving unwritten queries makes Vulkan wait until values exist, which stalls the GPU (DX12 and Metal give 0)
        // The resolve destination needs 256-byte alignment, so one entry per pass
        let ran = self.ran[slot].get();
        for i in 0..NPASS {
            if ran & (1 << i) == 0 { continue; }
            let off = ((slot * NPASS + i) * 256) as u64;
            enc.resolve_query_set(&self.qs, q0 + 2 * i as u32..q0 + 2 * i as u32 + 2, &self.resolve, off);
            enc.copy_buffer_to_buffer(&self.resolve, off, &self.read[slot], (i * 16) as u64, 16);
        }
    }
    /// After submit: request the readback buffer map (later frames' begin reads it)
    pub fn map(&self, slot: usize) {
        let st = self.state[slot].clone();
        st.store(1, Ordering::Release);
        self.read[slot].slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release));
    }
}
