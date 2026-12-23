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
const TS_SLOTS: usize = 5;
/// Slot states: written by a submitted frame, that frame is finished on the GPU, copy to the readback buffer recorded, waiting for the map, readable
const FREE: u8 = 0;
const SUBMITTED: u8 = 1;
const DONE: u8 = 2;
const COPIED: u8 = 3;
const MAPPING: u8 = 4;
const READY: u8 = 5;

/// GPU timing: write two timestamps per pass boundary into rotating slots, read them once the readback buffer is mapped (no waiting).
/// A slot is resolved in a later frame, after the GPU has finished the one that wrote it: nothing orders a resolve in the same command
/// buffer after the fragment work of the last passes, and on Metal it then reads their timestamps before they exist
pub(crate) struct GpuTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: Vec<wgpu::Buffer>,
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
            if self.state[k].load(Ordering::Acquire) != READY { continue; }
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
            self.read[k].unmap(); self.state[k].store(FREE, Ordering::Release);
        }
        let slot = (0..TS_SLOTS).find(|&k| self.state[k].load(Ordering::Acquire) == FREE);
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
    /// Commands that copy the timestamps of finished frames to their readback buffers (before submit)
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        for slot in 0..TS_SLOTS {
            if self.state[slot].load(Ordering::Acquire) != DONE { continue; }
            let q0 = (slot * 2 * NPASS) as u32;
            // Resolve only passes that ran in that frame: resolving unwritten queries makes Vulkan wait until values exist, which stalls the GPU (DX12 and Metal give 0)
            // The resolve destination needs 256-byte alignment, so one entry per pass
            let ran = self.ran[slot].get();
            for i in 0..NPASS {
                if ran & (1 << i) == 0 { continue; }
                let off = ((slot * NPASS + i) * 256) as u64;
                enc.resolve_query_set(&self.qs, q0 + 2 * i as u32..q0 + 2 * i as u32 + 2, &self.resolve, off);
                enc.copy_buffer_to_buffer(&self.resolve, off, &self.read[slot], (i * 16) as u64, 16);
            }
            self.state[slot].store(COPIED, Ordering::Release);
        }
    }
    /// After submit: `slot` (written by the frame just submitted) waits for the GPU, and the buffers copied by it are mapped (later frames' begin reads them)
    pub fn submitted(&self, queue: &wgpu::Queue, slot: Option<usize>) {
        for k in 0..TS_SLOTS {
            if self.state[k].load(Ordering::Acquire) != COPIED { continue; }
            let st = self.state[k].clone();
            st.store(MAPPING, Ordering::Release);
            self.read[k].slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { READY } else { FREE }, Ordering::Release));
        }
        if let Some(k) = slot {
            let st = self.state[k].clone();
            st.store(SUBMITTED, Ordering::Release);
            queue.on_submitted_work_done(move || st.store(DONE, Ordering::Release));
        }
    }
}
