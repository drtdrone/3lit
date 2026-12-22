//! Per-frame buffer uploads through reused staging memory. `Queue::write_buffer` creates a staging buffer on every call; here the copies
//! of a frame share mapped chunks that come back once the GPU is done with them. The copies run before the frame's own commands, as `write_buffer` does.
use wgpu::util::StagingBelt;

const MIN_CHUNK: u64 = 1 << 18;

#[derive(Default)]
pub(crate) struct Uploads { belt: Option<(StagingBelt, u64)>, enc: Option<wgpu::CommandEncoder> }

impl Uploads {
    /// Copy `data` into `dst` at `offset` before the commands of the next `submit`. Offset and length are multiples of 4
    pub(crate) fn write(&mut self, device: &wgpu::Device, dst: &wgpu::Buffer, offset: u64, data: &[u8]) {
        let Some(size) = wgpu::BufferSize::new(data.len() as u64) else { return };
        // A larger upload replaces the belt (doubling), so chunks that became too small do not pile up
        if self.belt.as_ref().is_none_or(|b| b.1 < size.get()) {
            if let Some((b, _)) = &mut self.belt { b.finish(); }
            let chunk = size.get().next_power_of_two().max(MIN_CHUNK);
            self.belt = Some((StagingBelt::new(device.clone(), chunk), chunk));
        }
        let (belt, _) = self.belt.as_mut().expect("staging belt");
        let enc = self.enc.get_or_insert_with(|| device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("uploads") }));
        belt.write_buffer(enc, dst, offset, size).copy_from_slice(data);
    }
    /// Submit the pending copies, then `cmd`
    pub(crate) fn submit(&mut self, queue: &wgpu::Queue, cmd: wgpu::CommandBuffer) {
        let Some(enc) = self.enc.take() else { queue.submit([cmd]); return };
        if let Some((b, _)) = &mut self.belt { b.finish(); }
        queue.submit([enc.finish(), cmd]);
        if let Some((b, _)) = &mut self.belt { b.recall(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_land_before_the_frame_and_survive_growth() {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(ad) = pollster::block_on(inst.request_adapter(&Default::default())) else { eprintln!("no adapter"); return };
        let (device, queue) = pollster::block_on(ad.request_device(&Default::default())).expect("device");
        let size = 4 * MIN_CHUNK;
        let mk = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let dst = mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let mut up = Uploads::default();
        for round in 1..9u8 {
            let out = mk(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            // From round 5 on the second write no longer fits the first belt
            let n = if round < 5 { 1024 } else { 2 * MIN_CHUNK as usize };
            up.write(&device, &dst, 0, &[round; 256]);
            up.write(&device, &dst, 256, &vec![round + 100; n]);
            up.write(&device, &dst, 0, &[]);
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&dst, 0, &out, 0, size);
            up.submit(&queue, enc.finish());
            out.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let got = out.slice(..).get_mapped_range().expect("mapped");
            assert!(got[..256].iter().all(|&b| b == round), "round {round}: first write");
            assert!(got[256..256 + n].iter().all(|&b| b == round + 100), "round {round}: second write");
        }
        assert_eq!(up.belt.as_ref().map(|b| b.1), Some(2 * MIN_CHUNK));
    }
}
