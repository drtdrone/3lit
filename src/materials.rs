//! Shared material groups: draws with the same material values and textures use one uniform buffer and one bind group.
//! wgpu validates and tracks every texture of a group each time a different group is bound, and skips binding the same group again,
//! so sharing (with draws of one material next to each other, `passes::scene`) removes most of that cost on maps with many parts.
use crate::render::MatU;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

/// Base colour, normal, metal-roughness, occlusion, emissive
pub(crate) type Views = [wgpu::TextureView; 5];

/// Values and textures of one or more draws. `id` groups equal materials when sorting draws
pub(crate) struct Mat { pub(crate) id: u32, pub(crate) bg: wgpu::BindGroup, pub(crate) buf: wgpu::Buffer, pub(crate) u: MatU, pub(crate) views: Views }

/// Materials in use, found by content. Holds weak references: a material goes away with its last draw
#[derive(Default)]
pub(crate) struct Materials { map: HashMap<u64, Vec<Weak<Mat>>>, next: u32, sweep: usize }

impl Materials {
    /// The shared material with these values and textures, created if no draw uses it yet. Its buffer must not be rewritten (see `own`)
    pub(crate) fn get(&mut self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout, smp: &wgpu::Sampler, u: MatU, views: Views) -> Arc<Mat> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        bytemuck::bytes_of(&u).hash(&mut h);
        views.hash(&mut h);
        let k = h.finish();
        let same = |m: &Arc<Mat>| bytemuck::bytes_of(&m.u) == bytemuck::bytes_of(&u) && m.views == views;
        if let Some(m) = self.map.get(&k).and_then(|v| v.iter().filter_map(Weak::upgrade).find(same)) { return m; }
        if self.map.len() >= self.sweep.max(256) {
            self.map.retain(|_, v| { v.retain(|w| w.strong_count() > 0); !v.is_empty() });
            self.sweep = self.map.len() * 2;
        }
        let m = self.own(device, layout, smp, u, views);
        self.map.entry(k).or_default().push(Arc::downgrade(&m));
        m
    }
    /// A material of its own, for a draw whose values are rewritten while it is shown (screen-door fade)
    pub(crate) fn own(&mut self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout, smp: &wgpu::Sampler, u: MatU, views: Views) -> Arc<Mat> {
        use wgpu::util::DeviceExt;
        self.next = self.next.wrapping_add(1);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST });
        let tex = |k: usize| wgpu::BindingResource::TextureView(&views[k]);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tex(0) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(smp) },
            wgpu::BindGroupEntry { binding: 3, resource: tex(1) },
            wgpu::BindGroupEntry { binding: 4, resource: tex(2) },
            wgpu::BindGroupEntry { binding: 5, resource: tex(3) },
            wgpu::BindGroupEntry { binding: 6, resource: tex(4) },
        ] });
        Arc::new(Mat { id: self.next, bg, buf, u, views })
    }
}
