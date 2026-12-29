//! Second set of scene pipelines for views from below the water (shader constant WET). What the water does to every surface is left out of
//! the normal set, as even switched off it slows all materials. Built on a thread of its own once the camera comes near a water surface
use crate::render::{PipeId, PipeKit};
use std::sync::mpsc::{Receiver, TryRecvError};

/// The pipelines a scene draws with. Draws refer to them by index, so both sets have the same places
#[derive(Clone)]
pub(crate) struct PipeSet {
    pub pipes: Vec<Option<wgpu::RenderPipeline>>,
    pub spec: Vec<wgpu::RenderPipeline>,
    pub dpipes: Vec<Option<wgpu::RenderPipeline>>,
    pub dspec: Vec<Option<wgpu::RenderPipeline>>,
    pub disp_pipes: [Option<wgpu::RenderPipeline>; 4],
    pub sky: wgpu::RenderPipeline,
}
impl PipeSet {
    /// Put a pipeline in its place (`spec_of`: places in `spec`, the next free one for a new material kind)
    pub fn put(&mut self, spec_of: &SpecOf, id: PipeId, p: wgpu::RenderPipeline) {
        match id {
            PipeId::Spec(k) => if let Some(&i) = spec_of.get(&k) { if i < self.spec.len() { self.spec[i] = p } else { self.spec.push(p) } },
            PipeId::Base(k) => self.pipes[k] = Some(p),
            PipeId::Display(k) => self.disp_pipes[crate::render::Renderer::disp_slot(k)] = Some(p),
            PipeId::FadeSpec(k) => if let Some(&i) = spec_of.get(&k) {
                if self.dspec.len() <= i { self.dspec.resize_with(i + 1, || None); }
                self.dspec[i] = Some(p);
            },
            PipeId::FadeBase(k) => self.dpipes[k] = Some(p),
        }
    }
}
pub(crate) type SpecOf = std::collections::HashMap<crate::render::SpecKey, usize>;

/// Height over the water from which the set is prepared \[m\]
const NEAR: f32 = 30.0;

type Built = (Option<PipeId>, wgpu::RenderPipeline);

#[derive(Default)]
pub(crate) struct Wet {
    /// Normal set with the wet pipelines put in; a normal one stays where the wet one is still being built
    set: Option<PipeSet>,
    /// Finished so far (None = sky)
    have: Vec<Built>,
    job: Option<Receiver<Vec<Built>>>,
    /// Pipelines of the normal set handed to the thread, and the count `set` was made for
    asked: usize,
    made: usize,
}
impl Wet {
    /// Keep the set up to date for a camera `above` metres over the water (negative: below) and tell whether to draw with it.
    /// `ids` = pipelines built so far, in order; `wait` = finish the set now instead of showing the dry view for a moment
    pub fn update(&mut self, device: &wgpu::Device, kit: &PipeKit, dry: &PipeSet, spec_of: &SpecOf, ids: &[PipeId], above: Option<f32>, wait: bool) -> bool {
        let Some(above) = above.filter(|a| *a < NEAR) else { return false };
        loop {
            if self.job.is_none() && (self.asked < ids.len() || self.have.is_empty()) {
                let (tx, rx) = std::sync::mpsc::channel();
                let (device, kit, sky) = (device.clone(), kit.wet(), self.have.is_empty());
                let todo = ids[self.asked..].to_vec();
                self.asked = ids.len();
                let job = move || {
                    let mut out: Vec<Built> = todo.into_iter().map(|id| (Some(id), id.make(&device, &kit))).collect();
                    if sky { out.push((None, crate::render::make_sky(&device, &kit))); }
                    let _ = tx.send(out);
                };
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::spawn(job);
                #[cfg(target_arch = "wasm32")]
                job();
                self.job = Some(rx);
            }
            let got = match &self.job {
                Some(rx) if wait && above < 0.0 => rx.recv().map_err(|_| TryRecvError::Disconnected),
                Some(rx) => rx.try_recv(),
                None => Err(TryRecvError::Empty),
            };
            match got {
                Ok(v) => { self.have.extend(v); self.job = None; self.made = usize::MAX; if wait { continue; } }
                Err(TryRecvError::Disconnected) => { self.job = None; }
                Err(TryRecvError::Empty) => {}
            }
            break;
        }
        if above >= 0.0 || self.have.is_empty() { return false; }
        if self.made != ids.len() {
            let mut set = dry.clone();
            for (id, p) in &self.have { match id { Some(id) => set.put(spec_of, *id, p.clone()), None => set.sky = p.clone() } }
            self.set = Some(set); self.made = ids.len();
        }
        true
    }
    pub fn set(&self) -> Option<&PipeSet> { self.set.as_ref() }
}
