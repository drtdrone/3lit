//! Live screens: images that change while running and show on surfaces in the scene (instrument panels, LCDs, the
//! screen of a radio controller) or in a rectangle of the 2D overlay.
//!
//! A screen is filled in any of three ways, which can be mixed in one frame:
//! - pixels from the CPU (`Renderer::write_screen`, for a panel drawn with a 2D canvas library),
//! - overlay triangles (`Renderer::draw_screen`, the same `overlay::Frame` contract as the main overlay, so a UI library can draw into it),
//! - the scene seen from a second camera (`Renderer::render_screen`, for a video feed such as an FPV camera on a controller screen).
//!
//! It is shown by a material (`Material::screen`), by the main overlay (`Renderer::screen_in_overlay`), or read back (`Renderer::read_screen`).
//! A transmission delay is made by rendering into a ring of screens and copying the late one into the shown screen (`Renderer::copy_screen`).
//!
//! Each fill call records and submits its own GPU work at once, so call them before `Renderer::frame` of the frame that shows them.

/// Screen handle (`Renderer::add_screen`)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScreenId { pub(crate) idx: u32, pub(crate) gen: u32 }

/// Targets for drawing the scene into a screen (made on the first `render_screen`)
pub(crate) struct CamTargets {
    pub(crate) msaa: u32,
    pub(crate) fmt: wgpu::TextureFormat,
    /// Multisample colour and its non-sRGB view (display-space blending)
    pub(crate) ms: Option<(wgpu::TextureView, wgpu::TextureView)>,
    pub(crate) depth: wgpu::TextureView,
    /// Single-sample scene image (a material may show this screen inside the view, so the scene is never drawn into the screen itself):
    /// texture, view, non-sRGB view, and the composite bind group when it needs a conversion pass (HDR scene or post-processing) instead of a copy
    pub(crate) off: (wgpu::Texture, wgpu::TextureView, wgpu::TextureView, Option<wgpu::BindGroup>),
}

pub(crate) struct Screen {
    pub(crate) gen: u32,
    pub(crate) tex: wgpu::Texture,
    /// Default view (the surface format, sRGB: materials read linear values) and the non-sRGB view (overlay reads display values)
    pub(crate) view: wgpu::TextureView,
    pub(crate) view_u: wgpu::TextureView,
    pub(crate) size: [u32; 2],
    pub(crate) cam: Option<CamTargets>,
}

#[derive(Default)]
pub(crate) struct Screens {
    pub(crate) list: Vec<Option<Screen>>,
    gen: u32,
    /// Colour-order conversion buffer for CPU writes into BGRA screens (grows, never shrinks)
    pub(crate) swz: Vec<u8>,
    /// Composite uniform buffer for the conversion pass (shared: each fill submits before the next one writes it)
    pub(crate) comp_u: Option<wgpu::Buffer>,
}

impl Screens {
    pub(crate) fn add(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, size: [u32; 2]) -> ScreenId {
        let size = [size[0].max(1), size[1].max(1)];
        let vf = [format.remove_srgb_suffix()];
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screen"), size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: if format.has_srgb_suffix() { &vf } else { &[] }, texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        let view_u = crate::render::unorm_view(&tex);
        self.gen = self.gen.wrapping_add(1).max(1);
        let s = Screen { gen: self.gen, tex, view, view_u, size, cam: None };
        let idx = match self.list.iter().position(|s| s.is_none()) { Some(i) => { self.list[i] = Some(s); i } None => { self.list.push(Some(s)); self.list.len() - 1 } };
        ScreenId { idx: idx as u32, gen: self.gen }
    }
    pub(crate) fn get(&self, id: ScreenId) -> Option<&Screen> { self.list.get(id.idx as usize)?.as_ref().filter(|s| s.gen == id.gen) }
    pub(crate) fn get_mut(&mut self, id: ScreenId) -> Option<&mut Screen> { self.list.get_mut(id.idx as usize)?.as_mut().filter(|s| s.gen == id.gen) }
    pub(crate) fn remove(&mut self, id: ScreenId) { if self.get(id).is_some() { self.list[id.idx as usize] = None; } }
}

/// Make (or keep) the targets for drawing the scene into `s`. `direct` = the scene format is the screen format and needs no conversion
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_cam(device: &wgpu::Device, s: &mut Screen, msaa: u32, fmt: wgpu::TextureFormat, direct: bool, depth_fmt: wgpu::TextureFormat, comp_bg: &dyn Fn(&wgpu::TextureView) -> wgpu::BindGroup) {
    if s.cam.as_ref().is_some_and(|c| c.msaa == msaa && c.fmt == fmt && c.off.3.is_none() == direct) { return; }
    let size = wgpu::Extent3d { width: s.size[0], height: s.size[1], depth_or_array_layers: 1 };
    let vf = [fmt.remove_srgb_suffix()];
    let tex = |f: wgpu::TextureFormat, label, n, usage| device.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: n,
        dimension: wgpu::TextureDimension::D2, format: f, usage, view_formats: if f == fmt && fmt.has_srgb_suffix() { &vf } else { &[] }, texture_binding_view_dimension: None });
    let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let ms = (msaa > 1).then(|| { let t = tex(fmt, "screen-msaa", msaa, ra); (t.create_view(&Default::default()), crate::render::unorm_view(&t)) });
    let depth = tex(depth_fmt, "screen-depth", msaa, ra).create_view(&Default::default());
    let t = tex(fmt, "screen-scene", 1, ra | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let v = t.create_view(&Default::default());
    let bg = (!direct).then(|| comp_bg(&v));
    let vu = crate::render::unorm_view(&t);
    let off = (t, v, vu, bg);
    s.cam = Some(CamTargets { msaa, fmt, ms, depth, off });
}
