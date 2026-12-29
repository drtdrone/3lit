//! Render target. Each frame the renderer takes the output image (Out) from the target, does the copy and overlay, then presents it.
//! For a window surface this handles the mode not tied to display refresh (uncap) and late surface acquire (late); a windowless target always draws into the same texture.
use std::sync::Arc;
use web_time::Instant;
use winit::window::Window;

pub(crate) struct WindowTarget {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// None = a browser canvas, which has no winit window
    window: Option<Arc<Window>>,
    /// Device pixels per CSS pixel of a canvas (told by the caller)
    canvas_dpr: f32,
    /// Format drawn in: the sRGB view of the surface. Browsers only give surfaces without sRGB
    view: wgpu::TextureFormat,
    can_copy: bool,
    /// Not tied to display refresh: the scene is drawn every frame, the surface is acquired only once per display refresh and the newest scene is presented
    /// (same as Chromium with vsync off). Even on a 60 Hz display, input -> image is recomputed every frame
    uncap: bool,
    /// Acquire the surface at frame end (just before the copy). The scene is always drawn to a separate texture
    late: bool,
    last_present: Instant,
    /// Display refresh period \[s\] (read from the display that holds the window, re-read every 120 frames)
    period: f32,
    /// Surface acquired ahead (acquire): input is read after waiting for the surface, so that wait does not count in input -> display latency
    pending: Option<wgpu::SurfaceTexture>,
}

/// view = prebuilt view (not recreated each frame)
pub(crate) struct HeadlessTarget { tex: wgpu::Texture, view: wgpu::TextureView, size: (u32, u32) }

pub(crate) enum Target { Window(WindowTarget), Headless(HeadlessTarget) }

/// Image to draw this frame. If surf is set, it is a window surface (must be presented)
pub(crate) struct Out { pub view: wgpu::TextureView, surf: Option<wgpu::SurfaceTexture> }

/// Format of the windowless image (so a capture goes to PNG as is)
pub(crate) const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

impl WindowTarget {
    /// Surface configuration. Present mode: Fifo with vsync, otherwise Immediate (Mailbox if unavailable). Frame latency is an argument
    pub fn new(surface: wgpu::Surface<'static>, window: Arc<Window>, adapter: &wgpu::Adapter, device: &wgpu::Device, vsync: bool, max_latency: u32, uncapped: bool, late_acquire: bool) -> (Self, String) {
        let size = window.inner_size();
        Self::make(surface, Some(window), (size.width, size.height), 1.0, adapter, device, vsync, max_latency, uncapped, late_acquire)
    }
    /// Target for a browser canvas. The browser shows a frame when the calling animation callback ends, so the surface is always tied to the display refresh
    #[cfg(target_arch = "wasm32")]
    pub fn canvas(surface: wgpu::Surface<'static>, size: (u32, u32), dpr: f32, adapter: &wgpu::Adapter, device: &wgpu::Device) -> (Self, String) {
        Self::make(surface, None, size, dpr, adapter, device, true, 2, false, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn make(surface: wgpu::Surface<'static>, window: Option<Arc<Window>>, size: (u32, u32), canvas_dpr: f32, adapter: &wgpu::Adapter, device: &wgpu::Device, vsync: bool, max_latency: u32, uncapped: bool, late_acquire: bool) -> (Self, String) {
        let caps = surface.get_capabilities(adapter);
        let format = caps.formats.iter().copied().find(|f| f.has_srgb_suffix()).unwrap_or(caps.formats[0]);
        let present_mode = if vsync { wgpu::PresentMode::Fifo } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) { wgpu::PresentMode::Immediate }
            else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::Fifo };
        let can_copy = caps.usages.contains(wgpu::TextureUsages::COPY_SRC);
        let view = if window.is_none() { format.add_srgb_suffix() } else { format };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | if can_copy { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
            format, width: size.0.max(1), height: size.1.max(1), present_mode, desired_maximum_frame_latency: max_latency, alpha_mode: caps.alpha_modes[0], color_space: wgpu::SurfaceColorSpace::Auto,
            // Non-sRGB view for display-space blending (Material::display)
            view_formats: if format.has_srgb_suffix() { vec![format.remove_srgb_suffix()] } else if view != format { vec![view] } else { vec![] },
        };
        surface.configure(device, &config);
        let uncap = !vsync && uncapped;
        let late = uncap || late_acquire;
        let info = format!("{present_mode:?}, max latency {max_latency}, present modes {:?}", caps.present_modes);
        (Self { surface, config, window, canvas_dpr, view, can_copy, uncap, late, last_present: Instant::now(), period: 1.0 / 60.0, pending: None }, info)
    }
    pub(crate) fn get(&mut self, device: &wgpu::Device) -> Result<Option<wgpu::SurfaceTexture>, crate::Error> {
        if let Some(t) = self.pending.take() { return Ok(Some(t)); }
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => Ok(Some(t)),
            // Suboptimal: use this one anyway and reconfigure next time
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => { self.surface.configure(device, &self.config); Ok(Some(t)) }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => Ok(None),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => { self.surface.configure(device, &self.config); Ok(None) }
            wgpu::CurrentSurfaceTexture::Validation => Err(crate::Error::Acquire),
        }
    }
}

impl WindowTarget {
    pub fn format(&self) -> wgpu::TextureFormat { self.view }
    pub fn size(&self) -> (u32, u32) { (self.config.width, self.config.height) }
    pub fn dpr(&self) -> f32 { self.window.as_ref().map_or(self.canvas_dpr, |w| w.scale_factor() as f32) }
    /// The surface texture as it is drawn in (`format`)
    fn view_of(&self, t: &wgpu::SurfaceTexture) -> wgpu::TextureView { t.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(self.view), ..Default::default() }) }
    pub fn late(&self) -> bool { self.late }
    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if w == 0 || h == 0 { return; }
        self.config.width = w; self.config.height = h; self.surface.configure(device, &self.config);
    }
}

impl HeadlessTarget {
    pub fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let size = (size.0.max(1), size.1.max(1));
        let tex = Self::make(device, size);
        Self { view: tex.create_view(&Default::default()), tex, size }
    }
    fn make(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("headless"), size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: HEADLESS_FORMAT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[HEADLESS_FORMAT.remove_srgb_suffix()] })
    }
}

impl Target {
    pub fn size(&self) -> (u32, u32) { match self { Target::Window(w) => (w.config.width, w.config.height), Target::Headless(h) => h.size } }
    pub fn format(&self) -> wgpu::TextureFormat { match self { Target::Window(w) => w.view, Target::Headless(_) => HEADLESS_FORMAT } }
    /// Device scale factor (Retina 2). 1 for a windowless image
    pub fn dpr(&self) -> f32 { match self { Target::Window(w) => w.dpr(), Target::Headless(_) => 1.0 } }
    pub fn late(&self) -> bool { matches!(self, Target::Window(w) if w.late) }
    /// The renderer must throttle frames queued on the GPU (targets that do not wait on the surface: uncapped window, windowless image)
    pub fn uncap(&self) -> bool { match self { Target::Window(w) => w.uncap, Target::Headless(_) => true } }
    pub fn can_copy(&self) -> bool { match self { Target::Window(w) => w.can_copy, Target::Headless(_) => true } }
    /// Display refresh period \[s\] (1/60 for a windowless image)
    pub fn period(&self) -> f32 { match self { Target::Window(w) => w.period, Target::Headless(_) => 1.0 / 60.0 } }
    /// Change frame latency and reconfigure the surface (only when no surface is held: call right after present)
    pub fn set_latency(&mut self, device: &wgpu::Device, n: u32) -> bool {
        match self { Target::Window(w) if w.pending.is_none() => { w.config.desired_maximum_frame_latency = n; w.surface.configure(device, &w.config); true } _ => false }
    }
    /// Re-read the refresh period of the display that holds the window
    pub fn refresh_period(&mut self) {
        if let Target::Window(w) = self { if let Some(mhz) = w.window.as_ref().and_then(|w| w.current_monitor()).and_then(|m| m.refresh_rate_millihertz()) { w.period = 1000.0 / mhz.max(1000) as f32; } }
    }
    /// Whether to present this frame (uncapped window: only after 0.9 of the refresh period has passed; capture frames always)
    pub fn want_present(&self, late: bool, shot: bool) -> bool {
        match self { Target::Window(w) => !(late && w.uncap) || shot || w.last_present.elapsed().as_secs_f32() >= w.period * 0.9, Target::Headless(_) => true }
    }
    /// Get the image to draw. None = the surface was reconfigured, so skip this frame
    pub fn get(&mut self, device: &wgpu::Device) -> Result<Option<Out>, crate::Error> {
        match self {
            Target::Window(w) => Ok(w.get(device)?.map(|t| Out { view: w.view_of(&t), surf: Some(t) })),
            Target::Headless(h) => Ok(Some(Out { view: h.view.clone(), surf: None })),
        }
    }
    /// Take the surface acquired ahead, if any (late-acquire frame)
    pub fn take_pending(&mut self) -> Option<Out> {
        match self { Target::Window(w) => w.pending.take().map(|t| Out { view: w.view_of(&t), surf: Some(t) }), Target::Headless(_) => None }
    }
    /// Acquire the next frame's surface ahead (window surface only; no-op if already held)
    pub fn acquire_ahead(&mut self, device: &wgpu::Device) {
        if let Target::Window(w) = self { if w.pending.is_none() { if let Ok(t) = w.get(device) { w.pending = t; } } }
    }
    pub fn texture<'a>(&'a self, out: &'a Out) -> &'a wgpu::Texture {
        match (self, &out.surf) { (_, Some(t)) => &t.texture, (Target::Headless(h), None) => &h.tex, (Target::Window(_), None) => unreachable!("window target without a surface texture") }
    }
    pub fn present(&mut self, queue: &wgpu::Queue, out: Out) {
        if let (Target::Window(w), Some(t)) = (self, out.surf) { queue.present(t); w.last_present = Instant::now(); }
    }
    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        match self {
            Target::Window(t) => { t.config.width = w; t.config.height = h; t.surface.configure(device, &t.config); }
            Target::Headless(t) => { t.size = (w, h); t.tex = HeadlessTarget::make(device, t.size); t.view = t.tex.create_view(&Default::default()); }
        }
    }
}
