/// Open the wgpu device. Select with WGPU_BACKEND=dx12|vulkan|metal (on Windows the default is often Vulkan)
pub fn instance(pick: Option<wgpu::Backends>) -> wgpu::Instance {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
    d.backends = pick.or_else(wgpu::Backends::from_env).unwrap_or(wgpu::Backends::PRIMARY);
        // Backend options come from environment variables (WGPU_DX12_COMPILER=dxc: compile DX12 shaders with DXC. The default FXC makes pipeline creation very slow; needs dxcompiler.dll and dxil.dll)
    d.backend_options = wgpu::BackendOptions::from_env_or_default();
    wgpu::Instance::new(d)
}

/// High-performance adapter, device and queue. If surface is given, only adapters that can draw to it. Timestamps (TIMESTAMP_QUERY) are enabled when supported
pub fn open(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>, exit_on_error: bool) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), crate::Error> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: surface, force_fallback_adapter: false, apply_limit_buckets: false }))
        .map_err(crate::Error::NoAdapter)?;
    let want = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::TEXTURE_COMPRESSION_BC
        | wgpu::Features::TEXTURE_COMPRESSION_ASTC;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: None, default_queue: wgpu::QueueDescriptor { label: None }, required_features: adapter.features() & want, required_limits: adapter.limits(), memory_hints: wgpu::MemoryHints::Performance, experimental_features: wgpu::ExperimentalFeatures::disabled(), trace: wgpu::Trace::Off }))
        .map_err(crate::Error::Device)?;
    device.on_uncaptured_error(std::sync::Arc::new(move |e| { if exit_on_error { eprintln!("wgpu error: {e:?}"); std::process::exit(3); } panic!("wgpu error: {e}"); }));
    Ok((adapter, device, queue))
}
