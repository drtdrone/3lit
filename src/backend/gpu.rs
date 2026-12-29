/// Open the wgpu device. Select with WGPU_BACKEND=dx12|vulkan|metal (on Windows the default is often Vulkan)
pub fn instance(pick: Option<wgpu::Backends>) -> wgpu::Instance {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
    d.backends = pick.or_else(wgpu::Backends::from_env).unwrap_or(wgpu::Backends::PRIMARY);
    // Backend options come from environment variables. On DX12 the default (Auto) uses DXC when dxcompiler.dll
    // (DirectXShaderCompiler v1.8.2502 or newer) can be loaded, e.g. placed beside the executable, else FXC.
    // FXC recompiles the large scene shader for every pipeline and makes scene upload take minutes.
    // A dxcompiler.dll older than v1.8.2502 makes DX12 instance creation fail instead of falling back.
    d.backend_options = wgpu::BackendOptions::from_env_or_default();
    wgpu::Instance::new(d)
}

/// High-performance adapter, device and queue. `rays` = with ray queries if the adapter has them (experimental in wgpu). If surface is given, only adapters that can draw to it. Timestamps (TIMESTAMP_QUERY) are enabled when supported
#[cfg(not(target_arch = "wasm32"))]
pub fn open(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>, exit_on_error: bool, rays: bool) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), crate::Error> {
    pollster::block_on(open_async(instance, surface, exit_on_error, rays))
}
/// `open` without blocking: in a browser the answers come only after control goes back to the event loop
pub(crate) async fn open_async(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>, exit_on_error: bool, rays: bool) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), crate::Error> {
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: surface, force_fallback_adapter: false, apply_limit_buckets: false }).await
        .map_err(crate::Error::NoAdapter)?;
    let want = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::TEXTURE_COMPRESSION_BC
        | wgpu::Features::TEXTURE_COMPRESSION_ASTC
        | wgpu::Features::RG11B10UFLOAT_RENDERABLE
        | if rays { wgpu::Features::EXPERIMENTAL_RAY_QUERY } else { wgpu::Features::empty() };
    // SAFETY: the token only states that the caller accepts bugs in unfinished wgpu features; it is taken only for the asked-for ray queries
    let experimental_features = if rays && adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() };
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor { label: None, default_queue: wgpu::QueueDescriptor { label: None }, required_features: adapter.features() & want, required_limits: adapter.limits(), memory_hints: wgpu::MemoryHints::Performance, experimental_features, trace: wgpu::Trace::Off }).await
        .map_err(crate::Error::Device)?;
    device.on_uncaptured_error(std::sync::Arc::new(move |e| { if exit_on_error { eprintln!("wgpu error: {e:?}"); std::process::exit(3); } panic!("wgpu error: {e}"); }));
    Ok((adapter, device, queue))
}

/// Which DX12 shader compiler wgpu will most likely use, for the startup info line.
/// wgpu does not report it, so this mirrors its choice: WGPU_DX12_COMPILER first, then Auto
/// (dxcompiler.dll beside the executable means DXC; otherwise FXC unless the DLL is on the DLL search path).
pub fn dx12_compiler_hint() -> String {
    if let Some(c) = wgpu::Dx12Compiler::from_env() {
        return match c {
            wgpu::Dx12Compiler::Fxc => "FXC (env)".into(),
            wgpu::Dx12Compiler::DynamicDxc { dxc_path } => format!("DXC {dxc_path} (env)"),
            wgpu::Dx12Compiler::StaticDxc => "static DXC (env)".into(),
            wgpu::Dx12Compiler::Auto => "auto (env)".into(),
        };
    }
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("dxcompiler.dll"))).is_some_and(|p| p.is_file());
    if beside { "DXC (dxcompiler.dll beside exe)".into() } else { "FXC (no dxcompiler.dll beside exe)".into() }
}
