//! Settings passed when creating the renderer. The renderer does not read environment variables (the caller fills in diagnostic switches here too).
use std::path::PathBuf;

/// vsync = sync to the display refresh (off = no rate limit), max_latency = frame latency, detail = detail materials, quality = quality tier name (quality.rs), scale = resolution scale
/// auto_latency = in a window locked to the display refresh, switch frame latency between 1 and 2 automatically (latency.rs; max_latency is the initial value)
/// exit_on_gpu_error = exit the process on an uncaught wgpu error (exit code 3, for apps). Off = panic (same as wgpu default)
/// ext = shader extension (ext.rs; none = renderer materials only)
/// max_joints = joint matrices all skinned parts share, 64 bytes each (no more than the device's largest storage buffer binding holds)
/// backends = GPU backends to use (e.g. wgpu::Backends::VULKAN, DX12, METAL). None = environment variable WGPU_BACKEND, or the platform default if that is unset
#[derive(Clone, Debug)]
pub struct Options { pub vsync: bool, pub max_latency: u32, pub auto_latency: bool, pub detail: bool, pub quality: String, pub scale: f32, pub tune: Tune, pub diag: Diag, pub exit_on_gpu_error: bool, pub ext: Option<crate::ext::ShaderExt>, pub backends: Option<wgpu::Backends>, pub max_joints: u32 }

impl Default for Options {
    fn default() -> Self { Options { vsync: false, max_latency: 1, auto_latency: false, detail: true, quality: "high".into(), scale: 1.0, tune: Tune::default(), diag: Diag::default(), exit_on_gpu_error: false, ext: None, backends: None, max_joints: 4096 } }
}

/// Feature switches and tuning values. Defaults are the normal behavior; off values are for comparison and measurement
#[derive(Clone, Debug)]
pub struct Tune {
    /// Frustum and shadow culling
    pub cull: bool,
    /// Depth pre-pass for alpha-cut materials
    pub cut_pre: bool,
    /// Cull instances that appear very small
    pub px_cull: bool,
    /// Build far LOD levels, switch screen error \[pixels\], normal weight when building LOD levels (1 unit of normal deviation = this length in m)
    pub lod: bool, pub lod_px: f32, pub lod_normal_weight: f32,
    /// Pipeline per material kind (off = shared pipeline)
    pub material_pipelines: bool,
    /// Short shader for standard materials that use nothing but colour, image, `ground` variation and sun, sky and dynamic light (no roughness or PBR
    /// maps, sand, panes, wire). It leaves out what the scene may do to every surface: sea and its bed, wet lines, banks, haze in the colour of the sky, the view from under water,
    /// ground tiles and shader extensions, so set it only for scenes without these. About half the time of the scene pass on an integrated GPU. Needs `material_pipelines`. Off by default
    pub plain_materials: bool,
    /// Draw blended (transparent) materials with blending (off = draw as opaque)
    pub blend: bool,
    /// Sun shadows
    pub shadows: bool,
    /// Sun shadows of solid parts that stand still by hardware ray tracing (exact at any distance), the rest by shadow maps as always. Read
    /// when the renderer is created; without the device feature it changes nothing (`Renderer::ray_shadows` tells, `set_ray_shadows` switches).
    /// For fast GPUs: it uses wgpu's experimental ray queries, more memory, and a share of a millisecond or more per frame. DX12 needs DXC
    pub ray_shadows: bool,
    /// Smallest redraw rate \[Hz\] of far sun shadow cascades 1 and 2. They are redrawn every 2nd and 4th frame at most often; when frames
    /// come faster, the period grows so each still redraws at least this often (0 = keep the fixed 2 and 4 frame periods). Static geometry
    /// looks the same; casters that move beyond the near cascade update their far shadow at this rate. Sun changes redraw all cascades at once
    pub shadow_far_hz: [f32; 2],
    /// Override quality values: MSAA, shadow map size, ground macro variation layer count
    pub msaa: Option<bool>, pub shadow_size: Option<u32>, pub macro_layers: Option<u32>,
    /// When drawing without a refresh rate limit, acquire the surface only just before the display is free (only when vsync is off); acquire the surface late (submit the scene first, then acquire)
    pub uncapped: bool, pub late_acquire: bool,
    /// Scene copy after opaque (also changed by set_scene_copy)
    pub scene_copy: bool,
    /// Temporal accumulation of clouds (off = use only the values ray-marched this frame)
    pub cloud_taa: bool,
    /// Draw opaque and shadow passes with render bundles + indirect arguments (passes/bundle.rs). Disabled if the device does not support INDIRECT_FIRST_INSTANCE.
    /// Off by default: on wgpu 24 Metal the bundles are re-encoded every frame and invisible draws are also run, so CPU cost is higher (see the measurement at the top of bundle.rs)
    pub bundles: bool,
    /// Clustered Forward+ compute light culling (off = per-pixel linear loop over all active lights, for A/B comparison)
    pub light_clusters: bool,
    /// Mode 0 PBR maps (normal, metallic-roughness, AO, emissive) and Cook-Torrance GGX specular (off = legacy Lambert-only)
    pub pbr: bool,
    /// Procedural sky IBL (prefiltered cubemap + GGX BRDF LUT) for Mode 0 PBR specular reflections (off = simple hemisphere approx)
    pub ibl: bool,
    /// GPU skeletal skinning in vertex shaders (off = draw skinned meshes in bind pose)
    pub skinning: bool,
    /// GPU bitonic depth sorting for particle systems with `Look::sort = true`
    pub particle_sort: bool,
    /// Depth-buffer scene collision for particle systems with `Forces::depth_collision != 0`
    pub particle_depth_collision: bool,
    /// Post-processing settings (HDR bloom, tone mapping, FXAA). All off by default for 100% backward compatibility
    pub post: Post,
    /// Store the HDR picture in `Rg11b10Ufloat` (4 bytes per pixel) instead of `Rgba16Float` (8), where the GPU can draw to it: half the memory and
    /// bandwidth of the scene target, for GPUs short of either. Costs quality: 6 bits of mantissa (5 for blue) band smooth skies, and where the
    /// GPU rounds down (Metal does) the picture gets a little darker. Read when the renderer is made, and only with `post` active then. Off by default
    pub compact_hdr: bool,
    /// Sort opaque draws front-to-back by distance to maximize Early-Z rejection of occluded PBR/clustered shading
    pub front_to_back: bool,
    /// Render large soft/mist particle systems (`Look::half_res = true`) at half resolution with depth-based bilateral upsampling
    pub half_res_mist: bool,
    /// Downsample `set_scene_copy(true)` color & depth buffers to half resolution (cuts copy bandwidth 4x at 1440p/Retina; default false for exact ShaderExt coordinates)
    pub half_res_scene_copy: bool,
    /// Screen-space reflection steps on water (also changed by `Renderer::set_water_ssr`; 0 = off; needs `scene_copy`)
    pub water_ssr: u32,
    /// Screen-space reflection steps on glossy opaque surfaces (also changed by `Renderer::set_glossy_ssr`; 0 = off; needs `scene_copy`)
    pub glossy_ssr: u32,
    /// Use GPU compute frustum culling + indirect drawing when supported by the adapter (off by default; safe fallback on WebGPU/WASM)
    pub gpu_cull: bool,
}

/// Post-processing tone mapping operator.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ToneMap {
    /// No tone mapping (linear values pass straight to the sRGB surface)
    #[default]
    None,
    /// Reinhard luminance compression
    Reinhard,
    /// ACES Filmic (Narkowicz approximation)
    Aces,
    /// AgX-inspired neutral filmic curve
    Agx,
}

/// Post-processing pipeline settings (all off by default).
/// Enabling any option routes the scene through an HDR target (`Rgba16Float`, or see `Tune::compact_hdr`) and runs Bloom -> ToneMap -> FXAA in the Blit pass.
#[derive(Clone, Copy, Debug)]
pub struct Post {
    pub tone_map: ToneMap,
    /// Linear exposure multiplier before tone mapping (default 1.0)
    pub exposure: f32,
    /// Bloom intensity (0.0 = off, typical 0.05..0.3)
    pub bloom: f32,
    /// Linear HDR brightness threshold where bloom starts (default 1.0)
    pub bloom_threshold: f32,
    /// Fast Approximate Anti-Aliasing (FXAA) on the final display output
    pub fxaa: bool,
}

impl Default for Post {
    fn default() -> Self {
        Self { tone_map: ToneMap::None, exposure: 1.0, bloom: 0.0, bloom_threshold: 1.0, fxaa: false }
    }
}

impl Post {
    /// True when any post-processing stage is enabled.
    pub fn active(&self) -> bool {
        self.tone_map != ToneMap::None || (self.exposure - 1.0).abs() > 1e-4 || self.bloom > 0.0 || self.fxaa
    }
}

impl Default for Tune {
    fn default() -> Self {
        Tune { cull: true, cut_pre: true, px_cull: true, lod: true, lod_px: 0.5, lod_normal_weight: 0.3, material_pipelines: true, plain_materials: false, blend: true, shadows: true, ray_shadows: false, shadow_far_hz: [30.0, 15.0],
            msaa: None, shadow_size: None, macro_layers: None, uncapped: true, late_acquire: false, scene_copy: false, cloud_taa: true, bundles: false, light_clusters: true, pbr: true, ibl: true, skinning: true, particle_sort: true, particle_depth_collision: true, post: Post::default(), compact_hdr: false,
            front_to_back: true, half_res_mist: true, half_res_scene_copy: false, water_ssr: 0, glossy_ssr: 0, gpu_cull: false }
    }
}

/// Diagnostics (all off by default): shader source replace (find text, replace text), exclude parts / keep one part only, print part statistics,
/// wait for the GPU every frame to measure latency, draw the scene pass repeatedly (keep the GPU busy), alpha-to-coverage, folder to save impostor images
#[derive(Clone, Debug, Default)]
pub struct Diag {
    /// Print status lines (grass and clouds on, impostor bake time), print slow cell uploads
    pub verbose: bool, pub upload_log: bool,
    pub wgsl_patches: Vec<(String, String)>,
    pub skip_parts: Vec<String>, pub only_part: Option<String>, pub part_stats: bool,
    pub gpu_sync: bool, pub bench_reps: u32, pub alpha_to_coverage: bool,
    pub impostor_dump: Option<PathBuf>,
}
