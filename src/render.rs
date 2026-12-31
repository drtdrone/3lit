// wgpu drawing layer. Device, surface and pipelines are created once; scene data (scene.rs) is uploaded to the GPU when the scene changes (set_scene).
// Draw calls = one instanced draw per part piece (part x material). No memory allocation inside a frame (except the command encoder).
// Outdoor scene: sun shadow map (follows the camera) → sky → scene, in that order. Overlay (2D UI) is the last pass of the same frame.
// Other files do not use wgpu types, so a later comparison with a direct Metal backend only needs this file replaced (overlay.rs is the exception).
use crate::lightpoints::Side;
use crate::scene::{Env, Scene, Vertex};
use crate::world::{PartDesc, PartId};
#[path = "groups.rs"]
mod groups;
pub use crate::passes::graph::{Pass, NPASS, PASSES};
use crate::passes::graph::GpuTimer;
use crate::backend::target::{HeadlessTarget, Out, Target, WindowTarget};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

const MSAA: u32 = 4;
pub(crate) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FrameU {
    pub(crate) view_proj: [[f32; 4]; 4], pub(crate) floor0: [f32; 4], pub(crate) vol0: [f32; 4], pub(crate) vols: [f32; 4], pub(crate) lamp: [f32; 4], pub(crate) detr: [f32; 4], pub(crate) dets: [f32; 4],
    pub(crate) sun_dir: [f32; 4], pub(crate) sun_col: [f32; 4], pub(crate) hemi_sky: [f32; 4], pub(crate) hemi_gnd: [f32; 4], pub(crate) fog: [f32; 4], pub(crate) fog_col: [f32; 4], pub(crate) cam: [f32; 4], pub(crate) cam_fwd: [f32; 4],
    pub(crate) zenith: [f32; 4], pub(crate) horizon: [f32; 4], pub(crate) sun_disc: [f32; 4], pub(crate) cloud: [f32; 4], pub(crate) macro_lo: [f32; 4], pub(crate) macro_hi: [f32; 4],
    pub(crate) shadow_vp: [[f32; 4]; 4], pub(crate) inv_vp: [[f32; 4]; 4], pub(crate) shadow_px: [f32; 4], pub(crate) water: [f32; 4], pub(crate) water2: [f32; 4],
    pub(crate) shadow_vp2: [[f32; 4]; 4], pub(crate) shadow_px2: [f32; 4],
    pub(crate) shadow_vp3: [[f32; 4]; 4], pub(crate) shadow_px3: [f32; 4],
    pub(crate) lights: [[[f32; 4]; 4]; MAX_LIGHTS], pub(crate) nlight: [f32; 4],
    /// Spot shadow cameras; shadow maps: (1 / size of a spot map, sky reflections on, 0, 0)
    pub(crate) spot_vp: [[[f32; 4]; 4]; SPOT_SHADOWS], pub(crate) maps: [f32; 4],
    /// Reflections: (ground albedo, ground z), (single origin, mode 0 sky only / 1 ground / 2 ground from the single origin)
    pub(crate) refl: [f32; 4], pub(crate) refl2: [f32; 4],
    /// Reflection probes: (probes usable, highest roughness mip, 0, capture face pixels per screen pixel; 0 outside a capture)
    pub(crate) probe: [f32; 4],
    /// Glow channel gains (`Renderer::set_glow_gain`): channel c at glow[c / 4][c % 4]; channel 0 is always 1
    pub(crate) glow: [[f32; 4]; 4],
    /// Night sky (`Env::night`): (night_w, stars, mag_limit, milky_way), (glow, star_grid), (city_glow, star_density), (mag_min, mag_max, 0, 0), sky_rot rows,
    /// (moon_pos, moon_k), (moon_color, radius m), (direction toward the sun lighting the moon, lit fraction), (moon x axis, in air), (moon z axis, map scale or 0)
    pub(crate) night: [[f32; 4]; 12],
    /// Glossy screen-space reflections: camera of the frame held in the scene copy, (steps or 0, 0, 0, 0)
    pub(crate) hist_vp: [[f32; 4]; 4], pub(crate) hist: [f32; 4],
    /// Detail shadow map (`Renderer::set_shadow_detail`): sun camera, (normal bias m, depth bias, on, 0)
    pub(crate) detail_vp: [[f32; 4]; 4], pub(crate) detail: [f32; 4],
    /// Planar water reflection: plane mirrored (unit normal, distance from the origin), camera of the mirrored picture
    pub(crate) water_plane: [f32; 4], pub(crate) refl_vp: [[f32; 4]; 4],
    /// Open sea (`Renderer::set_sea`)
    pub(crate) sea: crate::sea::SeaU,
    /// Mud in rivers (`Renderer::set_river_mud`): colour, how much
    pub(crate) river_mud: [f32; 4],
    /// Camera below the water (`Renderer::set_underwater`): (light lost per metre of depth, 1 + shafts; 0 = off), (light scattered at the
    /// surface, its height), (light lost along the line of sight, height of the waves)
    pub(crate) under: [[f32; 4]; 3],
    pub(crate) rays: [f32; 4],
}
/// Shadowed spot lights per frame (layers of the spot shadow maps)
pub const SPOT_SHADOWS: usize = 4;
/// Glow channels (`Material::glow_ch`, `Renderer::set_glow_gain`), channel 0 = not on a channel
pub const GLOW_CHANNELS: usize = 16;
/// Layer of the detail shadow map in the spot shadow maps (after the spot lights; same pipelines and camera buffer)
pub(crate) const DETAIL_TILE: usize = SPOT_SHADOWS;
/// Culling views: main, sun near, sun mid, sun far, then one per spot shadow, then the detail shadow map
pub(crate) const VIEWS: usize = 4 + SPOT_SHADOWS + 1;
/// Views that can be drawn without spot shadows: main, three sun cascades, detail shadow map (room in the visible-instance buffer)
const VIEWS_NO_SPOT: usize = 5;
/// Dynamic lights drawn per frame (the nearest and brightest when more are set). Culled per 3D frustum cluster in `passes::lights`
pub const MAX_LIGHTS: usize = 128;
/// Per-scene (shader) extension resources
enum ExtRes { Buf(wgpu::Buffer), Tex(wgpu::TextureView) }
/// Scene resources of the frame bind group, kept so the group can be rebuilt when the fixed-light shadow cache changes
pub(crate) struct FrameRes { views: Vec<(u32, wgpu::TextureView)>, ext: Vec<ExtRes> }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MatU { base: [f32; 4], emissive: [f32; 4], flags: [f32; 4], photo: [f32; 4], extra: [f32; 4], imp: [f32; 4], ext: [[f32; 4]; 22], dith: [f32; 4], pbr: [f32; 4], pbr_uv: [f32; 4], skin: [u32; 4], pane: [f32; 4], wire: [f32; 4] }
/// Joint palettes of one part: `palettes` poses of `joints` matrices each from `off` on
#[derive(Clone, Copy)]
pub(crate) struct SkinGpu { off: u32, joints: u32, palettes: u32 }
impl SkinGpu { fn range(&self) -> (u32, u32) { (self.off, self.joints * self.palettes) } }
/// Places in the instance record (`PartGpu::data`) that the matrix leaves free, its bottom row being 0: the joint palette number (`m0.w`) and two
/// values for shader extensions (`m1.w`, `m2.w`)
const INST_PALETTE: usize = 3;
const INST_VALUES: [usize; 2] = [7, 11];
/// Write a matrix into an instance record and leave those values alone
fn put_mat(d: &mut [f32; 20], m: &Mat4) { for (k, x) in m.to_cols_array().iter().enumerate() { if k != INST_PALETTE && !INST_VALUES.contains(&k) { d[k] = *x; } } }
/// Byte offset of FrameU::shadow_vp (used to update cascade 2/3 shadow uniforms with 64 bytes instead of ~10 KB)
const SHADOW_VP_OFF: u64 = std::mem::offset_of!(FrameU, shadow_vp) as u64;

/// sRGB and linear views of one uploaded mipmapped RGBA8 texture (zero extra GPU memory).
#[derive(Clone)]
pub(crate) struct ImgView { pub(crate) srgb: wgpu::TextureView, pub(crate) lin: wgpu::TextureView }
impl ImgView {
    pub(crate) fn from_tex(t: &wgpu::Texture) -> Self {
        Self {
            srgb: t.create_view(&Default::default()),
            lin: t.create_view(&wgpu::TextureViewDescriptor { format: Some(wgpu::TextureFormat::Rgba8Unorm), ..Default::default() }),
        }
    }
}
/// Byte offset of MatU::dith (rewritten in place by set_group_dither)
const DITH_OFF: u64 = std::mem::offset_of!(MatU, dith) as u64;
/// Full screen-door range (no dithering)
const DITH_ALL: [f32; 2] = [0.0, 1.0];

/// Depth-test pull-forward per priority layer (fraction of distance). Visible position is unchanged; only depth moves.
/// A fixed bias (polygonOffset, lifting off the ground) becomes smaller than depth error and terrain LOD error with distance and z-fights again, so it is proportional to distance.
/// Layer 1 = 0.1 % (1 cm at 10 m, 10 cm at 100 m), plus 0.05 % per extra layer. Objects touching the surface from inside by that much (under a wheel on a road, base of a post in soil)
/// get hidden, so keep it small (at 0.2 % the bases of solar panel posts looked cut off by the soil)
fn layer_pull(layer: u8) -> f32 { if layer == 0 { 0.0 } else { 0.001 + 0.0005 * (layer - 1) as f32 } }

/// Pipeline kinds: opaque (back-face cull / double-sided and alpha-cut), decal, blended film (alpha / additive)
const P_OPAQUE: usize = 0; const P_DOUBLE: usize = 1; pub(crate) const P_CUT: usize = 2; const P_DECAL: usize = 3; pub(crate) const P_BLEND: usize = 4; const P_ADD: usize = 5;
/// Instances and culling data of one part. Each frame only visible instances are gathered into the vis buffer and drawn (if all are visible, the original buffer is used as is)
pub(crate) struct PartGpu {
    /// Handle generation (new on each upload, 0 when removed): rejects stale PartIds
    pub(crate) gen: u32,
    pub(crate) name: String,
    /// Bounding sphere in part space (recomputed when instances change)
    pub(crate) lsph: [f32; 4],
    /// Half size of the part's box around that centre
    pub(crate) half: Vec3,
    pub(crate) buf: wgpu::Buffer,
    pub(crate) data: Vec<[f32; 20]>,
    /// Per-instance world bounding sphere (center, radius)
    pub(crate) sph: Vec<[f32; 4]>,
    /// Per-instance scale (converts LOD error to world length)
    pub(crate) scl: Vec<f32>,
    /// Instance matrices at scene upload (the app uses them as rail car / vehicle reference matrices)
    pub(crate) base: Vec<Mat4>,
    /// LOD meshes: per LOD level, geometric error in part space \[m\] (level 0 = original, 0) and triangle count
    pub(crate) lod_err: Vec<f32>,
    /// Bit l set: level l keeps only the shape (Part::lod_shape shifted by one, level 0 = original)
    pub(crate) lod_shape: u32,
    pub(crate) lod_tris: Vec<u64>,
    /// LOD level chosen per instance this frame, and front-to-back sort slots (preallocated)
    pub(crate) lv: Vec<u8>,
    pub(crate) keys: Vec<(f32, u32)>,
    /// If there are blended/additive materials, instances go back-to-front (usual transparency sort); far = largest distance² among visible instances
    pub(crate) blend: bool,
    /// Instances have been changed: the part buffer (buf) is not updated; always draw from the visible-instance buffer (vis_buf).
    /// Calling write_buffer per moving part makes wgpu create an upload buffer per call, costing 1~2 ms per frame on DX12 (traffic, aircraft)
    pub(crate) moving: bool,
    pub(crate) far: f32,
    /// Surface of the open sea: drawn before all other blended parts (it writes depth)
    pub(crate) sea: bool,
    /// Screen-door range [lo, hi) asked for this part (set_group_dither)
    pub(crate) dith: [f32; 2],
    /// Has pieces drawn on screen (shadow-only parts are not counted as drawn)
    pub(crate) show: bool,
    /// This frame, per LOD level (main view, shadow, far shadow): (start in vis buffer, count, original buffer as is)
    pub(crate) vis: Vec<[(u32, u32, bool); VIEWS]>,
    /// Joint palettes in `Renderer::joint_buf`, if skinned
    pub(crate) skin: Option<SkinGpu>,
    /// Instances grouped into grid cells for per-view culling
    pub(crate) cl: crate::cull::visibility::Clusters,
    /// Some piece casts shadows (otherwise shadow views are skipped)
    pub(crate) cast: bool,
    /// Sun shadows by rays (rays.rs): has pieces fit for it, all its casting pieces are; its built mesh; traced now, so the sun maps leave those pieces out
    pub(crate) ray: bool, pub(crate) ray_all: bool, pub(crate) blas: Option<wgpu::Blas>, pub(crate) rayed: bool,
    /// Flat pieces of its water surfaces (empty for other parts)
    pub(crate) water: Vec<crate::passes::water_refl::Patch>,
}
impl PartGpu {
    /// Whether every instance lies below height z \[m\] (its box, so wide flat parts such as water count by their surface)
    pub(crate) fn below(&self, z: f32) -> bool {
        let h = self.half;
        self.data.iter().zip(&self.sph).all(|(d, s)| s[2] + d[2].abs() * h.x + d[6].abs() * h.y + d[10].abs() * h.z < z)
    }
}

/// Parts that get LOD meshes: high triangle count per part and high in total across the scene (e.g. many repeated loads, barrels, boxes).
/// Including small parts makes stacked layered surfaces (a guard's black band is a tube 2 mm thicker than the yellow tube) thinner than the LOD error, so the pattern changes


pub(crate) struct Draw { pub(crate) vb: wgpu::Buffer, pub(crate) lods: Vec<(wgpu::Buffer, u32)>, pub(crate) inst: usize, pub(crate) mat: std::sync::Arc<crate::materials::Mat>, pub(crate) pipe: usize, pub(crate) cast: bool, /** Casts and is solid (no holes, not turned to the viewer): may go to the rays */ pub(crate) ray: bool, pub(crate) show: bool, /** Per-material-kind pipeline (index in spec); if None, the shared one in pipes */ pub(crate) pso: Option<usize>,
    /// Screen-door range written to the material, and whether the dithered pipeline variant is used (then `mat` belongs to this draw alone)
    pub(crate) dr: [f32; 2], pub(crate) dith: bool,
    /// Blends in display space (Material::display): drawn in the display pass, not in blend_order
    pub(crate) disp: bool }

impl Draw {
    /// Order of the draw list: pipeline kinds, then equal materials together (transparent kinds keep upload order, which settles ties when blending)
    fn order(&self) -> (usize, Option<usize>, u32) { (self.pipe, self.pso, if self.pipe < P_BLEND { self.mat.id } else { 0 }) }
}

pub use crate::options::{Diag, Options, Post, ToneMap, Tune};

/// Camera passed each frame (ENU). focus = shadow box center (usually the followed target)
pub struct View { pub view_proj: Mat4, pub eye: Vec3, pub fwd: Vec3, pub focus: Vec3, pub fov_y: f32 }

/// What to overlay in one frame (2D such as menus and OSD). Contract is at the top of the overlay module
pub use crate::overlay::Frame as Ui;

pub(crate) struct SceneGpu {
    pub(crate) frame_u: FrameU,
    pub(crate) frame_buf: wgpu::Buffer,
    pub(crate) frame_bg: wgpu::BindGroup,
    pub(crate) frame_res: FrameRes,
    /// Bumped when parts are added or removed or a part starts to move (the fixed-light shadow cache is redrawn)
    pub(crate) rev: u64,
    /// True once all sun shadow cascades have been initialized (enables time-sliced far cascade updates)
    pub(crate) shadow_init: bool,
    pub(crate) cull_bg: wgpu::BindGroup,
    pub(crate) shadow_bg: wgpu::BindGroup,
    pub(crate) parts: Vec<PartGpu>,
    pub(crate) vis_buf: wgpu::Buffer,
    pub(crate) scratch: Vec<[f32; 20]>,
    pub(crate) draws: Vec<Draw>,
    /// Opaque draw order (re-sorted front-to-back every frame when `Tune::front_to_back` is enabled)
    pub(crate) opaque_order: Vec<usize>,
    /// Blended/additive draw order (re-sorted far-to-near every frame)
    pub(crate) blend_order: Vec<usize>,
    /// Display-space blended draws (Material::display), drawn far-to-near in the display pass after everything else
    pub(crate) disp_order: Vec<usize>,
    pub(crate) outdoor: bool,
    /// Shadow maps: one layer per sun cascade; one layer per spot light and the detail map. Size of a spot layer, spot shadows this frame
    pub(crate) sun_maps: Vec<wgpu::TextureView>, pub(crate) spot_maps: Vec<wgpu::TextureView>, pub(crate) spot_t: u32, pub(crate) spots: u32,
    pub(crate) shadow: Option<(u32, f32, f32, f32, f32)>, // (size of one cascade, half-width, far, cascade 2 half-width (0 = none), cascade 3 half-width (0 = none))
    /// Scene values for the 2nd and 3rd shadow cascade passes (copies with only shadow_vp switched)
    pub(crate) frame_buf2: wgpu::Buffer,
    pub(crate) shadow_bg2: wgpu::BindGroup,
    pub(crate) frame_buf3: wgpu::Buffer,
    pub(crate) shadow_bg3: wgpu::BindGroup,
    /// Opaque and shadow render bundles (None when parts, draws or the screen target change → rebuilt next frame)
    pub(crate) bundles: Option<crate::passes::bundle::Bundles>,
}

pub struct Renderer {
    /// Images by number (`add_image`)
    shared: Vec<Option<ImgView>>,
    /// Draw target: window surface (including display-sync and late acquire) or windowless image
    target: Target,
    device: wgpu::Device,
    queue: wgpu::Queue,
    frame_bgl: wgpu::BindGroupLayout,
    /// Cell group streaming (groups.rs), fallback 1×1 textures (sRGB white, linear white, flat tangent normal)
    groups: groups::Groups, white: wgpu::TextureView, white_lin: wgpu::TextureView, flat_nrm: wgpu::TextureView,
    /// Tile of wind ripples (`sea::ripples`), made with the first lake
    ripples: Option<wgpu::TextureView>,
    mipgen: crate::passes::mip::MipGen,
    /// Shader extension: resource layout, how blend passes draw, renderer + extension WGSL (grass shader is appended too)
    ext_bind: Vec<crate::ext::ExtBinding>, ext_blend: Vec<u8>, shader_src: String,
    mat_bgl: wgpu::BindGroupLayout,
    mats: crate::materials::Materials,
    uploads: crate::uploads::Uploads,
    /// Shared pipelines (14: kind × outdoor/indoor, then the two alpha-cut depth pre-pass ones), built on first use: under DX12 FXC
    /// each takes seconds, and with per-material pipelines on most maps need only the alpha-cut ones
    /// `spec`: per-material-kind pipelines (MODE and GROUND fixed), `spec_of`: key → index in it.
    /// `dpipes`, `dspec`: dithered variants (DITHER = 1) of both, built on first use by set_group_dither.
    /// `disp_pipes`: display-space variants (DISPLAY = 1, non-sRGB target) of blended and additive pipelines: [blend, add] outdoor, then indoor; built on first use
    dry: crate::wet::PipeSet,
    /// The same for views from below the water, made from what `pipe_ids` lists (everything put in `dry`, in order)
    wet: crate::wet::Wet, pipe_ids: Vec<PipeId>,
    kit: PipeKit,
    spec_of: crate::wet::SpecOf,
    /// The extension leaves the part coordinates of standard materials alone (ext::lean)
    ext_lean: bool,
    /// (pipe, pso) pairs that newly need a dithered variant (scratch, kept to avoid allocation)
    dith_need: Vec<(usize, Option<usize>)>,
    shadow_pipe: wgpu::RenderPipeline,
    shadow_opaque_pipe: wgpu::RenderPipeline,
    s_lin: wgpu::Sampler,
    s_rep: wgpu::Sampler,
    s_cmp: wgpu::Sampler,
    tg: Targets,
    blit_pipe: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    /// Scene copy bind group layout (group 2 of the scene pipeline), copy enabled (set_scene_copy, NATIVE_GRAB)
    grab_bgl: wgpu::BindGroupLayout,
    grab: bool,
    /// Ray-traced sun shadows, if the device was opened for them
    rays: Option<crate::rays::Rays>,
    scene: Option<SceneGpu>,
    ov: crate::overlay::Painter,
    detail: bool,
    pub info: String,
    clear: [f64; 3],
    cull: bool,
    lod_px: f32,
    tune: Tune,
    diag: Diag,
    /// Dynamic lights from set_lights and the per-frame selection scratch (no allocation in frame)
    /// Dynamic lights, then the baked lights (`set_baked_lights`) from index `n_dyn` on
    /// Dynamic lights [0, n_dyn), fixed lights with cached shadows [n_dyn, n_dyn + n_fix) (`set_fixed_lights`), then baked lights (`set_baked_lights`)
    lights: Vec<crate::scene::Light>, n_dyn: usize, n_fix: usize, light_pick: Vec<(f32, u32)>,
    /// Cached fixed-light shadow maps and the fixed lights that have a layer (spot, `shadow`)
    fix: crate::passes::fixed_shadow::FixedShadows, fix_lights_shadowed: Vec<u32>,
    /// Reflection probes (set_probes) and their prefilter pipeline
    probe_kit: crate::passes::probes::Kit, probes: crate::passes::probes::Probes,
    /// Probe faces captured per frame (set_probe_budget)
    probe_budget: usize,
    /// Capture probes again by themselves when the light changed (set_probe_auto)
    probe_auto: bool,
    /// Glow channel gains (set_glow_gain), kept across scenes
    glow: [[f32; 4]; 4],
    /// Mud in rivers (`set_river_mud`)
    river_mud: [f32; 4],
    refl: crate::scene::Reflections,
    /// Optional water surface height [m] for shoreline/piling/rock wetness darkening & gloss (`set_wetness_level`)
    wetness: Option<f32>,
    /// Optional half-res planar water reflection: a plane height [m] (`set_water_reflection`) or the water in view (`set_water_reflection_auto`)
    water_refl: Option<crate::passes::water_refl::Mirror>,
    water_refl_tex: Option<crate::passes::water_refl::WaterRefl>,
    refl_dummy_v: wgpu::TextureView,
    /// Moon surface map (`set_moon_map`): texture, view (binding 30) and 1 / mean brightness (0 = none)
    moon_tex: wgpu::Texture, moon_view: wgpu::TextureView, moon_scale: f32,
    /// Still water next to the sea (`Sea::mask`, binding 32)
    sea_grids: crate::sea::Grids,
    dummy_scene_bg: wgpu::BindGroup,
    /// Spot shadow pass: pipeline, per-tile camera buffer (256-byte slots, dynamic offset) and its bind group; spot_req = some light asks for shadows
    spot_pipe: wgpu::RenderPipeline, spot_opaque_pipe: wgpu::RenderPipeline, spot_buf: wgpu::Buffer, spot_bg: wgpu::BindGroup, spot_req: bool,
    /// Clustered Forward+ compute light culling pass and cluster tables (bound at group 0 bindings 21-22)
    light_culler: crate::passes::lights::LightCuller,
    /// Skeletal skinning joint matrix palette (bound at group 0 binding 23 in vertex stage)
    joint_buf: wgpu::Buffer, joints: crate::joints::JointPool,
    /// Alpha-cut material depth pre-pass
    cut_pre: bool,
    px_cull: bool,
    /// (instance count, triangle count) drawn in the main view last frame
    pub drawn: (u32, u64),
    pub quality: crate::quality::Quality,
    /// Flight view GPU time \[ms\] (shadow pass start ~ end of last scene pass, arrives a few frames late). NaN if not measurable
    pub gpu_ms: f32,
    /// Per-pass GPU time \[ms\] (PASSES order, NaN for passes not drawn)
    pub gpu_pass: [f32; NPASS],
    /// Diagnostics: accumulated CPU time per frame stage \[ms\] (surface acquire, select/sort/upload, draw commands, submit, present)
    pub prof: [f64; 5],
    frame_n: u32,
    /// Far shadow cascade slicing: last frame start, smoothed frame interval \[s\], frames since cascades 1 and 2 were drawn
    sh_clock: Option<web_time::Instant>, sh_dt: f32, sh_age: [u32; 2],
    /// Automatic frame latency (Options::auto_latency, runs only on windows tied to display sync)
    auto_lat: Option<crate::latency::AutoLatency>,
    /// Ground height for the far shadow cascade (provided by the app; focus height if absent)
    shadow_ground: Option<f32>,
    /// Detail shadow map: (center, half width \[m\])
    shadow_detail: Option<([f32; 3], f32)>,
    /// Frames queued on the GPU: the surface is not waited on, so cap at 2 to keep the CPU from running ahead and growing the queue
    inflight: Arc<std::sync::atomic::AtomicU32>,
    /// Volumetric cloud layer (src/clouds.rs). Outdoor scenes with clouds only
    clouds: Option<crate::clouds::Clouds>,
    /// Tree impostor baking (created on first use)
    imp: Option<crate::passes::impostor::ImpostorBaker>,
    /// Grass near layer (src/grass.rs). Scenes with grass fields, quality tier medium or higher
    grass: Option<crate::grass::Grass>,
    /// GPU particle systems (src/particles.rs), independent of the scene
    particles: crate::particles::Particles,
    points: crate::lightpoints::LightPoints,
    pools: crate::lightpools::LightPools,
    /// Previous frame's main camera view-projection (for particle scene depth-buffer collision)
    prev_vp: Option<Mat4>,
    /// Camera of the picture the scene copy holds from the last frame (None = nothing usable: first frame, new targets or scene)
    hist_vp: Option<Mat4>,
    sea: Option<crate::sea::SeaState>,
    /// Water of the caller (`set_underwater`)
    under: Option<crate::underwater::Underwater>,
    /// Water shader values: (time s, wind x, wind y \[m/s, ENU\]) — set by the caller every frame
    pub water: [f32; 3],
    /// Cloud drift \[m\]: mean wind x 2 accumulated over frame time. (accumulated drift, smoothed wind, previous time)
    cloud_flow: ([f32; 2], [f32; 2], f32),
    /// Part handle generation counter (incremented on each part upload)
    gen_n: u32,
    /// Latency measurement (NATIVE_LAT): time input was read, and every 8 frames the time to that frame's GPU end \[ms\]
    pub lat_in: Option<web_time::Instant>,
    pub lat: Vec<f32>,
    lat_n: u32,
    timer: Option<GpuTimer>,
    /// Post-processing & MSAA depth resolve pass (passes/post.rs)
    post: crate::passes::post::PostPass,
    /// Procedural sky IBL cubemap + GGX BRDF LUT (passes/ibl.rs)
    ibl: crate::passes::ibl::IblPass,
    /// Lazy half-res particle/mist offscreen pass + depth-aware bilateral upsample (passes/half_res.rs)
    half_res: Option<crate::passes::half_res::HalfResPass>,
    /// Scene draw target format (Rgba16Float or `Tune::compact_hdr` when HDR post-processing is enabled at startup, else surface format)
    scene_fmt: wgpu::TextureFormat,
    /// Live screens (screens.rs)
    screens: crate::screens::Screens,
    /// Resolution scale (0.5~1), device scale (Retina 2), scene draw size
    scale: f32,
    dpr: f32,
    rsize: (u32, u32),
}

/// Scene draw target: with MSAA, multisample color + depth. If the scene size differs from the surface, draw to a single-sample image (off) then stretch to the surface
struct Targets { ms: Option<wgpu::TextureView>,
    /// Non-sRGB views of ms and off (display-space blending pass)
    ms_u: Option<wgpu::TextureView>, off_u: Option<wgpu::TextureView>,
    depth: wgpu::TextureView, off: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    /// When scene copy is on: drawn targets (color off, depth) and copies (color, depth)
    grab: Option<GrabTex>,
    /// group(2) scene copy (when off, a 1-pixel empty texture)
    scene_bg: wgpu::BindGroup }
struct GrabTex { color: wgpu::Texture, depth: wgpu::Texture, color_copy: wgpu::Texture, color_copy_v: wgpu::TextureView, depth_copy: wgpu::Texture, depth_copy_v: wgpu::TextureView, msaa_depth_bg: Option<wgpu::BindGroup>, half_copy_bg: Option<wgpu::BindGroup> }

/// What is needed to build scene pipelines (per-material pipelines are added at scene upload)
#[derive(Clone)]
pub(crate) struct PipeKit { shader: wgpu::ShaderModule, layout: wgpu::PipelineLayout, format: wgpu::TextureFormat, msaa: u32, a2c: bool, /** For views from below the water (wet.rs) */ wet: bool }
impl PipeKit { pub(crate) fn wet(&self) -> Self { Self { wet: true, ..self.clone() } } }

/// k: 0..6 outdoor variants, 6..12 indoor variants (same order), 12 = alpha-cut material depth pre-pass (no color), 13 = color only for pixels equal to that depth (outdoor).
/// consts: shader pipeline constants (MODE and GROUND = fixed material kind; empty reads material values at runtime)
/// (pipe index, MODE, GROUND, lean: the vertex shader hands over no part coordinates and image offset)
pub(crate) type SpecKey = (usize, i32, i32, bool, bool);
fn spec_consts(key: SpecKey) -> [(&'static str, f64); 3] {
    [("MODE", key.1 as f64), ("GROUND", key.2 as f64), ("PLAIN", key.4 as u8 as f64)]
}
/// A scene pipeline built on demand. Key as in Renderer::spec_key. Spec sorts before FadeSpec, which needs its index
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PipeId {
    /// Compiled per material kind, or shared (the k of make_pipe)
    Spec(SpecKey), Base(usize),
    /// Draws in display space (blended, added; indoors + 6)
    Display(usize),
    /// Screen-door variants of Spec and Base (set_group_dither)
    FadeSpec(SpecKey), FadeBase(usize),
}
impl PipeId {
    pub(crate) fn make(self, device: &wgpu::Device, kit: &PipeKit) -> wgpu::RenderPipeline {
        const ON: (&str, f64) = ("DITHER", 1.0);
        match self {
            PipeId::Spec(k) => make_pipe(device, kit, k.0, k.3, &spec_consts(k)),
            PipeId::Base(k) => make_pipe(device, kit, k, false, &[]),
            PipeId::Display(k) => make_pipe(device, &PipeKit { format: kit.format.remove_srgb_suffix(), ..kit.clone() }, k, false, &[("DISPLAY", 1.0)]),
            PipeId::FadeSpec(k) => { let c = spec_consts(k); make_pipe(device, kit, k.0, k.3, &[c[0], c[1], c[2], ON]) }
            PipeId::FadeBase(k) => make_pipe(device, kit, k, false, &[ON]),
        }
    }
    /// Build all at once, a thread each. `step` is called after each one
    fn make_all(ids: &[PipeId], device: &wgpu::Device, kit: &PipeKit, step: &(dyn Fn() + Sync)) -> Vec<(PipeId, wgpu::RenderPipeline)> {
        // A browser compiles pipelines on threads of its own and gives wasm none
        #[cfg(target_arch = "wasm32")]
        return ids.iter().map(|&id| { let p = id.make(device, kit); step(); (id, p) }).collect();
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|sc| {
            let hs: Vec<_> = ids.iter().map(|&id| sc.spawn(move || { let p = id.make(device, kit); step(); (id, p) })).collect();
            hs.into_iter().map(|h| h.join().expect("pipeline build")).collect()
        })
    }
}
/// What will be drawn beyond the scene itself, so that Renderer::warm_with can build the pipelines for it too
#[derive(Clone, Copy, Default)]
pub struct WarmExtra<'a> {
    /// Parts (only their materials count) that will fade by [`Renderer::set_group_dither`]: these need a second pipeline each
    pub fades: &'a [crate::scene::Part],
    /// An open sea will be set ([`Renderer::set_sea`])
    pub sea: bool,
}
/// The water a camera at `eye` looks through: what the caller set, else the open sea
fn water_over(set: &Option<crate::underwater::Underwater>, sea: &Option<crate::sea::SeaState>, eye: Vec3) -> Option<crate::underwater::Underwater> {
    set.filter(|w| eye.z < w.level).or_else(|| sea.as_ref().and_then(|s| s.under(eye)))
}
/// Height of a camera over the nearest water surface it may dive into, negative when it looks through `under`
fn over_water(under: &Option<crate::underwater::Underwater>, set: &Option<crate::underwater::Underwater>, sea: &Option<crate::sea::SeaState>, eye: Vec3) -> Option<f32> {
    if under.is_some() { return Some(-1.0); }
    set.iter().map(|w| w.level).chain(sea.iter().map(|s| s.sea.level)).map(|l| (eye.z - l).max(0.0)).min_by(f32::total_cmp)
}
pub(crate) fn make_sky(device: &wgpu::Device, kit: &PipeKit) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky"), layout: Some(&kit.layout),
        vertex: wgpu::VertexState { module: &kit.shader, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState { module: &kit.shader, entry_point: Some("fs_sky"), compilation_options: wgpu::PipelineCompilationOptions { constants: &[("WET", kit.wet as i32 as f64)], ..Default::default() }, targets: &[Some(wgpu::ColorTargetState { format: kit.format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
        multisample: wgpu::MultisampleState { count: kit.msaa, ..Default::default() }, multiview_mask: None, cache: None,
    })
}
fn make_pipe(device: &wgpu::Device, kit: &PipeKit, k: usize, lean: bool, consts: &[(&str, f64)]) -> wgpu::RenderPipeline {
    let consts = &[consts, &[("WET", kit.wet as i32 as f64)]].concat()[..];
    let vbl = [
            Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 7 => Float32x4, 9 => Float32x4] }),
            Some(wgpu::VertexBufferLayout { array_stride: 80, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 8 => Float32x4] }),
        ];
            // 12 = alpha-cut material depth pre-pass (no color), 13 = color only for pixels equal to that depth (outdoor)
            if k >= 12 {
                let pre = k == 12;
                return device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if pre { "cut-pre" } else { "cut-eq" }), layout: Some(&kit.layout),
                    vertex: wgpu::VertexState { module: &kit.shader, entry_point: Some("vs"), compilation_options: wgpu::PipelineCompilationOptions { constants: consts, zero_initialize_workgroup_memory: true }, buffers: &vbl },
                    fragment: Some(wgpu::FragmentState { module: &kit.shader, entry_point: Some(if pre { "fs_cut_pre" } else { "fs_cut_eq" }), compilation_options: wgpu::PipelineCompilationOptions { constants: consts, zero_initialize_workgroup_memory: true },
                        targets: &[Some(wgpu::ColorTargetState { format: kit.format, blend: None, write_mask: if pre { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL } })] }),
                    primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(pre), depth_compare: Some(if pre { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Equal }), stencil: Default::default(), bias: Default::default() }),
                    multisample: wgpu::MultisampleState { count: kit.msaa, mask: !0, alpha_to_coverage_enabled: false }, multiview_mask: None, cache: None,
                });
            }
            let (kind, indoor) = (k % 6, k >= 6);
            let a2c = kind == P_CUT && kit.msaa > 1 && kit.a2c;
            // The waves of the sea hide each other (mode 5 with ground)
            let sea = kind == P_BLEND && [("MODE", 5.0), ("GROUND", 1.0)].iter().all(|c| consts.contains(c));
            let blend = match kind { P_BLEND => Some(wgpu::BlendState::ALPHA_BLENDING), P_ADD => Some(wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::OVER }), _ => None };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(["opaque", "double", "cut", "decal", "blend", "add"][kind]), layout: Some(&kit.layout),
                vertex: wgpu::VertexState { module: &kit.shader, entry_point: Some(match (indoor, lean) { (false, false) => "vs", (false, true) => "vs_lean", (true, false) => "vs_in", (true, true) => "vs_in_lean" }), compilation_options: wgpu::PipelineCompilationOptions { constants: consts, zero_initialize_workgroup_memory: true }, buffers: &vbl },
                fragment: Some(wgpu::FragmentState { module: &kit.shader, entry_point: Some(match (indoor, kind == P_CUT, a2c) { (false, false, _) if lean => "fs_lean", (true, false, _) if lean => "fs_in_lean", (false, false, _) => "fs", (false, true, false) => "fs_cut", (false, true, true) => "fs_a2c", (true, false, _) => "fs_in", (true, true, false) => "fs_in_cut", (true, true, true) => "fs_in_a2c" }), compilation_options: wgpu::PipelineCompilationOptions { constants: consts, zero_initialize_workgroup_memory: true },
                    targets: &[Some(wgpu::ColorTargetState { format: kit.format, blend, write_mask: wgpu::ColorWrites::ALL })] }),
                primitive: wgpu::PrimitiveState { cull_mode: if kind == P_OPAQUE || kind == P_DECAL { Some(wgpu::Face::Back) } else { None }, ..Default::default() },
                // Reverse-Z (near 1, infinity 0). Decal: biased forward like polygon offset (+ direction because of reverse-Z)
                depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(blend.is_none() || sea), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(),
                    bias: if kind == P_DECAL { wgpu::DepthBiasState { constant: 4, slope_scale: 2.0, clamp: 0.0 } } else { Default::default() } }),
                multisample: wgpu::MultisampleState { count: kit.msaa, mask: !0, alpha_to_coverage_enabled: a2c }, multiview_mask: None, cache: None,
            })
        }

/// Most steps of a screen-space water reflection ray
const WATER_SSR_MAX: u32 = 64;

#[allow(clippy::too_many_arguments)]
/// grab = scene copy (works with or without MSAA): draw the scene to an offscreen single-sample (or MSAA-resolved) image so color and depth can be copied for refraction/soft particles
fn make_targets(device: &wgpu::Device, out_format: wgpu::TextureFormat, format: wgpu::TextureFormat, out_size: (u32, u32), rs: (u32, u32), msaa: u32, bgl: &wgpu::BindGroupLayout, smp: &wgpu::Sampler, late: bool, grab_bgl: &wgpu::BindGroupLayout, grab: bool, half_copy: bool, post_on: bool, post: &mut crate::passes::post::PostPass, refl_v: &wgpu::TextureView) -> Targets {
    let size = wgpu::Extent3d { width: rs.0, height: rs.1, depth_or_array_layers: 1 };
    // Colour targets also get a non-sRGB view format (display-space blending pass, Material::display)
    let vf = [format.remove_srgb_suffix()];
    let vf: &[wgpu::TextureFormat] = if format.has_srgb_suffix() { &vf } else { &[] };
    let tex = |f: wgpu::TextureFormat, label, n, usage, size| device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some(label), size, mip_level_count: 1, sample_count: n, dimension: wgpu::TextureDimension::D2, format: f, usage, view_formats: if f == format { vf } else { &[] } });
    let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let (cs, tb) = (wgpu::TextureUsages::COPY_SRC, wgpu::TextureUsages::TEXTURE_BINDING);
    let ms_t = (msaa > 1).then(|| tex(format, "msaa", msaa, ra, size));
    let (ms, ms_u) = (ms_t.as_ref().map(|t| t.create_view(&Default::default())), ms_t.as_ref().map(unorm_view));
    let depth_usage = if grab { if msaa > 1 { ra | tb } else { ra | cs | tb } } else if msaa == 1 { ra | tb } else { ra };
    let depth_tex = tex(DEPTH, "depth", msaa, depth_usage, size);
    let depth = depth_tex.create_view(&Default::default());
    let mut off_tex = None;
    let mut off_u = None;
    let need_off = late || rs != out_size || grab || post_on || format != out_format;
    let off = need_off.then(|| {
        let t = tex(format, "scene", 1, if grab { ra | tb | cs } else { ra | tb }, size);
        let v = t.create_view(&Default::default());
        off_u = Some(unorm_view(&t));
        off_tex = Some(t);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(smp) }] });
        (v, bg)
    });
    let do_half = grab && half_copy && msaa == 1;
    let csize = if do_half {
        wgpu::Extent3d { width: (rs.0 + 1) / 2, height: (rs.1 + 1) / 2, depth_or_array_layers: 1 }
    } else if grab { size } else {
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }
    };
    let cd = wgpu::TextureUsages::COPY_DST;
    let col_copy_usage = if do_half { tb | ra } else { tb | cd };
    let dep_copy_usage = if do_half || (grab && msaa > 1) { tb | cd | ra } else { tb | cd };
    let (color_copy, depth_copy) = (tex(format, "scene-copy", 1, col_copy_usage, csize), tex(DEPTH, "scene-depth-copy", 1, dep_copy_usage, csize));
    let color_copy_v = color_copy.create_view(&Default::default());
    let depth_copy_v = depth_copy.create_view(&Default::default());
    let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("scene-copy"), layout: grab_bgl, entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&color_copy_v) },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_copy_v) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(refl_v) }] });
    let msaa_depth_bg = (grab && msaa > 1).then(|| post.make_depth_resolve_bg(device, &depth));
    let half_copy_bg = do_half.then(|| {
        post.ensure_half_copy(device, format);
        let src_col = &off.as_ref().expect("scene copy texture").0;
        post.make_half_copy_bg(device, src_col, smp, &depth)
    });
    let grab = grab.then(|| GrabTex { color: off_tex.expect("scene copy texture"), depth: depth_tex, color_copy, color_copy_v, depth_copy, depth_copy_v, msaa_depth_bg, half_copy_bg });
    Targets { ms, ms_u, off_u, depth, off, grab, scene_bg }
}
/// Non-sRGB view of an sRGB colour target: blending on it happens on the stored (display) values
pub(crate) fn unorm_view(t: &wgpu::Texture) -> wgpu::TextureView { t.create_view(&wgpu::TextureViewDescriptor { format: Some(t.format().remove_srgb_suffix()), ..Default::default() }) }

/// Ground macro variation texture: 256², value noise octaves at 4, 8, 16, 32 cells, stretched to 0~1, sRGB texture.
/// Uses the same seed sequence (s = 7, x 16807 mod 2^31−1), starting after skipping the first values (4000 x 5 + 128) (matches the old pattern)
const MACRO_N: u32 = 256;
fn macro_rgba() -> Vec<u8> {
    let mut s: u64 = 7;
    let mut rnd = || { s = s * 16807 % 2147483647; s as f64 / 2147483647.0 };
    for _ in 0..20000 + 128 { rnd(); }
    let n = MACRO_N as usize;
    let mut val = vec![0f64; n * n];
    for (cells, amp) in [(4usize, 0.55), (8, 0.27), (16, 0.13), (32, 0.05)] {
        let grid: Vec<f64> = (0..cells * cells).map(|_| rnd()).collect();
        let at = |i: usize, j: usize| grid[(j % cells) * cells + i % cells];
        for y in 0..n { for x in 0..n {
            let (fx, fy) = (x as f64 / n as f64 * cells as f64, y as f64 / n as f64 * cells as f64);
            let (i, j) = (fx.floor() as usize, fy.floor() as usize);
            let (tx, ty) = (fx - i as f64, fy - j as f64);
            let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
            val[y * n + x] += amp * ((at(i, j) * (1.0 - sx) + at(i + 1, j) * sx) * (1.0 - sy) + (at(i, j + 1) * (1.0 - sx) + at(i + 1, j + 1) * sx) * sy);
        } }
    }
    let (lo, hi) = val.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
    let mut out = vec![255u8; n * n * 4];
    // Canvas images are uploaded flipped vertically (flipY): the canvas bottom row is v = 0
    for y in 0..n { for x in 0..n {
        let c = ((val[y * n + x] - lo) / (hi - lo).max(1e-12) * 255.0).round() as u8;
        let k = ((n - 1 - y) * n + x) * 4;
        out[k] = c; out[k + 1] = c; out[k + 2] = c;
    } }
    out
}

/// Stretch the scene image to surface size (linear filtering; sRGB texture, so blending happens in linear space)
const BLIT_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
struct O { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) k: u32) -> O {
  let q = vec2<f32>(f32((k << 1u) & 2u), f32(k & 2u));
  var o: O; o.p = vec4<f32>(q * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2<f32>(q.x, 1.0 - q.y); return o;
}
@fragment fn fs(i: O) -> @location(0) vec4<f32> { return textureSampleLevel(t, s, i.uv, 0.0); }
";

/// Renderer being created on another thread (Renderer::start_window)
/// Renderer creation stage (the caller shows it on the loading screen)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Device, Shaders, Ready }

/// Renderer creation progress: stage and done / total (pipelines). Updated by the creating thread
#[derive(Default)]
pub struct Progress { stage: std::sync::atomic::AtomicU8, done: std::sync::atomic::AtomicU32, total: std::sync::atomic::AtomicU32 }
impl Progress {
    pub fn get(&self) -> (Stage, u32, u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let st = match self.stage.load(Relaxed) { 0 => Stage::Device, 1 => Stage::Shaders, _ => Stage::Ready };
        (st, self.done.load(Relaxed), self.total.load(Relaxed))
    }
    fn set(&self, st: Stage, total: u32) { use std::sync::atomic::Ordering::Relaxed; self.done.store(0, Relaxed); self.total.store(total, Relaxed); self.stage.store(st as u8, Relaxed); }
    fn step(&self) { self.done.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}

#[cfg(not(target_arch = "wasm32"))]
struct Opened { adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, wt: WindowTarget, tinfo: String, ov: crate::overlay::Painter }
#[cfg(not(target_arch = "wasm32"))]
/// While heavy pipelines are built, only overlay is drawn to the window surface (that one pipeline is prebuilt by the thread that opened the device; the renderer reuses it)
struct Splash { device: wgpu::Device, queue: wgpu::Queue, wt: WindowTarget, ov: crate::overlay::Painter }
#[cfg(not(target_arch = "wasm32"))]
enum StartState { Opening(std::sync::mpsc::Receiver<Result<Opened, crate::Error>>), Building(Splash, std::sync::mpsc::Receiver<Result<Renderer, crate::Error>>), Done }

#[cfg(not(target_arch = "wasm32"))]
/// Window renderer under construction. Meanwhile draw renders the loading screen (overlay), and poll returns the finished renderer
pub struct Starting { state: StartState, opt: Options, progress: Arc<Progress> }
#[cfg(not(target_arch = "wasm32"))]
impl Starting {
    /// Result when done, None if not yet (does not wait). Once the device is open, heavy pipeline creation is handed to another thread
    pub fn poll(&mut self) -> Option<Result<Renderer, crate::Error>> {
        use std::sync::mpsc::TryRecvError;
        match std::mem::replace(&mut self.state, StartState::Done) {
            StartState::Opening(rx) => match rx.try_recv() {
                Ok(Ok(o)) => {
                    let (tx, brx) = std::sync::mpsc::channel();
                    let desc = Desc { format: o.wt.format(), size: o.wt.size(), dpr: o.wt.dpr(), late: o.wt.late() };
                    let (adapter, device, queue, tinfo, opt, pr) = (o.adapter, o.device.clone(), o.queue.clone(), o.tinfo, self.opt.clone(), self.progress.clone());
                    if let Err(e) = std::thread::Builder::new().name("renderer-build".into()).spawn(move || {
                        let ph = Target::Headless(HeadlessTarget::new(&device, (1, 1)));
                        let _ = tx.send(Renderer::build(adapter, device, queue, ph, tinfo, &opt, Some(desc), Some(&pr)));
                    }) { return Some(Err(crate::Error::Thread(e))); }
                    self.state = StartState::Building(Splash { device: o.device, queue: o.queue, wt: o.wt, ov: o.ov }, brx);
                    None
                }
                Ok(Err(e)) => Some(Err(e)),
                Err(TryRecvError::Empty) => { self.state = StartState::Opening(rx); None }
                Err(_) => Some(Err(crate::Error::ThreadEnded("device"))),
            },
            StartState::Building(sp, rx) => match rx.try_recv() {
                Ok(Ok(mut r)) => { self.progress.set(Stage::Ready, 0); r.attach_window(sp.wt, sp.ov); Some(Ok(r)) }
                Ok(Err(e)) => Some(Err(e)),
                Err(TryRecvError::Empty) => { self.state = StartState::Building(sp, rx); None }
                Err(_) => Some(Err(crate::Error::ThreadEnded("renderer build"))),
            },
            StartState::Done => Some(Err(crate::Error::AlreadyFinished)),
        }
    }
    pub fn progress(&self) -> (Stage, u32, u32) { self.progress.get() }
    /// Can the loading screen be drawn (is the device open)? If not, do not build a UI frame (texture updates would be lost)
    pub fn can_draw(&self) -> bool { matches!(self.state, StartState::Building(..)) }
    /// Draw the loading screen (background = clear (linear), overlay on top). Returns false if the device is not open yet (nothing drawn)
    pub fn draw(&mut self, ui: Ui, clear: [f32; 3]) -> Result<bool, crate::Error> {
        let StartState::Building(sp, _) = &mut self.state else { return Ok(false) };
        // Upload textures even if the surface cannot be acquired (the producer sends only changed parts, so they must not be dropped)
        let Some(t) = sp.wt.get(&sp.device)? else { sp.ov.write_textures(&sp.device, &sp.queue, &ui); sp.ov.free(&ui); return Ok(true) };
        let view = t.texture.create_view(&Default::default());
        let mut enc = sp.device.create_command_encoder(&Default::default());
        let size = sp.wt.size();
        sp.ov.pass(&sp.device, &sp.queue, &mut enc, &view, size, &ui, Some(clear));
        sp.queue.submit(Some(enc.finish()));
        sp.queue.present(t);
        Ok(true)
    }
    /// Window size changed (while loading)
    pub fn resize(&mut self, w: u32, h: u32) { if let StartState::Building(sp, _) = &mut self.state { sp.wt.resize(&sp.device, w, h); } }
}

/// GPU work prebuilt on another thread before scene upload (material, display-space and fade pipelines, volumetric clouds, grass). With DX12 FXC this alone takes seconds, so
/// doing it on the draw thread freezes the window. Create with Renderer::warm or warm_with, call run on another thread, then pass the result to set_scene_warmed
pub struct Warm {
    device: wgpu::Device, queue: wgpu::Queue, kit: PipeKit, ids: Vec<PipeId>, outdoor: bool,
    frame_bgl: wgpu::BindGroupLayout, quality: &'static str, shader_src: String, cloud_taa: bool,
}
/// Result of Warm::run
pub struct Warmed { pipes: Vec<(PipeId, wgpu::RenderPipeline)>, clouds: Option<crate::clouds::Clouds>, grass: Option<crate::grass::Grass>, outdoor: bool }
impl Warm {
    /// Number of pipelines to build (for progress display: materials + clouds/grass)
    pub fn count(&self) -> u32 { self.ids.len() as u32 + if self.outdoor { 2 } else { 0 } }
    /// Build the pipelines (slow). step is called after each one finishes (may be from another thread)
    pub fn run(self, clouds: Option<&crate::scene::CloudNoise>, grass: Option<&crate::scene::GrassField>, step: &(dyn Fn() + Sync)) -> Warmed {
        let msaa = self.kit.msaa;
        let pipes = PipeId::make_all(&self.ids, &self.device, &self.kit, step);
        let (clouds, grass) = if self.outdoor {
            let c = clouds.and_then(|n| crate::clouds::Clouds::new(&self.device, &self.queue, n, self.quality, self.kit.format, msaa, DEPTH, self.cloud_taa)); step();
            let g = grass.and_then(|f| crate::grass::Grass::new(&self.device, &self.queue, f, self.quality, &self.frame_bgl, self.kit.format, msaa, DEPTH, &self.shader_src)); step();
            (c, g)
        } else { (None, None) };
        Warmed { pipes, clouds, grass, outdoor: self.outdoor }
    }
}

/// Target values when created without a window target (format, size, device scale, late acquire)
#[derive(Clone, Copy)]
struct Desc { format: wgpu::TextureFormat, size: (u32, u32), dpr: f32, late: bool }

impl Renderer {
    /// Renderer that draws to a browser canvas of `size` device pixels, `dpr` of them to a CSS pixel. The canvas must not have a 2D or WebGL context.
    /// Call `frame` from `requestAnimationFrame`. Captures (`shot`, `read_screen`) do not work here: they wait for the GPU, which a browser forbids
    #[cfg(target_arch = "wasm32")]
    pub async fn new_canvas(canvas: web_sys::HtmlCanvasElement, size: (u32, u32), dpr: f32, opt: &Options) -> Result<Self, crate::Error> {
        let instance = crate::backend::gpu::instance(Some(wgpu::Backends::BROWSER_WEBGPU));
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(|source| crate::Error::Surface { backends: opt.backends, source })?;
        let (adapter, device, queue) = crate::backend::gpu::open_async(&instance, Some(&surface), false, false).await?;
        let (wt, tinfo) = WindowTarget::canvas(surface, size, dpr, &adapter, &device);
        Self::build(adapter, device, queue, Target::Window(wt), tinfo, opt, None, None)
    }
    /// Renderer that draws to a window (same as new_window)
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(window: Arc<Window>, opt: &Options) -> Result<Self, crate::Error> { Self::new_window(window, opt) }
    /// Renderer that draws to a window: the target decides whether the surface is decoupled from display sync (default unless vsync) and late acquire
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_window(window: Arc<Window>, opt: &Options) -> Result<Self, crate::Error> {
        let instance = crate::backend::gpu::instance(opt.backends);
        let surface = instance.create_surface(window.clone()).map_err(|source| crate::Error::Surface { backends: opt.backends, source })?;
        let (adapter, device, queue) = crate::backend::gpu::open(&instance, Some(&surface), opt.exit_on_gpu_error, opt.tune.ray_shadows)?;
        let (wt, tinfo) = WindowTarget::new(surface, window, &adapter, &device, opt.vsync, opt.max_latency, opt.tune.uncapped, opt.tune.late_acquire);
        Self::build(adapter, device, queue, Target::Window(wt), tinfo, opt, None, None)
    }
    /// Start creating a window renderer on another thread (only the surface is created on this thread). During device open and pipeline compile (DX12 FXC: tens of seconds)
    /// the caller can keep handling window events (so Windows does not mark the window "Not Responding"). Starting::poll returns it when done
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_window(window: Arc<Window>, opt: &Options) -> Result<Starting, crate::Error> {
        let instance = crate::backend::gpu::instance(opt.backends);
        let surface = instance.create_surface(window.clone()).map_err(|source| crate::Error::Surface { backends: opt.backends, source })?;
        let opt = opt.clone();
        let progress = Arc::new(Progress::default());
        let (tx, rx) = std::sync::mpsc::channel();
        let o2 = opt.clone();
        std::thread::Builder::new().name("renderer-open".into()).spawn(move || {
            let r = (|| {
                let (adapter, device, queue) = crate::backend::gpu::open(&instance, Some(&surface), opt.exit_on_gpu_error, opt.tune.ray_shadows)?;
                let (wt, tinfo) = WindowTarget::new(surface, window, &adapter, &device, o2.vsync, o2.max_latency, o2.tune.uncapped, o2.tune.late_acquire);
                let ov = crate::overlay::Painter::new(&device, wt.format());
                Ok(Opened { adapter, device, queue, wt, tinfo, ov })
            })();
            let _ = tx.send(r);
        }).map_err(crate::Error::Thread)?;
        Ok(Starting { state: StartState::Opening(rx), opt, progress })
    }
    /// Windowless renderer (regression tests, sensor images). Size = pixels, device scale 1. Capture via frame's shot
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless(size: (u32, u32), opt: &Options) -> Result<Self, crate::Error> {
        let instance = crate::backend::gpu::instance(opt.backends);
        let (adapter, device, queue) = crate::backend::gpu::open(&instance, None, opt.exit_on_gpu_error, opt.tune.ray_shadows)?;
        let ht = HeadlessTarget::new(&device, size);
        Self::build(adapter, device, queue, Target::Headless(ht), "headless".into(), opt, None, None)
    }
    /// If desc is given, target values come from desc (window surface is added later with attach_window). Pipeline count is reported to progress
    #[allow(clippy::too_many_arguments)]
    fn build(adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, target: Target, tinfo: String, opt: &Options, desc: Option<Desc>, progress: Option<&Progress>) -> Result<Self, crate::Error> {
        let desc = desc.unwrap_or(Desc { format: target.format(), size: target.size(), dpr: target.dpr(), late: target.late() });
        let format = desc.format;
        let scene_fmt = if !opt.tune.post.active() { format }
            else if opt.tune.compact_hdr && device.features().contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) { wgpu::TextureFormat::Rg11b10Ufloat }
            else { wgpu::TextureFormat::Rgba16Float };
        if let Some(p) = progress { p.set(Stage::Shaders, 3); }
        let ai = adapter.get_info();
        let mut quality = crate::quality::pick(&opt.quality, &ai.name);
        // On Apple GPUs (Metal), drawing triangles with 4x MSAA makes the scene pass several times slower (city 12~18 ms vs 3~6 ms at full resolution without MSAA).
        // Retina displays have dense pixels, so full resolution without MSAA is faster and shows less aliasing
        // A browser hides the GPU's name. ASTC textures tell: Apple GPUs and those of phones and tablets, which are tile-based too, read them; desktop GPUs do not
        let tiled = ai.backend == wgpu::Backend::BrowserWebGpu && adapter.features().contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        if ai.backend == wgpu::Backend::Metal || tiled { quality.msaa = false; }
        // Diagnostics: toggle stage values one at a time
        if let Some(v) = opt.tune.msaa { quality.msaa = v; }
        if let Some(v) = opt.tune.shadow_size { quality.shadow = v; }
        if let Some(v) = opt.tune.macro_layers { quality.macro_layers = v; }
        let msaa = if quality.msaa { MSAA } else { 1 };
        let info = format!("{} ({:?}), {tinfo}, quality {} (MSAA {msaa}, shadow {}){}", ai.name, ai.backend, quality.name, quality.shadow,
            if ai.backend == wgpu::Backend::Dx12 { format!(", shaders {}", crate::backend::gpu::dx12_compiler_hint()) } else { String::new() });

        let rays = crate::rays::Rays::new(&device, &queue);
        let shader_src = crate::ext::source(opt.ext.as_ref());
        let shader_src = if rays.is_some() { crate::rays::source(shader_src) } else { shader_src };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("shader"), source: wgpu::ShaderSource::Wgsl({ let mut w = shader_src.clone(); for (a, b) in &opt.diag.wgsl_patches { assert!(w.contains(a.as_str()), "wgsl patch target not found: {a}"); w = w.replacen(a.as_str(), b, 1); } w.into() }) });
        let fv = wgpu::ShaderStages::FRAGMENT;
        let tex_entry = |b, dim| wgpu::BindGroupLayoutEntry { binding: b, visibility: fv, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false }, count: None };
        let raw_entry = |b| wgpu::BindGroupLayoutEntry { binding: b, visibility: fv, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let ubo_entry = |b, vis| wgpu::BindGroupLayoutEntry { binding: b, visibility: vis, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ro_storage_entry = |b| wgpu::BindGroupLayoutEntry { binding: b, visibility: fv, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let v_storage_entry = |b| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let smp_entry = |b| wgpu::BindGroupLayoutEntry { binding: b, visibility: fv, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let ext_bind: Vec<crate::ext::ExtBinding> = opt.ext.as_ref().map(|e| e.bindings.clone()).unwrap_or_default();
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("frame"), entries: &[
            ubo_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT), tex_entry(1, wgpu::TextureViewDimension::D2), tex_entry(2, wgpu::TextureViewDimension::D3), tex_entry(3, wgpu::TextureViewDimension::D3), smp_entry(4),
            tex_entry(5, wgpu::TextureViewDimension::D2), raw_entry(6), raw_entry(7),
            // Shadow map and its sampler: also read in the vertex stage (sunlight per particle)
            wgpu::BindGroupLayoutEntry { binding: 8, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 9, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
            tex_entry(10, wgpu::TextureViewDimension::D2),
            ro_storage_entry(21), ro_storage_entry(22), v_storage_entry(23),
            tex_entry(24, wgpu::TextureViewDimension::Cube), tex_entry(25, wgpu::TextureViewDimension::D2),
            // Cached shadow maps of fixed lights (depth array) and their cameras (set_fixed_lights)
            wgpu::BindGroupLayoutEntry { binding: 26, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 27, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 28, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::CubeArray, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 29, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            // Moon surface map: colour and slope layers
            tex_entry(30, wgpu::TextureViewDimension::D2Array),
            // Distances to the open sea (Sea::mask), also read by the waves in the vertex stage
            wgpu::BindGroupLayoutEntry { binding: 32, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            // Wave height from place to place and the bent swell (Sea::field, Sea::bend)
            wgpu::BindGroupLayoutEntry { binding: 33, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 34, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 37, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            // Net of foam (Sea::trails)
            tex_entry(36, wgpu::TextureViewDimension::D2),
            // Spot light shadow maps and the detail map
            wgpu::BindGroupLayoutEntry { binding: 31, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
            ].into_iter().chain(rays.is_some().then_some(wgpu::BindGroupLayoutEntry { binding: crate::rays::BINDING, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None })).chain(ext_bind.iter().enumerate().map(|(k, b)| { let n = crate::ext::EXT_BINDING0 + k as u32; match b {
                crate::ext::ExtBinding::Uniform { .. } => ubo_entry(n, fv), crate::ext::ExtBinding::Texture { filterable: true } => tex_entry(n, wgpu::TextureViewDimension::D2),
                crate::ext::ExtBinding::Texture { filterable: false } => raw_entry(n) } })).collect::<Vec<_>>() });
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("mat"), entries: &[
            ubo_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
            tex_entry(1, wgpu::TextureViewDimension::D2),
            smp_entry(2),
            tex_entry(3, wgpu::TextureViewDimension::D2),
            tex_entry(4, wgpu::TextureViewDimension::D2),
            tex_entry(5, wgpu::TextureViewDimension::D2),
            tex_entry(6, wgpu::TextureViewDimension::D2),
        ] });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("shadow"), entries: &[ubo_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT), v_storage_entry(23)] });
        // group(2) scene copy: 0 = color (scene drawn through opaque and clouds), 1 = depth (reverse-Z), 2 = optional half-res planar water reflection
        let grab_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("scene-copy"), entries: &[tex_entry(0, wgpu::TextureViewDimension::D2),
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: fv, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            tex_entry(2, wgpu::TextureViewDimension::D2)] });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl), Some(&grab_bgl)], immediate_size: 0 });
        let sh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&shadow_bgl), Some(&mat_bgl)], immediate_size: 0 });

        // 0..6 outdoor variants, 6..12 indoor variants (same order)
        let vbl = [
                Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 7 => Float32x4, 9 => Float32x4] }),
                Some(wgpu::VertexBufferLayout { array_stride: 80, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 8 => Float32x4] }),
            ];
        let sky_pipe = make_sky(&device, &PipeKit { shader: shader.clone(), layout: layout.clone(), format: scene_fmt, msaa, a2c: false, wet: false });
        if let Some(p) = progress { p.step(); }
        // Shadow: normal Z (near 0), orthographic from the sun. bias −0.0004 is added to the compare depth in the shader
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"), layout: Some(&sh_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_shadow"), compilation_options: Default::default(), buffers: &vbl },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_shadow"), compilation_options: Default::default(), targets: &[] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(), bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 } }),
            multisample: Default::default(), multiview_mask: None, cache: None,
        });
        // Opaque depth-only shadow pipeline (fragment: None -> hardware Early-Z / fast depth rasterization)
        let shadow_opaque_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-opaque"), layout: Some(&sh_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_shadow"), compilation_options: Default::default(), buffers: &vbl },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(), bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 } }),
            multisample: Default::default(), multiview_mask: None, cache: None,
        });
        if let Some(p) = progress { p.step(); }
        // Spot shadows: same shading-free depth pass, camera from a small uniform with a dynamic offset per tile (frame binding 20, reserved)
        let spot_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("spot-shadow"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 20, visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(64) }, count: None },
            v_storage_entry(23),
        ] });
        let spot_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&spot_bgl), Some(&mat_bgl)], immediate_size: 0 });
        let spot_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spot-shadow"), layout: Some(&spot_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_spot_shadow"), compilation_options: Default::default(), buffers: &vbl },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_shadow"), compilation_options: Default::default(), targets: &[] }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(), bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 } }),
            multisample: Default::default(), multiview_mask: None, cache: None,
        });
        let spot_opaque_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spot-shadow-opaque"), layout: Some(&spot_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_spot_shadow"), compilation_options: Default::default(), buffers: &vbl },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(), bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 } }),
            multisample: Default::default(), multiview_mask: None, cache: None,
        });
        let max_joints = (opt.max_joints.max(1) as u64).min(device.limits().max_storage_buffer_binding_size as u64 / 64) as u32;
        let id_joints = vec![Mat4::IDENTITY.to_cols_array_2d(); max_joints as usize];
        let joint_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("joints"), contents: bytemuck::cast_slice(&id_joints), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        let spot_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("spot-shadow"), size: 256 * (SPOT_SHADOWS + 1) as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let spot_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &spot_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &spot_buf, offset: 0, size: wgpu::BufferSize::new(64) }) },
            wgpu::BindGroupEntry { binding: 23, resource: joint_buf.as_entire_binding() },
        ] });
        let fix = crate::passes::fixed_shadow::FixedShadows::new(&device, &spot_bgl, &joint_buf, 0, 1);
        let probe_kit = crate::passes::probes::Kit::new(&device, &queue);
        let probes = crate::passes::probes::Probes::new(&device, &probe_kit, scene_fmt, msaa, 0, 1, &spot_bgl, &joint_buf);
        let kit = PipeKit { shader, layout, format: scene_fmt, msaa, a2c: opt.diag.alpha_to_coverage, wet: false };
        let pipes: Vec<Option<wgpu::RenderPipeline>> = (0..14).map(|_| None).collect();
        let s_lin = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() });
        let s_rep = device.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, anisotropy_clamp: 8, ..Default::default() });
        let s_cmp = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() });
        let ov = crate::overlay::Painter::new(&device, format);
        let blit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("blit"), source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()) });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("blit"), entries: &[tex_entry(0, wgpu::TextureViewDimension::D2), smp_entry(1)] });
        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&blit_bgl)], immediate_size: 0 });
        let blit_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("blit"), layout: Some(&blit_layout),
            vertex: wgpu::VertexState { module: &blit_mod, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &blit_mod, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
        if let Some(p) = progress { p.step(); }
        let timer = GpuTimer::new(&device, &queue);
        let dpr = desc.dpr;
        let scale = opt.scale;
        let (tw, th) = desc.size;
        let rsize = crate::quality::render_size(tw, th, dpr, &quality, scale);
        let grab = opt.tune.scene_copy;
        let light_culler = crate::passes::lights::LightCuller::new(&device);
        let mk_1x1 = |label, fmt, px: &[u8; 4]| {
            let t = device.create_texture_with_data(&queue, &wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some(label), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] }, wgpu::util::TextureDataOrder::LayerMajor, px);
            t.create_view(&Default::default())
        };
        let white = mk_1x1("white", wgpu::TextureFormat::Rgba8UnormSrgb, &[255, 255, 255, 255]);
        let white_lin = mk_1x1("white-lin", wgpu::TextureFormat::Rgba8Unorm, &[255, 255, 255, 255]);
        let flat_nrm = mk_1x1("flat-nrm", wgpu::TextureFormat::Rgba8Unorm, &[128, 128, 255, 255]);
        let refl_dummy_v = mk_1x1("refl-dummy", wgpu::TextureFormat::Rgba8Unorm, &[0, 0, 0, 0]);
        let (moon_tex, moon_view, moon_scale) = crate::moonmap::upload(&device, &queue, None);
        let sea_grids = crate::sea::Grids::new(&device, &queue);
        let dummy_dep_v = device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some("dep-dummy"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] }).create_view(&Default::default());
        let dummy_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("scene-dummy"), layout: &grab_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&refl_dummy_v) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dummy_dep_v) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&refl_dummy_v) }] });
        let mut post = crate::passes::post::PostPass::new(&device, &queue, format, DEPTH);
        let ibl = crate::passes::ibl::IblPass::new(&device, &queue);
        let tg = make_targets(&device, format, scene_fmt, (tw, th), rsize, msaa, &blit_bgl, &s_lin, desc.late, &grab_bgl, grab, opt.tune.half_res_scene_copy, opt.tune.post.active(), &mut post, &refl_dummy_v);
        Ok(Self { shared: Vec::new(), rays, mipgen: crate::passes::mip::MipGen::new(&device), groups: Default::default(), white, white_lin, flat_nrm, ripples: None, ext_blend: opt.ext.as_ref().map(|e| e.blend_modes.clone()).unwrap_or_default(), ext_lean: crate::ext::lean(opt.ext.as_ref()), ext_bind, shader_src, target, device, queue, frame_bgl, mat_bgl, mats: Default::default(), uploads: Default::default(), dry: crate::wet::PipeSet { pipes, spec: vec![], dpipes: (0..14).map(|_| None).collect(), dspec: vec![], disp_pipes: Default::default(), sky: sky_pipe }, wet: Default::default(), pipe_ids: vec![], kit, spec_of: Default::default(), dith_need: Vec::new(), shadow_pipe, shadow_opaque_pipe, s_lin, s_rep, s_cmp, tg, blit_pipe, blit_bgl, grab_bgl, grab, scene: None, ov, detail: opt.detail, info,
            clear: [0.01, 0.01, 0.012], river_mud: [0.0; 4], sea_grids, shadow_ground: None, shadow_detail: None, lights: Vec::new(), n_dyn: 0, n_fix: 0, fix, fix_lights_shadowed: Vec::new(), probe_kit, probes, probe_budget: crate::passes::probes::FACES_PER_FRAME, probe_auto: false, glow: [[1.0; 4]; 4], refl: Default::default(), wetness: None, water_refl: None, water_refl_tex: None, refl_dummy_v, moon_tex, moon_view, moon_scale, dummy_scene_bg, light_pick: Vec::new(), spot_pipe, spot_opaque_pipe, spot_buf, spot_bg, spot_req: false, light_culler, joint_buf, joints: crate::joints::JointPool::new(max_joints), auto_lat: (opt.auto_latency && opt.vsync).then(|| crate::latency::AutoLatency::new(opt.max_latency)), cull: opt.tune.cull, lod_px: opt.tune.lod_px, cut_pre: opt.tune.cut_pre, px_cull: opt.tune.px_cull, tune: opt.tune.clone(), diag: opt.diag.clone(), drawn: (0, 0), quality, gpu_ms: f32::NAN, gpu_pass: [f32::NAN; NPASS], prof: [0.0; 5], frame_n: 0, sh_clock: None, sh_dt: 0.0, sh_age: [0; 2], inflight: Default::default(), imp: None, clouds: None, grass: None, particles: Default::default(), points: Default::default(), pools: Default::default(), prev_vp: None, hist_vp: None, sea: None, under: None, water: [0.0; 3], cloud_flow: ([0.0; 2], [0.0; 2], 0.0), gen_n: 0, lat_in: None, lat: Vec::with_capacity(1024), lat_n: 0, timer, post, ibl, half_res: None, scene_fmt, screens: Default::default(), scale, dpr, rsize })
    }

    /// Upload an RGBA8 texture with GPU mipmaps and return both sRGB and linear views (same underlying texture).
    fn mipped_views(&self, w: u32, h: u32, rgba: &[u8]) -> ImgView {
        let t = self.mip_tex(w, h);
        self.write_rows(&t, w, rgba, 0, h);
        let levels = t.mip_level_count();
        if levels > 1 {
            let mut enc = self.device.create_command_encoder(&Default::default());
            self.mipgen.record(&self.device, &mut enc, &t, levels);
            self.queue.submit([enc.finish()]);
        }
        ImgView::from_tex(&t)
    }
    /// Upload a block-compressed texture (BC7/BC5/ASTC) directly with all mip levels if supported by the adapter.
    fn compressed_views(&self, img: &crate::ktx2::CompressedImage) -> Option<ImgView> {
        let feat = img.format.required_feature();
        if !self.device.features().contains(feat) { return None; }
        let (lin_fmt, srgb_fmt) = img.format.wgpu_formats();
        let prim_fmt = img.format.to_wgpu();
        let alt_fmt = if prim_fmt == srgb_fmt { lin_fmt } else { srgb_fmt };
        let view_formats: &[wgpu::TextureFormat] = if alt_fmt != prim_fmt { std::slice::from_ref(&alt_fmt) } else { &[] };
        let (bw, bh, bpb) = img.format.block_size();
        // Align physical dimensions up to the block grid for mip 0.
        let pw = img.w.div_ceil(bw) * bw;
        let ph = img.h.div_ceil(bh) * bh;
        let levels = img.mips.len() as u32;
        let t = self.device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("compressed-tex"),
            size: wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: prim_fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats,
        });
        let (mut mw, mut mh) = (img.w, img.h);
        for (i, data) in img.mips.iter().enumerate() {
            let bx = mw.max(1).div_ceil(bw);
            let by = mh.max(1).div_ceil(bh);
            let bpr = bx * bpb;
            let len = (bx * by * bpb) as usize;
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: i as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &data[..len],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(by) },
                wgpu::Extent3d { width: bx * bw, height: by * bh, depth_or_array_layers: 1 },
            );
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }
        Some(ImgView {
            srgb: t.create_view(&wgpu::TextureViewDescriptor { format: Some(srgb_fmt), ..Default::default() }),
            lin: t.create_view(&wgpu::TextureViewDescriptor { format: Some(lin_fmt), ..Default::default() }),
        })
    }

    /// Reports `(bc_supported, astc_supported, multi_draw_indirect_supported)` on the active GPU device.
    pub fn capabilities(&self) -> (bool, bool, bool) {
        let f = self.device.features();
        (f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC), f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC), f.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT))
    }

    /// Upload an sRGB texture; mipmaps are generated on the GPU (mipmaps, anisotropy 8). Does not copy rgba
    fn mipped(&self, w: u32, h: u32, rgba: &[u8]) -> wgpu::TextureView { self.mipped_views(w, h, rgba).srgb }
    /// sRGB texture with a full mip chain (levels generated on the GPU: MipGen draws through an Rgba8Unorm view)
    pub(crate) fn mip_tex(&self, w: u32, h: u32) -> wgpu::Texture {
        let levels = 32 - w.max(h).leading_zeros();
        self.device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: levels, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[wgpu::TextureFormat::Rgba8Unorm] })
    }
    /// Write only rows y0..y1 of the texture's first level (for uploading a large texture over several frames)
    pub(crate) fn write_rows(&self, t: &wgpu::Texture, w: u32, rgba: &[u8], y0: u32, y1: u32) {
        let row = (w * 4) as usize;
        self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: y0, z: 0 }, aspect: wgpu::TextureAspect::All }, &rgba[y0 as usize * row..y1 as usize * row],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(y1 - y0) }, wgpu::Extent3d { width: w, height: y1 - y0, depth_or_array_layers: 1 });
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_tex(&self, w: u32, h: u32, d: u32, dim: wgpu::TextureDimension, fmt: wgpu::TextureFormat, bpp: u32, data: &[u8]) -> wgpu::TextureView {
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d };
        let t = self.device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: None, size, mip_level_count: 1, sample_count: 1, dimension: dim, format: fmt, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
        self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) }, size);
        t.create_view(&Default::default())
    }

    pub fn clear_scene(&mut self) { self.scene = None; self.clouds = None; self.grass = None; self.groups.reset(); }
    /// Enable grass (after scene upload). Disabled if there is no data (None), quality tier low, or indoor
    pub fn set_grass(&mut self, field: Option<&crate::scene::GrassField>) {
        let outdoor = self.scene.as_ref().is_some_and(|s| s.outdoor);
        let msaa = if self.quality.msaa { MSAA } else { 1 };
        self.grass = match (outdoor, field) {
            (true, Some(f)) => {
                let mut g = crate::grass::Grass::new(&self.device, &self.queue, f, self.quality.name, &self.frame_bgl, self.scene_fmt, msaa, DEPTH, &self.shader_src);
                if let Some(gr) = g.as_mut() {
                    if self.shader_src.contains("fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }") {
                        gr.set_bare_disabled(true);
                    }
                }
                g
            }
            _ => None,
        };
        if self.diag.verbose { println!("grass: {}", if self.grass.is_some() { "on" } else { "off" }); }
    }
    /// Enable volumetric clouds (after scene upload). Disabled if there is no noise (None, coverage 0), quality tier low, or indoor
    pub fn set_clouds(&mut self, noise: Option<&crate::scene::CloudNoise>) {
        let outdoor = self.scene.as_ref().is_some_and(|s| s.outdoor);
        let msaa = if self.quality.msaa { MSAA } else { 1 };
        self.clouds = match (outdoor, noise) { (true, Some(n)) => crate::clouds::Clouds::new(&self.device, &self.queue, n, self.quality.name, self.scene_fmt, msaa, DEPTH, self.tune.cloud_taa), _ => None };
        if self.diag.verbose { println!("volumetric clouds: {}", if self.clouds.is_some() { "on" } else { "off" }); }
    }

    /// Upload the scene to the GPU. Returns elapsed time \[ms\]
    pub fn set_scene(&mut self, scene: &Scene) -> f64 {
        let t0 = web_time::Instant::now();
        if let Some(a) = &mut self.auto_lat { if a.new_scene() && !self.target.set_latency(&self.device, 1) { a.cur = 2; } }
        self.scene = None; self.clouds = None; self.grass = None; self.groups.reset();
        let d2 = wgpu::TextureDimension::D2; let d3 = wgpu::TextureDimension::D3;
        let h16 = |v: &[f32]| v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect::<Vec<u16>>();
        let mut fu: FrameU = bytemuck::Zeroable::zeroed();
        fu.view_proj = Mat4::IDENTITY.to_cols_array_2d();
        fu.glow = self.glow;
        fu.river_mud = self.river_mud;
        // Indoor baked lighting (outdoor scenes get a 1-cell empty texture)
        let (floor_v, vola_v, volb_v, det_v, meta_v, idx_v) = if let Some(b) = &scene.bake {
            fu.floor0 = b.f0; fu.vol0 = [b.v0[0], b.v0[1], b.v0[2], 0.0]; fu.vols = [b.vs[0], b.vs[1], b.vs[2], 0.0]; fu.lamp = [b.lamp_rgb[0], b.lamp_rgb[1], b.lamp_rgb[2], 0.0];
            fu.detr = b.det_r; fu.dets = [1.0 / b.det_w as f32, 1.0 / b.det_h as f32, if b.n_maps > 0 && self.detail { 1.0 } else { 0.0 }, 0.0];
            (self.mk_tex(b.fnx, b.fny, 1, d2, wgpu::TextureFormat::R16Float, 2, bytemuck::cast_slice(&h16(&b.floor))),
             self.mk_tex(b.vnx, b.vny, b.vnz, d3, wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&h16(&b.vol_a))),
             self.mk_tex(b.vnx, b.vny, b.vnz, d3, wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&h16(&b.vol_b))),
             self.mk_tex(b.det_w, b.det_h, 1, d2, wgpu::TextureFormat::Rg16Float, 4, bytemuck::cast_slice(&b.det)),
             self.mk_tex(3, b.n_maps.max(1), 1, d2, wgpu::TextureFormat::Rgba32Float, 16, bytemuck::cast_slice(&b.meta)),
             self.mk_tex(1024, 5, 1, d2, wgpu::TextureFormat::Rgba32Float, 16, bytemuck::cast_slice(&b.idx)))
        } else {
            let z16 = [0u16; 4]; let z32 = [0f32; 12];
            (self.mk_tex(1, 1, 1, d2, wgpu::TextureFormat::R16Float, 2, bytemuck::cast_slice(&z16[..1])),
             self.mk_tex(1, 1, 1, d3, wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&z16)),
             self.mk_tex(1, 1, 1, d3, wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&z16)),
             self.mk_tex(1, 1, 1, d2, wgpu::TextureFormat::Rg16Float, 4, bytemuck::cast_slice(&z16[..2])),
             self.mk_tex(3, 1, 1, d2, wgpu::TextureFormat::Rgba32Float, 16, bytemuck::cast_slice(&z32)),
             self.mk_tex(1, 1, 1, d2, wgpu::TextureFormat::Rgba32Float, 16, bytemuck::cast_slice(&z32[..4])))
        };
        // Outdoor light, sky, fog, shadow map
        let v4 = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        let sh_size = scene.env.as_ref().filter(|e| e.shadow).map(|e| e.shadow_size.min(self.quality.shadow)).unwrap_or(1);
        // Cascade count: 1 (near only), 2 (near + mid), or 3 (near + mid + ultra-far) one layer each
        let sh_n: u32 = if !self.tune.shadows { 1 } else if scene.env.as_ref().is_some_and(|e| e.shadow && e.shadow_half2 > 0.0 && e.shadow_half3 > 0.0) { 3 } else if scene.env.as_ref().is_some_and(|e| e.shadow && e.shadow_half2 > 0.0) { 2 } else { 1 };
        // Shadow maps: one layer per sun cascade, and one per spot light plus the detail map (512 at quality low, else 1024). A pass clears and
        // writes only the layer it draws; tile-based GPUs load and store a whole attachment every pass, however little is drawn into it
        let spot_t: u32 = if self.tune.shadows { if self.quality.name == "low" { 512 } else { 1024 } } else { 1 };
        fu.maps = [1.0 / spot_t as f32, if self.tune.ibl { 1.0 } else { 0.0 }, 0.0, 0.0];
        if let Some(e) = &scene.env { if self.tune.ibl { self.ibl.bake_env(&self.device, &self.queue, e); } }
        let depth_layers = |label, size: u32, n: u32| {
            let t = self.device.create_texture(&wgpu::TextureDescriptor { texture_binding_view_dimension: None, label: Some(label), size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: n }, mip_level_count: 1, sample_count: 1, dimension: d2, format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] });
            let layers: Vec<_> = (0..n).map(|k| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: k, array_layer_count: Some(1), ..Default::default() })).collect();
            (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }), layers)
        };
        let (sh_view, sun_maps) = depth_layers("shadow", sh_size, sh_n);
        let (spot_view, spot_maps) = depth_layers("spot-shadow", spot_t, (SPOT_SHADOWS + 1) as u32);
        let mut shadow = None;
        if let Some(e) = &scene.env {
            light_u(&mut fu, e, e.shadow);
            fu.macro_lo = v4(e.macro_lo, 0.0); fu.macro_hi = v4(e.macro_hi, self.quality.macro_layers as f32);
            // Near cascade: biases follow the texel size (the pipelines add 1.5 texels of slope bias), so low things keep their shadow
            let t1 = 2.0 * e.shadow_half / sh_size as f32;
            fu.shadow_px = [1.0 / sh_size as f32, -0.5 * t1 / e.shadow_far.max(1.0), t1, 0.0];
            // Mid & ultra-far cascades: normal bias = one shadow texel, depth bias 1 m (far = 3x half-width)
            let (h2, t2) = (e.shadow_half2, 2.0 * e.shadow_half2 / sh_size as f32);
            let (h3, t3) = (e.shadow_half3, 2.0 * e.shadow_half3 / sh_size as f32);
            fu.shadow_px2 = [t2, if h2 > 0.0 { -1.0 / (3.0 * h2) } else { 0.0 }, sh_n as f32, 0.0];
            fu.shadow_px3 = [t3, if h3 > 0.0 { -1.0 / (3.0 * h3) } else { 0.0 }, if self.wetness.is_some() { 1.0 } else { 0.0 }, self.wetness.unwrap_or(0.0)];
            if e.shadow && self.tune.shadows && e.sun_above() > 0.0 { shadow = Some((sh_size, e.shadow_half, e.shadow_far, if sh_n >= 2 { h2 } else { 0.0 }, if sh_n >= 3 { h3 } else { 0.0 })); }
        }
        let macro_v = self.mipped(MACRO_N, MACRO_N, &macro_rgba());
        // Extension resources (frame binding EXT_BINDING0 + k): zero-filled if there are no scene values
        let ext_res: Vec<ExtRes> = self.ext_bind.iter().enumerate().map(|(k, b)| {
            let d = scene.ext.get(k).and_then(|d| d.as_ref());
            match (b, d) {
                (crate::ext::ExtBinding::Uniform { size }, d) => {
                    let mut v = match d { Some(crate::ext::ExtData::Uniform(v)) => v.clone(), _ => vec![] }; v.resize(*size as usize, 0);
                    ExtRes::Buf(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ext"), contents: &v, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST }))
                }
                (_, Some(crate::ext::ExtData::Texture { w, h, format, data })) => ExtRes::Tex(self.mk_tex(*w, *h, 1, d2, *format, format.block_copy_size(None).unwrap_or(4), data)),
                (crate::ext::ExtBinding::Texture { filterable: true }, _) => ExtRes::Tex(self.mk_tex(1, 1, 1, d2, wgpu::TextureFormat::Rgba8Unorm, 4, &[0u8; 4])),
                (crate::ext::ExtBinding::Texture { filterable: false }, _) => ExtRes::Tex(self.mk_tex(1, 1, 1, d2, wgpu::TextureFormat::Rgba32Float, 16, &[0u8; 16])),
            }
        }).collect();
        let frame_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("frame"), contents: bytemuck::bytes_of(&fu), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST });
        let frame_res = FrameRes { views: vec![(1, floor_v.clone()), (2, vola_v.clone()), (3, volb_v.clone()), (5, det_v.clone()), (6, meta_v.clone()), (7, idx_v.clone()), (8, sh_view.clone()), (31, spot_view.clone()), (10, macro_v.clone())], ext: ext_res };
        let frame_bg = self.make_frame_bg(&frame_buf, &frame_res);
        let cull_bg = self.light_culler.make_bg(&self.device, &frame_buf);
        let shadow_bgl = self.shadow_pipe.get_bind_group_layout(0);
        let frame_buf2 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("frame2"), size: std::mem::size_of::<FrameU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let shadow_bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &shadow_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf2.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: self.joint_buf.as_entire_binding() },
        ] });
        let frame_buf3 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("frame3"), size: std::mem::size_of::<FrameU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let shadow_bg3 = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &shadow_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf3.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: self.joint_buf.as_entire_binding() },
        ] });
        let shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &shadow_bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: self.joint_buf.as_entire_binding() },
        ] });

        // Material textures: mipmaps built on the GPU (both sRGB and linear views share the same texture)
        let white_iv = ImgView { srgb: self.white.clone(), lin: self.white_lin.clone() };
        let mut img_views: Vec<ImgView> = scene.images.iter().map(|im| if im.rgba.is_empty() { white_iv.clone() } else { self.mipped_views(im.w, im.h, &im.rgba) }).collect();
        // Optional block-compressed textures (BC7/BC5/ASTC) uploaded directly with all mip levels
        for (slot, cimg) in &scene.compressed_images {
            if let Some(iv) = self.compressed_views(cimg) {
                while img_views.len() <= *slot { img_views.push(white_iv.clone()); }
                img_views[*slot] = iv;
            } else if self.diag.verbose {
                println!("compressed texture slot {slot} ({:?}) unsupported on this adapter; keeping fallback", cimg.format);
            }
        }
        // Tree impostors: baked on the same device after bark and leaf textures are uploaded
        if !scene.imp_bakes.is_empty() {
            let tb = web_time::Instant::now();
            let baker = self.imp.get_or_insert_with(|| crate::passes::impostor::ImpostorBaker::new(&self.device));
            for b in &scene.imp_bakes { let (srgb, lin) = baker.bake(&self.device, &self.queue, b, &img_views[b.bark].srgb, &img_views[b.leaf].srgb, self.quality.imp_cell, self.diag.impostor_dump.as_deref()); img_views[b.out] = ImgView { srgb, lin }; }
            if self.diag.verbose { eprintln!("impostor bake: {} species ({} ms)", scene.imp_bakes.len(), tb.elapsed().as_millis()); }
        }


        let mut parts: Vec<PartGpu> = Vec::new();
        let mut draws = Vec::new();
        let skip = self.diag.skip_parts.clone();
        let mut gpu_of = vec![usize::MAX; scene.parts.len()];
        self.warm_spec(&scene.parts, scene.env.is_some());
        for (si, part) in scene.parts.iter().enumerate() {
            if self.diag.only_part.as_ref().is_some_and(|k| !part.name.contains(k.as_str())) { continue; }
            if part.instances.is_empty() || skip.iter().any(|k| !k.is_empty() && part.name.contains(k.as_str())) { continue; }
            let Some((pg, mut pd)) = self.upload_part(part, &img_views, scene.env.is_some()) else { continue };
            parts.push(pg);
            let inst = parts.len() - 1;
            gpu_of[si] = inst;
            for d in &mut pd { d.inst = inst; }
            draws.extend(pd);
        }
        draws.sort_by_key(Draw::order); // opaque → double-sided → decal → blended film → additive
        for d in &draws { if d.pipe >= P_BLEND { parts[d.inst].blend = true; } if d.show { parts[d.inst].show = true; } }
        let opaque_order: Vec<usize> = (0..draws.len()).filter(|&i| draws[i].pipe < P_BLEND && draws[i].pipe != P_CUT).collect();
        let blend_order: Vec<usize> = (0..draws.len()).filter(|&i| draws[i].pipe >= P_BLEND && !draws[i].disp).collect();
        let disp_order: Vec<usize> = (0..draws.len()).filter(|&i| draws[i].disp).collect();
        self.clear = if scene.env.is_some() { [0.5, 0.6, 0.7] } else { [0.01, 0.01, 0.012] };
        let total: usize = parts.iter().map(|p| p.data.len()).sum();
        if self.diag.part_stats { // Diagnostics: parts using many triangles
            let mut v: Vec<(u64, &str, usize, u64)> = parts.iter().zip(scene.parts.iter().filter(|p| !p.instances.is_empty())).map(|(g, p)| (g.lod_tris[0] * g.data.len() as u64, p.name.as_str(), g.data.len(), g.lod_tris[0])).collect();
            v.sort_by(|a, b| b.0.cmp(&a.0));
            for (t, n, k, pt) in v.iter().take(12) { println!("part {n}: {k} instances x {pt} = {:.2} M", *t as f64 / 1e6); }
            for (g, p) in parts.iter().zip(scene.parts.iter().filter(|p| !p.instances.is_empty())) {
                if g.lod_err.len() > 1 { println!("lod {}: triangles {:?}, error mm {:?}", p.name, g.lod_tris, g.lod_err.iter().map(|e| (e * 1000.0 * 10.0).round() / 10.0).collect::<Vec<_>>()); }
            }
        }
        let views = if self.spot_req { VIEWS } else { VIEWS_NO_SPOT };
        let vis_buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("vis"), size: (total.max(1) * views * 80) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let scratch = Vec::with_capacity(total * views);
        self.joints.clear();
        self.fix.rev = u64::MAX;
        self.probes.rev = u64::MAX;
        self.probes.reset();
        self.hist_vp = None;
        self.scene = Some(SceneGpu { frame_res, rev: 0, shadow_init: false, frame_u: fu, frame_buf, frame_bg, cull_bg, shadow_bg, frame_buf2, shadow_bg2, frame_buf3, shadow_bg3, parts, vis_buf, scratch, draws, opaque_order, blend_order, disp_order, outdoor: scene.env.is_some(), sun_maps, spot_maps, spot_t, spots: 0, shadow, bundles: None });
        self.rebuild_frame_bgs();
        for (si, sk) in &scene.skins {
            if let Some(&gi) = gpu_of.get(*si).filter(|&&i| i != usize::MAX) {
                self.attach_skin_idx(gi, sk.joints.len(), 1);
            }
        }
        t0.elapsed().as_secs_f64() * 1e3
    }

    /// Upload one part to the GPU: instance buffer, bounding sphere, LOD meshes, a draw per piece (the draw's inst is filled by the caller).
    /// img_views = textures referenced by this part's materials (missing indices are white)
    fn pipe_of(&self, m: &crate::scene::Material) -> usize {
        if m.add { P_ADD } else if (m.blend || self.ext_blend.contains(&m.mode)) && self.tune.blend { P_BLEND } else if m.decal { P_DECAL } else if m.cut > 0.0 { P_CUT } else if m.double { P_DOUBLE } else { P_OPAQUE }
    }
    /// Nothing reads the part coordinates and the image offset of this material: they need not be handed from the vertex to the fragment shader
    fn lean(&self, m: &crate::scene::Material) -> bool {
        self.ext_lean && matches!(m.mode, 0 | 3) && m.ground_kind() < 2 && m.photo.is_none() && !m.has_tangent
    }
    /// Takes the short way through the shader (`Tune::plain_materials`)
    fn plain(&self, m: &crate::scene::Material, outdoor: bool) -> bool {
        self.tune.plain_materials && outdoor && m.mode == 0 && m.ground_kind() < 2 && self.lean(m) && m.roughness <= 0.0 && m.metal <= 0.0 && m.screen.is_none()
            && m.normal_map.is_none() && m.mr_map.is_none() && m.ao_map.is_none() && m.emissive_map.is_none() && m.panes == Default::default() && m.wire == Default::default()
    }
    /// Key of a pipeline compiled separately per material kind. None (shared) for alpha-cut materials and NATIVE_NOSPEC
    fn spec_key(&self, m: &crate::scene::Material, outdoor: bool) -> Option<SpecKey> {
        let pipe = self.pipe_of(m);
        (pipe != P_CUT && self.tune.material_pipelines).then(|| (pipe + if outdoor { 0 } else { 6 }, m.mode as i32, m.ground_kind() as i32, self.lean(m), self.plain(m, outdoor)))
    }
    /// Shared pipelines a material draws with when it has no per-material pipeline (kind with the indoor offset, plus the
    /// alpha-cut depth pre-pass pair)
    fn base_keys(&self, m: &crate::scene::Material, outdoor: bool) -> [usize; 3] {
        if self.spec_key(m, outdoor).is_some() { return [usize::MAX; 3]; }
        let pipe = self.pipe_of(m);
        let cut = pipe == P_CUT;
        [pipe + if outdoor { 0 } else { 6 }, if cut { 12 } else { usize::MAX }, if cut { 13 } else { usize::MAX }]
    }
    /// Pipelines not built yet that these parts draw with (`fades`: their screen-door variants as well)
    fn missing<'a>(&self, parts: impl Iterator<Item = &'a crate::scene::Part>, fades: &[crate::scene::Part], sea: bool, outdoor: bool) -> Vec<PipeId> {
        let mut ids = vec![];
        let mut add = |m: &crate::scene::Material, fade: bool| {
            if let Some(k) = self.spec_key(m, outdoor) { ids.push(PipeId::Spec(k)); if fade { ids.push(PipeId::FadeSpec(k)); } }
            for k in self.base_keys(m, outdoor) { if k < self.dry.pipes.len() { ids.push(PipeId::Base(k)); if fade { ids.push(PipeId::FadeBase(k)); } } }
            let pipe = self.pipe_of(m);
            if m.display && pipe >= P_BLEND { ids.push(PipeId::Display(pipe + if outdoor { 0 } else { 6 })); }
        };
        for q in parts.flat_map(|p| &p.prims) { add(&q.mat, false); }
        for q in fades.iter().flat_map(|p| &p.prims) { add(&q.mat, true); }
        if sea { add(&crate::sea::material(&crate::sea::Sea::default()), false); }
        ids.sort_unstable(); ids.dedup();
        ids.retain(|&id| !self.built(id)); ids
    }
    /// Place of a display-space pipeline in disp_pipes
    pub(crate) fn disp_slot(k: usize) -> usize { if k >= 6 { k - 6 - P_BLEND + 2 } else { k - P_BLEND } }
    fn built(&self, id: PipeId) -> bool {
        match id {
            PipeId::Spec(k) => self.spec_of.contains_key(&k),
            PipeId::Base(k) => self.dry.pipes[k].is_some(),
            PipeId::Display(k) => self.dry.disp_pipes[Self::disp_slot(k)].is_some(),
            PipeId::FadeSpec(k) => self.spec_of.get(&k).and_then(|&i| self.dry.dspec.get(i)).is_some_and(|p| p.is_some()),
            PipeId::FadeBase(k) => self.dry.dpipes[k].is_some(),
        }
    }
    fn store(&mut self, id: PipeId, p: wgpu::RenderPipeline) {
        if self.built(id) { return; }
        if let PipeId::Spec(k) = id { self.spec_of.insert(k, self.dry.spec.len()); }
        self.dry.put(&self.spec_of, id, p);
        self.pipe_ids.push(id);
    }
    /// Build a pipeline here and now if it is not there yet
    fn ensure(&mut self, id: PipeId) { if !self.built(id) { let p = id.make(&self.device, &self.kit); self.store(id, p); } }
    /// Prebuild work this scene needs (material pipelines not yet built + clouds/grass if outdoor)
    pub fn warm(&self, scene: &Scene) -> Warm { self.warm_with(scene, WarmExtra::default()) }
    /// [`Renderer::warm`], also for what comes after the scene: groups that will fade, an open sea
    pub fn warm_with(&self, scene: &Scene, extra: WarmExtra) -> Warm {
        let outdoor = scene.env.is_some();
        Warm { device: self.device.clone(), queue: self.queue.clone(), kit: self.kit.clone(), ids: self.missing(scene.parts.iter(), extra.fades, extra.sea, outdoor), outdoor, frame_bgl: self.frame_bgl.clone(), quality: self.quality.name, shader_src: self.shader_src.clone(), cloud_taa: self.tune.cloud_taa }
    }
    /// Upload the scene with prebuilt results (set_scene + clouds/grass). Elapsed time \[ms\]
    pub fn set_scene_warmed(&mut self, scene: &Scene, w: Warmed) -> f64 {
        for (id, p) in w.pipes { self.store(id, p); }
        let ms = self.set_scene(scene);
        self.clouds = w.clouds.filter(|_| w.outdoor);
        self.grass = w.grass.filter(|_| w.outdoor);
        if self.diag.verbose { println!("volumetric clouds: {}, grass: {}", if self.clouds.is_some() { "on" } else { "off" }, if self.grass.is_some() { "on" } else { "off" }); }
        ms
    }
    /// Build all pipelines the parts need at once before upload (DX12 FXC takes seconds each, so one at a time while uploading makes a scene load long)
    fn warm_spec(&mut self, parts: &[crate::scene::Part], outdoor: bool) {
        let ids = self.missing(parts.iter(), &[], false, outdoor);
        for (id, p) in PipeId::make_all(&ids, &self.device, &self.kit, &|| {}) { self.store(id, p); }
    }
    fn upload_part(&mut self, part: &crate::scene::Part, img_views: &[ImgView], outdoor: bool) -> Option<(PartGpu, Vec<Draw>)> { self.upload_part_with(part, img_views, outdoor, None) }
    /// `geo` = buffers and bounds filled beforehand (groups.rs)
    fn upload_part_with(&mut self, part: &crate::scene::Part, img_views: &[ImgView], outdoor: bool, mut geo: Option<groups::Geo>) -> Option<(PartGpu, Vec<Draw>)> {
        if part.instances.is_empty() { return None; }
        let lod_on = self.tune.lod;
        let data: Vec<[f32; 20]> = part.instances.iter().enumerate().map(|(i, m)| {
            let mut a = [0f32; 20]; put_mat(&mut a, m);
            let c = part.icol.as_ref().map(|c| c[i]).unwrap_or([1.0; 3]); a[16] = c[0]; a[17] = c[1]; a[18] = c[2]; a[19] = 1.0; a
        }).collect();
        // Bounding sphere in part space (center of the vertex box of all pieces, out to the farthest vertex)
        let (c, half, r) = match &geo {
            Some(g) => (g.center(), g.half(), g.r),
            None => {
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for p in &part.prims { for v in &p.verts { let q = Vec3::from(v.pos); lo = lo.min(q); hi = hi.max(q); } }
                let c = (lo + hi) * 0.5;
                (c, (hi - lo) * 0.5, part.prims.iter().flat_map(|p| p.verts.iter()).map(|v| Vec3::from(v.pos).distance(c)).fold(0.0f32, f32::max))
            }
        };
        let scl: Vec<f32> = part.instances.iter().map(|m| m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length())).collect();
        let sph: Vec<[f32; 4]> = part.instances.iter().zip(&scl).map(|(m, s)| { let w = m.transform_point3(c); [w.x, w.y, w.z, r * s] }).collect();
        let tris: u64 = part.prims.iter().map(|p| p.idx.len() as u64 / 3).sum();
        // LOD levels: versions simplified directly from the original with increasing error limits. Skipped unless reduced by more than 15 % from the previous level
        let mut prim_lods: Vec<Vec<Vec<u32>>> = part.prims.iter().map(|_| vec![]).collect();
        let mut welded: Vec<Option<(Vec<Vertex>, Vec<u32>)>> = part.prims.iter().map(|_| None).collect();
        let (mut lod_err, mut lod_tris) = (vec![0.0f32], vec![tris]);
        // Prebuilt LOD levels (terrain grid LOD, tree leaf thinning, lod::build); built here if absent
        let auto = if part.lods.is_empty() && part.lod_auto && lod_on { crate::lod::auto(part, &self.tune, self.diag.part_stats) } else { None };
        let levels = match &auto { Some(a) => { for (k, w) in a.welded.iter().enumerate() { welded[k] = w.clone(); } &a.levels } None => &part.lods };
        let lod_shape = auto.as_ref().map_or(part.lod_shape, |a| a.shape) << 1;
        for (e, ix) in levels {
            lod_err.push(e.max(*lod_err.last().unwrap())); lod_tris.push(ix.iter().map(|i| i.len() as u64 / 3).sum());
            for (k, i) in ix.iter().enumerate() { prim_lods[k].push(i.clone()); }
        }
        let nlev = lod_err.len();
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(&part.name), contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST });
        let n = data.len() as u32;
        let mut pg = PartGpu { ray: false, ray_all: false, blas: None, rayed: false, sea: part.prims.iter().any(|p| p.mat.mode == 5 && p.mat.ground), water: crate::passes::water_refl::patches(part), moving: false, gen: self.next_gen(), name: part.name.clone(), lsph: [c.x, c.y, c.z, r], half, buf, data, sph, scl, base: part.instances.clone(), lod_err, lod_shape, lod_tris, lv: vec![0; n as usize], keys: Vec::with_capacity(n as usize), blend: false, far: 0.0, dith: DITH_ALL, show: false, vis: vec![[(0, n, true); VIEWS]; nlev], skin: None, cl: crate::cull::visibility::Clusters::default(), cast: true };
        let mut draws = Vec::new();
        for p in &part.prims {
            let pk = part.prims.iter().position(|q| std::ptr::eq(q, p)).unwrap();
            if p.idx.is_empty() && prim_lods[pk].iter().all(|i| i.is_empty()) { continue; }
            // With LOD levels, merged vertices and indices (same shape as the original)
            let (vs, i0): (&[Vertex], &[u32]) = match (&welded[pk], nlev > 1) { (Some((v, i)), true) => (v, i), _ => (&p.verts, &p.idx) };
            let (vb, lods) = if let Some(g) = &mut geo {
                let (vb, ibs) = g.bufs[pk].clone();
                let n = std::iter::once(p.idx.len()).chain(prim_lods[pk].iter().map(|i| i.len()));
                (vb, ibs.into_iter().zip(n).map(|(b, n)| (b, n as u32)).collect())
            } else {
            let more = crate::rays::input(self.rays.is_some());
            let vb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(vs), usage: wgpu::BufferUsages::VERTEX | more });
            let mk_ib = |idx: &[u32]| (self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(idx), usage: wgpu::BufferUsages::INDEX | more }), idx.len() as u32);
            let mut lods = vec![mk_ib(i0)];
            for ix in &prim_lods[pk] { lods.push(mk_ib(ix)); }
            (vb, lods)
            };
            let m = &p.mat;
            // Live screen: colour image of an unlit material, emissive map of a lit one
            let scr = m.screen.and_then(|id| self.screens.get(id)).map(|s| &s.view);
            let (scr_col, scr_emi) = if m.unlit { (scr, None) } else { (None, scr) };
            let (mode, size, gain, turn, vary) = match (&m.image, &m.photo) {
                _ if scr_col.is_some() => (1.0, 1.0, 1.0, 0.0, 0.0),
                (Some(_), _) => (1.0, 1.0, 1.0, 0.0, 0.0),
                (None, Some(p)) => (2.0, p.size, p.gain, p.turn as u8 as f32, p.vary as u8 as f32),
                _ => (0.0, 1.0, 1.0, 0.0, 0.0),
            };
            let pbr_flags = if self.tune.pbr {
                ((m.normal_map.is_some() as u32)
                    | ((m.mr_map.is_some() as u32) << 1)
                    | ((m.ao_map.is_some() as u32) << 2)
                    | ((m.emissive_map.is_some() as u32) << 3)
                    | ((m.has_tangent as u32) << 4)
                    | ((scr_emi.is_some() as u32) << 3)) as f32
            } else {
                ((scr_emi.is_some() as u32) << 3) as f32
            };
            let pbr = [
                if self.tune.pbr { m.roughness } else { 0.0 },
                if m.normal_scale > 0.0 { m.normal_scale } else { 1.0 },
                if m.ao_strength > 0.0 { m.ao_strength } else { 1.0 },
                pbr_flags,
            ];
            let pbr_uv = if m.pbr_uv[2] == 0.0 && m.pbr_uv[3] == 0.0 { [m.pbr_uv[0], m.pbr_uv[1], 1.0, 1.0] } else { m.pbr_uv };
            let mu = MatU { base: m.base, emissive: [m.emissive[0], m.emissive[1], m.emissive[2], m.metal], flags: [mode, size, gain, m.cut], photo: [turn, vary, m.unlit as u8 as f32, m.ground_kind() as f32], extra: [layer_pull(m.layer), m.mode as f32, m.swap[0], m.swap[1]], imp: if m.mode == 0 { [m.imp[0], m.imp[1], (m.no_receive as u8 | (m.billboard as u8) << 1) as f32, m.imp[3]] } else { m.imp }, ext: m.ext, dith: [0.0, 1.0, 0.0, 0.0], pbr, pbr_uv, skin: [0; 4], pane: [m.panes.size[0], m.panes.size[1], m.panes.tilt, m.panes.bow], wire: [m.wire.pitch[0], m.wire.pitch[1], m.wire.width, m.glow_ch.min(GLOW_CHANNELS as u8 - 1) as f32] };
            if m.is_lake() && self.ripples.is_none() { let t = crate::sea::ripples(); self.ripples = Some(self.mipped_views(t.w, t.h, &t.rgba).lin); }
            let mat = {
                let tvw = scr_col.or(m.image.or(m.photo.as_ref().map(|p| p.image)).and_then(|i| img_views.get(i)).map(|v| &v.srgb)).unwrap_or(&self.white);
                // a tree impostor keeps its baked normals in the linear view of its image
                let nrm_v = m.normal_map.or(m.image.filter(|_| m.mode == 4)).and_then(|i| img_views.get(i)).map(|v| &v.lin).unwrap_or(&self.flat_nrm);
                let nrm_v = self.ripples.as_ref().filter(|_| m.is_lake()).unwrap_or(nrm_v);
                let mr_v = m.mr_map.and_then(|i| img_views.get(i)).map(|v| &v.lin).unwrap_or(&self.white_lin);
                let ao_v = m.ao_map.and_then(|i| img_views.get(i)).map(|v| &v.lin).unwrap_or(&self.white_lin);
                let emi_v = scr_emi.or(m.emissive_map.and_then(|i| img_views.get(i)).map(|v| &v.srgb)).unwrap_or(&self.white);
                let views = [tvw, nrm_v, mr_v, ao_v, emi_v].map(|v| v.clone());
                self.mats.get(&self.device, &self.mat_bgl, &self.s_rep, mu, views)
            };
            let pipe = self.pipe_of(m);
            let disp = m.display && pipe >= P_BLEND;
            if disp { self.ensure(PipeId::Display(pipe + if outdoor { 0 } else { 6 })); }
            let cast = !m.blend && !m.add && !m.ground && !m.unlit && !m.no_cast;
            // Alpha-cut materials share the two depth pre-pass pipelines. Others use pipelines compiled per material kind (disabled with NATIVE_NOSPEC)
            let pso = self.spec_key(m, outdoor).map(|key| { self.ensure(PipeId::Spec(key)); self.spec_of[&key] });
            for k in self.base_keys(m, outdoor) { if k < self.dry.pipes.len() { self.ensure(PipeId::Base(k)); } }
            let n0 = lods[0].1;
            draws.push(Draw { vb, lods, inst: usize::MAX, mat, pipe, cast, ray: cast && pipe != P_CUT && m.billboard as u8 == 0 && n0 >= 3, show: !m.shadow_only, pso, dr: DITH_ALL, dith: false, disp });
        }
        pg.cast = draws.iter().any(|d| d.cast);
        pg.ray = draws.iter().any(|d| d.ray); pg.ray_all = draws.iter().all(|d| d.ray || !d.cast);
        pg.cl = crate::cull::visibility::Clusters::new(&pg.sph, &pg.scl);
        Some((pg, draws))
    }
    fn make_frame_bg(&self, frame_buf: &wgpu::Buffer, res: &FrameRes) -> wgpu::BindGroup { self.make_frame_bg_with(frame_buf, res, None) }
    /// `sun` replaces the scene's sun shadow map (binding 8)
    fn make_frame_bg_with(&self, frame_buf: &wgpu::Buffer, res: &FrameRes, sun: Option<&wgpu::TextureView>) -> wgpu::BindGroup {
        let tv = wgpu::BindingResource::TextureView;
        let mut e: Vec<wgpu::BindGroupEntry> = res.views.iter().map(|(b, v)| wgpu::BindGroupEntry { binding: *b, resource: tv(if *b == 8 { sun.unwrap_or(v) } else { v }) }).collect();
        e.extend([
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.s_lin) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.s_cmp) },
            wgpu::BindGroupEntry { binding: 21, resource: self.light_culler.counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 22, resource: self.light_culler.indices_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: self.joint_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 24, resource: tv(&self.ibl.env_view) },
            wgpu::BindGroupEntry { binding: 25, resource: tv(&self.ibl.brdf_view) },
            wgpu::BindGroupEntry { binding: 26, resource: tv(&self.fix.view) },
            wgpu::BindGroupEntry { binding: 27, resource: self.fix.vp_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 28, resource: tv(&self.probes.view) },
            wgpu::BindGroupEntry { binding: 29, resource: self.probes.buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 30, resource: tv(&self.moon_view) },
            wgpu::BindGroupEntry { binding: 32, resource: tv(&self.sea_grids.mask) },
            wgpu::BindGroupEntry { binding: 33, resource: tv(&self.sea_grids.field) },
            wgpu::BindGroupEntry { binding: 34, resource: tv(&self.sea_grids.bend) },
            wgpu::BindGroupEntry { binding: 37, resource: tv(&self.sea_grids.rocks) },
            wgpu::BindGroupEntry { binding: 36, resource: tv(self.sea_grids.net.as_ref().unwrap_or(&self.sea_grids.none)) },
        ]);
        if let Some(r) = &self.rays { e.push(wgpu::BindGroupEntry { binding: crate::rays::BINDING, resource: r.tlas.as_binding() }); }
        e.extend(res.ext.iter().enumerate().map(|(k, r)| wgpu::BindGroupEntry { binding: crate::ext::EXT_BINDING0 + k as u32, resource: match r { ExtRes::Buf(b) => b.as_entire_binding(), ExtRes::Tex(t) => tv(t) } }));
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("frame"), layout: &self.frame_bgl, entries: &e })
    }
    /// Rebuilds the scene's frame bind group and the probe capture groups after a resource they hold was replaced
    fn rebuild_frame_bgs(&mut self) {
        let Some(sc) = &self.scene else { return };
        let bg = self.make_frame_bg(&sc.frame_buf, &sc.frame_res);
        let cap: Vec<wgpu::BindGroup> = self.probes.frame_bufs.iter().map(|b| self.make_frame_bg_with(b, &sc.frame_res, Some(&self.probes.sh_view))).collect();
        let wr_bg = self.water_refl_tex.as_ref().map(|w| self.make_frame_bg(&w.frame_buf, &sc.frame_res));
        self.scene.as_mut().expect("scene").frame_bg = bg;
        self.probes.frame_bgs = cap;
        if let (Some(w), Some(bg)) = (&mut self.water_refl_tex, wr_bg) {
            w.frame_bg = Some(bg);
            w.invalidate();
        }
    }
    fn next_gen(&mut self) -> u32 { self.gen_n = self.gen_n.wrapping_add(1).max(1); self.gen_n }

    /// Add parts after scene upload (models that appear later, cells of a wide area). Reuses slots of removed parts. None if there is no scene or no free slot.
    /// Re-sorts the draw order, and grows the visible-instance buffer if too small (allocation only outside a frame)
    pub fn add_part(&mut self, d: PartDesc) -> Option<PartId> {
        self.scene.as_ref()?;
        let img_views: Vec<ImgView> = d.images.iter().map(|im| self.mipped_views(im.w, im.h, &im.rgba)).collect();
        let outdoor = self.scene.as_ref().is_some_and(|s| s.outdoor);
        let x = self.upload_part(&d.part, &img_views, outdoor)?;
        self.insert_parts(vec![x]).pop()
    }
    /// Upload an image that any number of parts may use (`add_part_shared`). Keeps nothing in main memory
    pub fn add_image(&mut self, im: &crate::scene::Image) -> u32 {
        let v = self.mipped_views(im.w, im.h, &im.rgba);
        match self.shared.iter().position(|s| s.is_none()) { Some(k) => { self.shared[k] = Some(v); k as u32 } None => { self.shared.push(Some(v)); self.shared.len() as u32 - 1 } }
    }
    /// Give the number back. Parts that use the image keep it
    pub fn remove_image(&mut self, id: u32) { if let Some(s) = self.shared.get_mut(id as usize) { *s = None; } }
    /// Like `add_part`, but the image numbers in the materials are those of `add_image`
    pub fn add_part_shared(&mut self, part: crate::scene::Part) -> Option<PartId> {
        let outdoor = self.scene.as_ref()?.outdoor;
        let white = ImgView { srgb: self.white.clone(), lin: self.white_lin.clone() };
        let views: Vec<ImgView> = self.shared.iter().map(|v| v.clone().unwrap_or_else(|| white.clone())).collect();
        let x = self.upload_part(&part, &views, outdoor)?;
        self.insert_parts(vec![x]).pop()
    }
    /// The GPU queue, to wait for the frames drawn so far
    pub fn queue(&self) -> &wgpu::Queue { &self.queue }
    /// Put uploaded parts into free slots (generation 0) or at the end and re-sort the draw order once. Grows the visible-instance buffer if too small (allocation only outside a frame)
    fn insert_parts(&mut self, items: Vec<(PartGpu, Vec<Draw>)>) -> Vec<PartId> {
        let Some(sc) = self.scene.as_mut() else { return vec![] };
        let mut ids = Vec::with_capacity(items.len());
        for (pg, mut pd) in items {
            let gen = pg.gen;
            let idx = match sc.parts.iter().position(|p| p.gen == 0) { Some(i) => { sc.parts[i] = pg; i } None => { sc.parts.push(pg); sc.parts.len() - 1 } };
            for dr in &mut pd { dr.inst = idx; }
            sc.draws.extend(pd);
            ids.push(PartId { idx: idx as u32, gen });
        }
        Self::reorder(sc);
        sc.rev += 1;
        let total: usize = sc.parts.iter().map(|p| p.data.len()).sum();
        grow_vis(&self.device, sc, total * if self.spot_req { VIEWS } else { VIEWS_NO_SPOT });
        ids
    }
    /// Remove a part: drop its draws and free the slot (generation 0). Stale handles change nothing
    pub fn remove_part(&mut self, id: PartId) {
        let Some(sc) = self.scene.as_mut() else { return };
        if Self::drop_part(sc, &mut self.joints, id) { Self::reorder(sc); sc.rev += 1; }
    }
    /// Attach a skeletal skinning joint palette of `joint_count` bones to an uploaded part (initialised to identity). All its instances share the pose.
    /// A part that already has a palette swaps it for the new one. Removing the part gives its joints back.
    /// Returns `false` and changes nothing if the handle is stale, `joint_count == 0`, or no gap in the joint buffer (`Options::max_joints`) is long enough.
    pub fn set_part_skin(&mut self, id: PartId, joint_count: usize) -> bool { self.set_part_palettes(id, joint_count, 1) }
    /// As `set_part_skin`, with `palettes` poses of `joint_count` bones each (`joint_count * palettes` joints of the buffer). Every instance starts with
    /// pose 0; `update_instance_palettes` chooses another, `update_joints_of` sets a pose. Any number of instances may share a pose
    pub fn set_part_palettes(&mut self, id: PartId, joint_count: usize, palettes: usize) -> bool {
        let valid = self.scene.as_ref().and_then(|s| s.parts.get(id.idx as usize)).is_some_and(|p| p.gen == id.gen && id.gen != 0);
        if !valid { return false; }
        self.attach_skin_idx(id.idx as usize, joint_count, palettes)
    }
    fn attach_skin_idx(&mut self, idx: usize, joint_count: usize, palettes: usize) -> bool {
        let Some(sc) = self.scene.as_mut() else { return false };
        let Some(total) = joint_count.checked_mul(palettes).and_then(|n| u32::try_from(n).ok()) else { return false };
        if total == 0 { return false; }
        let off = match sc.parts[idx].skin {
            Some(s) if s.range().1 == total => s.off,
            old => {
                let Some(o) = self.joints.take(total) else { return false };
                if let Some(s) = old { self.joints.give(s.range()); }
                o
            }
        };
        let count = joint_count as u32;
        let p = &mut sc.parts[idx];
        p.skin = Some(SkinGpu { off, joints: count, palettes: palettes as u32 });
        for d in &mut p.data { d[INST_PALETTE] = 0.0; }
        let ids = vec![Mat4::IDENTITY.to_cols_array_2d(); total as usize];
        self.queue.write_buffer(&self.joint_buf, off as u64 * 64, bytemuck::cast_slice(&ids));
        let skin_u = if self.tune.skinning { [off + 1, count, 0, 0] } else { [0; 4] };
        for d in sc.draws.iter_mut().filter(|d| d.inst == idx) {
            let (u, v) = (MatU { skin: skin_u, ..d.mat.u }, d.mat.views.clone());
            d.mat = if d.dith { self.mats.own(&self.device, &self.mat_bgl, &self.s_rep, u, v) } else { self.mats.get(&self.device, &self.mat_bgl, &self.s_rep, u, v) };
        }
        sc.bundles = None;
        true
    }
    /// Joint matrices in use and the most there is room for (`Options::max_joints`)
    pub fn joint_stats(&self) -> (u32, u32) { (self.joints.used(), self.joints.capacity()) }
    /// Update the joint skinning matrices (`joint_world * inverse_bind`) for a skinned part (its pose 0).
    /// Accepts either a `PartId` (from `add_part`) or a scene part index via `update_joints_at`. Zero allocation.
    pub fn update_joints(&mut self, id: PartId, matrices: &[Mat4]) {
        let Some(s) = self.part_gpu(id).and_then(|p| p.skin) else { return };
        self.write_joints(s, 0, &matrices[..matrices.len().min(s.joints as usize)]);
    }
    /// Set pose `palette` of a part with several (`set_part_palettes`). Matrices beyond one pose go on into the next ones, so all poses
    /// of a part can be given in one call (the cheapest way). Zero allocation
    pub fn update_joints_of(&mut self, id: PartId, palette: u32, matrices: &[Mat4]) {
        let Some(s) = self.part_gpu(id).and_then(|p| p.skin) else { return };
        self.write_joints(s, palette, matrices);
    }
    fn write_joints(&self, s: SkinGpu, palette: u32, matrices: &[Mat4]) {
        let n = matrices.len().min((s.palettes.saturating_sub(palette) * s.joints) as usize);
        if n > 0 { self.queue.write_buffer(&self.joint_buf, (s.off + palette * s.joints) as u64 * 64, bytemuck::cast_slice(&matrices[..n])); }
    }
    /// Update the joint skinning matrices for a skinned part uploaded via `set_scene` by its `scene.parts` index.
    pub fn update_joints_at(&mut self, part_index: usize, matrices: &[Mat4]) {
        let Some(s) = self.scene.as_ref().and_then(|s| s.parts.get(part_index)).filter(|p| p.gen != 0).and_then(|p| p.skin) else { return };
        self.write_joints(s, 0, &matrices[..matrices.len().min(s.joints as usize)]);
    }
    /// Choose the pose of instances offset.. of a part with several (`set_part_palettes`). A number past the last pose gives the last. Stays with the
    /// instance when `update_instances` moves it
    pub fn update_instance_palettes(&mut self, id: PartId, offset: u32, palettes: &[u32]) {
        let Some(s) = self.part_gpu(id).and_then(|p| p.skin) else { return };
        self.write_inst(id, offset, palettes.len(), |d, k| d[INST_PALETTE] = palettes[k].min(s.palettes - 1) as f32);
    }
    /// Two values for each of the instances offset.. that shader extensions read as `v.m1.w` and `v.m2.w` in `ext_pose` and `ext_vs` (0 until set). They
    /// stay with the instance when `update_instances` moves it, and hold in every pass, shadow maps included
    pub fn update_instance_values(&mut self, id: PartId, offset: u32, values: &[[f32; 2]]) {
        self.write_inst(id, offset, values.len(), |d, k| { d[INST_VALUES[0]] = values[k][0]; d[INST_VALUES[1]] = values[k][1]; });
    }
    fn write_inst(&mut self, id: PartId, offset: u32, n: usize, f: impl Fn(&mut [f32; 20], usize)) {
        let Some(sc) = &mut self.scene else { return };
        let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) else { return };
        for (k, d) in p.data.iter_mut().skip(offset as usize).take(n).enumerate() { f(d, k); }
        // Drawn from the packed list from now on, like instances that move
        if !p.moving { p.moving = true; sc.rev += 1; }
    }
    fn drop_part(sc: &mut SceneGpu, joints: &mut crate::joints::JointPool, id: PartId) -> bool {
        let i = id.idx as usize;
        if sc.parts.get(i).is_none_or(|p| p.gen != id.gen || id.gen == 0) { return false; }
        sc.draws.retain(|d| d.inst != i);
        let p = &mut sc.parts[i];
        if let Some(s) = p.skin.take() { joints.give(s.range()); }
        p.gen = 0; p.data.clear(); p.sph.clear(); p.scl.clear(); p.base.clear(); p.lv.clear(); p.keys.clear(); p.cl.clear(); p.show = false; p.blend = false; p.blas = None; p.rayed = false;
        for v in &mut p.vis { *v = [(0, 0, false); VIEWS]; }
        true
    }
    /// Re-sync the draw order (opaque → double-sided → decal → blended film → additive, grouped by pipeline) and parts' transparency/visibility flags
    /// Apply a screen-door range to parts and rewrite it into their draws' material values; draws that leave the full range switch to dithered pipeline variants
    pub(crate) fn set_parts_dither(&mut self, ids: &[PartId], r: [f32; 2]) {
        let Some(sc) = self.scene.as_mut() else { return };
        for id in ids { if let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) { p.dith = r; } }
        let mut need = std::mem::take(&mut self.dith_need);
        need.clear();
        let (parts, draws) = (&sc.parts, &mut sc.draws);
        let mut toggled = false;
        for d in draws.iter_mut() {
            let r = parts[d.inst].dith;
            if d.dr == r { continue; }
            d.dr = r;
            let on = r[0] > 0.0 || r[1] < 1.0;
            // Fading draws get a material of their own (rewritten in place each step) and go back to the shared one at the end
            if on != d.dith {
                let (u, v) = (MatU { dith: [r[0], r[1], 0.0, 0.0], ..d.mat.u }, d.mat.views.clone());
                d.mat = if on { self.mats.own(&self.device, &self.mat_bgl, &self.s_rep, u, v) } else { self.mats.get(&self.device, &self.mat_bgl, &self.s_rep, u, v) };
            } else { self.queue.write_buffer(&d.mat.buf, DITH_OFF, bytemuck::cast_slice(&[r[0], r[1], 0.0, 0.0])); }
            if on != d.dith { d.dith = on; toggled = true; if on { need.push((d.pipe, d.pso)); } }
        }
        if toggled { sc.bundles = None; }
        let outdoor = sc.outdoor;
        for &(pipe, pso) in &need { self.ensure_dither(pipe, pso, outdoor); }
        self.dith_need = need;
    }
    /// Build the dithered variant a draw needs (alpha-cut materials also need the depth pre-pass pair)
    fn ensure_dither(&mut self, pipe: usize, pso: Option<usize>, outdoor: bool) {
        if let Some(i) = pso {
            let Some((&key, _)) = self.spec_of.iter().find(|(_, &v)| v == i) else { return };
            return self.ensure(PipeId::FadeSpec(key));
        }
        let ks = [pipe + if outdoor { 0 } else { 6 }, if pipe == P_CUT { 12 } else { usize::MAX }, if pipe == P_CUT { 13 } else { usize::MAX }];
        for k in ks { if k < self.dry.dpipes.len() { self.ensure(PipeId::FadeBase(k)); } }
    }
    fn reorder(sc: &mut SceneGpu) {
        sc.bundles = None;
        sc.draws.sort_by_key(Draw::order);
        for p in &mut sc.parts { p.blend = false; p.show = false; }
        for d in &sc.draws { if d.pipe >= P_BLEND { sc.parts[d.inst].blend = true; } if d.show { sc.parts[d.inst].show = true; } }
        sc.opaque_order = (0..sc.draws.len()).filter(|&i| sc.draws[i].pipe < P_BLEND && sc.draws[i].pipe != P_CUT).collect();
        sc.blend_order = (0..sc.draws.len()).filter(|&i| sc.draws[i].pipe >= P_BLEND && !sc.draws[i].disp).collect();
        sc.disp_order = (0..sc.draws.len()).filter(|&i| sc.draws[i].disp).collect();
    }

    /// Diagnostics: draw call count last frame (main view, shadow) and the scene's part and draw counts. Counted when called (not counted inside a frame)
    pub fn draw_stats(&self) -> (u32, u32, usize, usize) {
        let Some(sc) = &self.scene else { return (0, 0, 0, 0) };
        let calls = |k: usize, f: &dyn Fn(&Draw) -> bool| sc.draws.iter().filter(|d| f(d)).map(|d| d.lods.iter().enumerate().filter(|(l, x)| x.1 > 0 && sc.parts[d.inst].vis[*l][k].1 > 0).count() as u32).sum::<u32>();
        (calls(0, &|d| d.show), calls(1, &|d| d.cast), sc.parts.iter().filter(|p| p.gen != 0).count(), sc.draws.len())
    }
    /// Find a part handle by name (once, after scene upload)
    pub fn part(&self, name: &str) -> Option<PartId> { let ps = &self.scene.as_ref()?.parts; let i = ps.iter().position(|p| p.gen != 0 && p.name == name)?; Some(PartId { idx: i as u32, gen: ps[i].gen }) }
    fn part_gpu(&self, id: PartId) -> Option<&PartGpu> { self.scene.as_ref()?.parts.get(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) }
    /// Instance count (0 for stale handles)
    pub fn slots(&self, id: PartId) -> u32 { self.part_gpu(id).map(|p| p.data.len() as u32).unwrap_or(0) }
    /// Instance matrices at scene upload (empty for stale handles)
    pub fn base(&self, id: PartId) -> &[Mat4] { self.part_gpu(id).map(|p| p.base.as_slice()).unwrap_or(&[]) }
    /// Change only instances offset..: recompute bounding spheres and scales, upload only that range to the GPU. Zero-scale matrices (HIDDEN) are always culled
    pub fn update_instances(&mut self, id: PartId, offset: u32, mats: &[Mat4]) {
        let Some(sc) = &mut self.scene else { return };
        let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) else { return };
        let o = offset as usize;
        if o >= p.data.len() { return; }
        let n = mats.len().min(p.data.len() - o);
        if n == 0 { return; }
        for (k, m) in mats[..n].iter().enumerate() {
            let j = o + k;
            put_mat(&mut p.data[j], m);
            let s = m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length());
            if s == 0.0 { p.sph[j] = [0.0, 0.0, 0.0, f32::NEG_INFINITY]; p.scl[j] = 1e-6; continue; }
            let w = m.transform_point3(Vec3::new(p.lsph[0], p.lsph[1], p.lsph[2]));
            p.sph[j] = [w.x, w.y, w.z, p.lsph[3] * s]; p.scl[j] = s;
        }
        p.cl.dirty = true;
        // Not uploaded to the GPU separately: next frame's selection packs instances into the visible-instance buffer and uploads once
        if !p.moving { p.moving = true; sc.rev += 1; }
    }
    /// Sun shadows by rays (`Tune::ray_shadows`): None = not asked for when the renderer was created, or the device cannot
    pub fn ray_shadows(&self) -> Option<bool> { self.rays.as_ref().map(|r| r.on) }
    /// Switch them on or off (nothing happens where `ray_shadows` is None)
    pub fn set_ray_shadows(&mut self, on: bool) { if let Some(r) = &mut self.rays { r.on = on; } }
    /// Meshes are still being prepared for the rays; their parts keep to the shadow maps until then, so nothing is missing meanwhile
    pub fn ray_shadows_pending(&self) -> bool { self.rays.as_ref().is_some_and(|r| r.pending()) }
    /// Instances the sun rays are traced against, and triangles of their meshes (each mesh counted once)
    pub fn ray_stats(&self) -> (u32, u64) { self.rays.as_ref().map_or((0, 0), |r| (r.placed, r.tris)) }
    /// Ground height for the far shadow cascade (so that when flying high, the ground below the focus stays within the cascade depth). None = focus height
    pub fn set_shadow_ground(&mut self, z: Option<f32>) { self.shadow_ground = z; }
    /// Sharp sun shadows around one spot, on top of the cascades: `(center, half width [m])`, `None` = off (default). Made for a small
    /// thing the camera follows (a drone of 0.5 m needs millimeters where the near cascade has centimeters): set it every frame to the
    /// thing's position, with a half width that holds the thing and its shadow on the ground nearby (1 to 3 m for small drones). The map
    /// has 1024 texels (512 at quality low) and is redrawn every frame with whatever casts into the square, far things included.
    /// Needs sun shadows (`Env::shadow`)
    pub fn set_shadow_detail(&mut self, d: Option<([f32; 3], f32)>) { self.shadow_detail = d.filter(|d| d.1 > 0.0); }
    /// Change only instance colors (icol) offset.. (instance matrices unchanged)
    pub fn update_instance_colors(&mut self, id: PartId, offset: u32, cols: &[[f32; 3]]) {
        let Some(sc) = &mut self.scene else { return };
        let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) else { return };
        let o = offset as usize;
        for (k, c) in cols.iter().enumerate() { if let Some(d) = p.data.get_mut(o + k) { d[16] = c[0]; d[17] = c[1]; d[18] = c[2]; } }
        p.moving = true;
    }
    /// Change only instance alpha offset.. (1 = as uploaded). Fades standard-material instances: blended materials multiply their alpha,
    /// alpha-cut materials dither it per pixel, alpha-to-coverage materials scale their coverage; opaque materials ignore it.
    /// Below 0.5 the instance stops casting shadows. Only the changed range is packed into the next frame's upload
    pub fn update_instance_alpha(&mut self, id: PartId, offset: u32, alpha: &[f32]) {
        let Some(sc) = &mut self.scene else { return };
        let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) else { return };
        let o = offset as usize;
        for (k, a) in alpha.iter().enumerate() { if let Some(d) = p.data.get_mut(o + k) { d[19] = a.clamp(0.0, 1.0); } }
        if !p.moving { p.moving = true; sc.rev += 1; }
    }
    /// Change the instance count (parts that borrow instances per cell on a shared mesh: cell forests). Added instances are hidden (zero-scale matrix), white and opaque. Mesh and material are unchanged;
    /// only the instance array and visible-instance buffer are reallocated, so call it rarely and outside a frame (allocates)
    pub fn set_instance_count(&mut self, id: PartId, n: u32) {
        let Some(sc) = &mut self.scene else { return };
        let Some(p) = sc.parts.get_mut(id.idx as usize).filter(|p| p.gen == id.gen && id.gen != 0) else { return };
        let n = n as usize;
        p.data.resize(n, std::array::from_fn(|k| if k < 16 { 0.0 } else { 1.0 })); p.sph.resize(n, [0.0, 0.0, 0.0, f32::NEG_INFINITY]); p.scl.resize(n, 1e-6); p.base.resize(n, Mat4::ZERO); p.lv.resize(n, 0);
        if p.keys.capacity() < n { p.keys.reserve(n - p.keys.len()); }
        p.cl.reserve(n);
        p.buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(&p.name), size: (n.max(1) * 80) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        p.moving = true;
        sc.bundles = None;
        sc.rev += 1;
        let total: usize = sc.parts.iter().map(|p| p.data.len()).sum();
        grow_vis(&self.device, sc, total * if self.spot_req { VIEWS } else { VIEWS_NO_SPOT });
    }
    /// Acquire the next frame's surface ahead (waits for the display to free one). Read input after acquiring. Surface acquire time is added to prof\[0\]
    pub fn acquire(&mut self) {
        if (self.target.late() || self.target.uncap()) && self.scene.is_some() { return; }
        let t0 = web_time::Instant::now();
        self.target.acquire_ahead(&self.device);
        self.prof[0] += t0.elapsed().as_secs_f64() * 1e3;
    }
    /// Attach the window surface (after windowless creation on another thread). Overlay also reuses the one used by the loading screen (uploaded textures kept)
    #[cfg(not(target_arch = "wasm32"))]
    fn attach_window(&mut self, wt: WindowTarget, ov: crate::overlay::Painter) {
        self.dpr = wt.dpr();
        self.target = Target::Window(wt);
        self.ov = ov;
        self.retarget();
    }
    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 { return; }
        self.target.resize(&self.device, w, h);
        self.retarget();
    }
    /// Change resolution scale (auto scale), device scale changed (moved to another display)
    /// Current quality tier name
    pub fn quality_name(&self) -> &'static str { self.quality.name }
    /// Switch the quality tier while running (for automatic step-down). Applied now: draw size cap, small-object culling,
    /// ground pattern layers, grass spacing (off at low), volumetric clouds (off at low). MSAA and the shadow map size stay as created
    /// (they need new pipelines and targets; the shadow size follows the tier at the next set_scene). Unknown names are ignored
    pub fn set_quality(&mut self, name: &str) {
        let Some(mut q) = crate::quality::QUALITY.iter().copied().find(|q| q.name == name) else { return };
        q.msaa = self.quality.msaa;
        q.shadow = self.quality.shadow;
        if let Some(v) = self.tune.macro_layers { q.macro_layers = v; }
        self.quality = q;
        let sp = crate::grass::spacing(q.name);
        if sp <= 0.0 { self.grass = None; } else if let Some(g) = &mut self.grass { g.set_spacing(sp); }
        if q.name == "low" { self.clouds = None; }
        if let Some(sc) = &mut self.scene { sc.frame_u.macro_hi[3] = q.macro_layers as f32; }
        self.retarget();
    }
    pub fn set_scale(&mut self, scale: f32, dpr: f32) { self.scale = scale; self.dpr = dpr; self.retarget(); }
    fn retarget(&mut self) {
        let (w, h) = self.target.size();
        self.rsize = crate::quality::render_size(w, h, self.dpr, &self.quality, self.scale);
        let msaa = if self.quality.msaa { MSAA } else { 1 };
        if let Some(wr) = &mut self.water_refl_tex {
            wr.resize(&self.device, self.scene_fmt, msaa, self.rsize);
        }
        let refl_v = self.water_refl_tex.as_ref().map(|w| &w.view).unwrap_or(&self.refl_dummy_v);
        self.tg = make_targets(&self.device, self.target.format(), self.scene_fmt, (w, h), self.rsize, msaa, &self.blit_bgl, &self.s_lin, self.target.late(), &self.grab_bgl, self.grab, self.tune.half_res_scene_copy, self.tune.post.active(), &mut self.post, refl_v);
        if let Some(hr) = &mut self.half_res { hr.invalidate_bg(); }
        self.hist_vp = None;
        self.post.invalidate_bgs();
        self.particles.invalidate_sim_bg();
        if let Some(sc) = &mut self.scene { sc.bundles = None; } // scene copy bind group (group 2) changes
    }
    /// Add a live screen of `size` pixels (see the `screens` module). It starts black. Screens outlive scenes
    pub fn add_screen(&mut self, size: [u32; 2]) -> crate::screens::ScreenId { let f = self.target.format(); self.screens.add(&self.device, f, size) }
    /// Remove a screen. Materials already showing it keep its last image until their part is removed
    pub fn remove_screen(&mut self, id: crate::screens::ScreenId) { self.screens.remove(id); }
    /// Size of a screen in pixels (None for a removed screen)
    pub fn screen_size(&self, id: crate::screens::ScreenId) -> Option<[u32; 2]> { self.screens.get(id).map(|s| s.size) }
    /// Write pixels into a screen: `rgba` = RGBA8 sRGB rows with no padding (`size[0]` × `size[1]` × 4 bytes) placed at `pos`.
    /// Returns false (and writes nothing) for a removed screen, a rectangle outside it, or too little data
    pub fn write_screen(&mut self, id: crate::screens::ScreenId, pos: [u32; 2], size: [u32; 2], rgba: &[u8]) -> bool {
        let Some(s) = self.screens.get(id) else { return false };
        let n = size[0] as usize * size[1] as usize * 4;
        if size[0] == 0 || size[1] == 0 || pos[0] + size[0] > s.size[0] || pos[1] + size[1] > s.size[1] || rgba.len() < n { return false; }
        let bgra = matches!(s.tex.format(), wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm);
        let data = if bgra {
            let sw = &mut self.screens.swz;
            sw.clear(); sw.extend_from_slice(&rgba[..n]);
            for c in sw.chunks_exact_mut(4) { c.swap(0, 2); }
            &self.screens.swz[..]
        } else { &rgba[..n] };
        let s = self.screens.get(id).expect("screen");
        self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &s.tex, mip_level: 0, origin: wgpu::Origin3d { x: pos[0], y: pos[1], z: 0 }, aspect: wgpu::TextureAspect::All }, data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * 4), rows_per_image: Some(size[1]) }, wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 });
        true
    }
    /// Draw overlay triangles into a screen (same contract as the main overlay; logical coordinates × `ui.scale` = screen pixels).
    /// `clear` = background colour (linear) to clear to first, None = draw over the current image (an OSD over a camera feed).
    /// Texture ids are shared with the main overlay. Submits at once
    pub fn draw_screen(&mut self, id: crate::screens::ScreenId, ui: Ui, clear: Option<[f32; 3]>) -> bool {
        let Some(s) = self.screens.get(id) else { return false };
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.ov.pass(&self.device, &self.queue, &mut enc, &s.view, (s.size[0], s.size[1]), &ui, clear);
        self.queue.submit(Some(enc.finish()));
        true
    }
    /// Copy one screen into another of the same size (a delayed video frame from a ring of screens). Submits at once
    pub fn copy_screen(&mut self, src: crate::screens::ScreenId, dst: crate::screens::ScreenId) -> bool {
        let (Some(a), Some(b)) = (self.screens.get(src), self.screens.get(dst)) else { return false };
        if a.size != b.size || src == dst { return false; }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_texture(a.tex.as_image_copy(), b.tex.as_image_copy(), a.tex.size());
        self.queue.submit(Some(enc.finish()));
        true
    }
    /// Let the main overlay (and `draw_screen` of other screens) draw a screen as texture `tex` (a video feed in a rectangle of the HUD).
    /// Its colours read like the overlay's own textures (display values). Writing pixels to `tex` through the overlay is not allowed
    pub fn screen_in_overlay(&mut self, id: crate::screens::ScreenId, tex: crate::overlay::TexId) -> bool {
        let Some(s) = self.screens.get(id) else { return false };
        self.ov.put_view(&self.device, tex, &s.tex, &s.view_u);
        true
    }
    /// Read a screen back as RGBA8 sRGB rows (waits for the GPU: for captures and tests, not for every frame)
    pub fn read_screen(&mut self, id: crate::screens::ScreenId) -> Option<Vec<u8>> {
        let s = self.screens.get(id)?;
        let (w, h) = (s.size[0], s.size[1]);
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("screen-read"), size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(s.tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, s.tex.size());
        self.queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let data = buf.slice(..).get_mapped_range().ok()?;
        let bgra = matches!(s.tex.format(), wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm);
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h { for c in data[(y * bpr) as usize..(y * bpr + w * 4) as usize].chunks(4) { if bgra { px.extend_from_slice(&[c[2], c[1], c[0], c[3]]); } else { px.extend_from_slice(c); } } }
        Some(px)
    }
    /// Draw the scene seen from `v` into a screen (a camera feed: the FPV camera on a controller screen). The view's aspect should match the screen.
    /// Shares this frame's scene state with the main view: sun shadow maps and the picked lights are the main view's (from its last frame),
    /// LOD levels and culling follow this camera. Shadows therefore appear in the feed only within the main view's shadow boxes: when the feed's
    /// camera is far from the viewer, centre them on it (`View::focus` of the main view) or widen the outer cascades. Leaves out what is bound to the main camera: grass, volumetric clouds, particles, water and
    /// refraction copies, and reflection probes being captured. Exposure and tone mapping match the main view; bloom and FXAA are not applied.
    /// Submits at once; call before `frame`. Returns false without a scene or for a removed screen
    pub fn render_screen(&mut self, id: crate::screens::ScreenId, v: &View) -> bool {
        let msaa = self.kit.msaa;
        let fmt = self.scene_fmt;
        let post = self.tune.post;
        let direct = fmt == self.target.format() && !post.active();
        let Some(sc) = self.scene.as_mut() else { return false };
        if self.screens.comp_u.is_none() { self.screens.comp_u = Some(crate::passes::post::PostPass::comp_buffer(&self.device)); }
        let comp_u = self.screens.comp_u.clone().expect("composite buffer");
        let Some(s) = self.screens.get_mut(id) else { return false };
        let (device, pp, smp) = (&self.device, &self.post, &self.s_lin);
        crate::screens::ensure_cam(device, s, msaa, fmt, direct, DEPTH, &|src| pp.comp_bind(device, src, smp, &comp_u));
        let (w, h) = (s.size[0], s.size[1]);
        // Frame values of this camera; sun, shadows and lights stay as the main view left them
        let mut f = sc.frame_u;
        f.view_proj = v.view_proj.to_cols_array_2d();
        f.inv_vp = (v.view_proj.as_dmat4() * glam::DMat4::from_translation(v.eye.as_dvec3())).inverse().as_mat4().to_cols_array_2d();
        f.cam = [v.eye.x, v.eye.y, v.eye.z, 1.0];
        f.cam_fwd = [v.fwd.x, v.fwd.y, v.fwd.z, 0.0];
        let kpx = h as f32 / (2.0 * (v.fov_y * 0.5).tan());
        f.shadow_px[3] = kpx;
        f.hist = [0.0; 4]; // the scene copy belongs to the main camera
        let under = water_over(&self.under, &self.sea, v.eye);
        let wet = self.wet.update(&self.device, &self.kit, &self.dry, &self.spec_of, &self.pipe_ids, over_water(&under, &self.under, &self.sea, v.eye), false);
        crate::underwater::Underwater::fill(under.as_ref().filter(|_| wet), &mut f, v.eye.z);
        f.water2[2] = 1.0 / w as f32; f.water2[3] = 1.0 / h as f32;
        self.queue.write_buffer(&sc.frame_buf, 0, bytemuck::bytes_of(&f));
        let mut planes = [[glam::Vec4::ZERO; 6]; VIEWS];
        planes[0] = crate::cull::visibility::frustum(&v.view_proj, false);
        let cpx = if self.px_cull { self.quality.px_cull } else { 0.0 };
        crate::cull::visibility::select(&mut sc.parts, &mut sc.scratch, &crate::cull::visibility::Params { eye: v.eye, planes, shadow: [false; 3], shadow_texel: [0.0; 3], shadow_lod: self.quality.shadow_lod, shape_lod: self.quality.shape_lod, spots: 0, spot_mask: 0, detail_texel: 0.0, cull: self.cull, kpx, lod_px: self.lod_px, px_cull: cpx });
        if !sc.scratch.is_empty() { self.queue.write_buffer(&sc.vis_buf, 0, bytemuck::cast_slice(&sc.scratch)); }
        if let Some(mut b) = sc.bundles.take() { b.fill(&self.queue, sc); sc.bundles = Some(b); }
        let mut enc = self.device.create_command_encoder(&Default::default());
        if f.nlight[3] > 0.5 { self.light_culler.cull(&mut enc, &sc.cull_bg, None); }
        let cam = s.cam.as_ref().expect("screen targets");
        // Colour: (multisample →) the screen itself, or the scene image that the composite pass converts
        let (single, single_u) = (&cam.off.1, &cam.off.2);
        let (cv, rv, st) = match &cam.ms { Some((m, _)) => (m, Some(single), wgpu::StoreOp::Discard), None => (single, None, wgpu::StoreOp::Store) };
        let disp_u = match &cam.ms { Some((_, mu)) => (mu, Some(single_u)), None => (single_u, None) };
        let ps = self.wet.set().filter(|_| wet).unwrap_or(&self.dry);
        let res = crate::passes::scene::Res { pipes: &ps.pipes, spec: &ps.spec, dpipes: &ps.dpipes, dspec: &ps.dspec, disp_pipes: &ps.disp_pipes, disp_target: (!sc.disp_order.is_empty()).then_some(disp_u), sky: &ps.sky, grass: None, clouds: None, cut_pre: self.cut_pre, front_to_back: self.tune.front_to_back, scene_bg: &self.dummy_scene_bg, particles: None, points: (!self.points.is_empty()).then_some(&self.points), pools: (!self.pools.is_dark(&self.glow)).then_some((&self.pools, &self.glow)), half_res_mist: false };
        crate::passes::scene::record(&mut enc, sc, &res, (cv, rv, st), &cam.depth, self.clear, None, None);
        match &cam.off.3 {
            Some(bg) => self.post.composite_into(&self.queue, &mut enc, bg, &comp_u, &s.view, post),
            None => enc.copy_texture_to_texture(cam.off.0.as_image_copy(), s.tex.as_image_copy(), s.tex.size()),
        }
        self.queue.submit(Some(enc.finish()));
        true
    }
    /// Change sun, sky and fog values (time of day, weather). Does not re-upload the scene; shadow on/off, size and cascades keep their set_scene values
    /// Set the dynamic point and spot lights (replaces the previous set; an empty slice turns them off).
    /// Any number may be set; each frame the MAX_LIGHTS with the most light at the camera are drawn
    /// Adds a GPU particle system of `capacity` slots (spawns beyond it overwrite the oldest). Systems outlive scenes
    pub fn add_particles(&mut self, capacity: u32, look: crate::particles::Look, forces: crate::particles::Forces) -> crate::particles::ParticlesId {
        self.particles.add(&self.device, &self.queue, &self.frame_bgl, &self.grab_bgl, &self.shader_src, self.kit.format, self.kit.msaa, DEPTH, capacity, look, forces)
    }
    /// Adds a batch of light points (see `lightpoints`) on glow channel `ch` (0 = none; `set_glow_gain` dims the whole batch).
    /// Batches outlive scenes. Every point starts at intensity 1
    pub fn add_light_points(&mut self, points: &[crate::lightpoints::LightPoint], ch: u8) -> crate::lightpoints::LightPointsId {
        self.points.add(&self.device, &self.frame_bgl, &self.shader_src, self.kit.format, self.kit.msaa, DEPTH, points, ch)
    }
    /// Intensity of points `offset..offset + v.len()` of a batch from the next frame (flashers, sequences, switching single lamps).
    /// Returns false for an unknown batch or a range past its end
    pub fn update_light_point_intensity(&mut self, id: crate::lightpoints::LightPointsId, offset: u32, v: &[f32]) -> bool { self.points.set_intensity(&self.queue, id, offset, v) }
    pub fn remove_light_points(&mut self, id: crate::lightpoints::LightPointsId) { self.points.remove(id); }
    /// Adds a batch of light pools (see `lightpools`) on glow channel `ch` (0 = none). While `set_glow_gain(ch, 0.0)` the batch is not drawn.
    /// Batches stay across `set_scene`; remove them with `remove_light_pools`
    pub fn add_light_pools(&mut self, pools: &[crate::lightpools::LightPool], ch: u8) -> crate::lightpools::LightPoolsId {
        self.pools.add(&self.device, &self.frame_bgl, &self.shader_src, self.kit.format, self.kit.msaa, DEPTH, pools, ch)
    }
    /// Intensity of pools `offset..offset + v.len()` of a batch from the next frame (1 = as added).
    /// False for an unknown batch or a range past its end (nothing changes)
    pub fn update_light_pool_intensity(&mut self, id: crate::lightpools::LightPoolsId, offset: u32, v: &[f32]) -> bool { self.pools.set_intensity(&self.queue, id, offset, v) }
    pub fn remove_light_pools(&mut self, id: crate::lightpools::LightPoolsId) { self.pools.remove(id); }
    /// Spawns particles (taken in at the next frame)
    pub fn emit_particles(&mut self, id: crate::particles::ParticlesId, spawns: &[crate::particles::Spawn]) { self.particles.emit(id, spawns); }
    /// Collision planes of a system (walls, facades; up to particles::MAX_PLANES with the floor)
    pub fn set_particle_planes(&mut self, id: crate::particles::ParticlesId, planes: &[crate::particles::Plane]) { self.particles.set_planes(id, planes); }
    /// Splashes thrown into other systems where this system's particles hit planes marked `splash` (up to particles::MAX_SPLASH, empty = none)
    pub fn set_particle_splash(&mut self, id: crate::particles::ParticlesId, splash: &[crate::particles::Splash]) { self.particles.set_splash(id, splash); }
    pub fn set_particle_look(&mut self, id: crate::particles::ParticlesId, look: crate::particles::Look) { self.particles.set_look(id, look); }
    pub fn set_particle_forces(&mut self, id: crate::particles::ParticlesId, forces: crate::particles::Forces) { self.particles.set_forces(id, forces); }
    /// Enable GPU bitonic back-to-front depth sorting for a particle system (prevents popping on dense alpha-blended smoke/mist)
    pub fn set_particle_sort(&mut self, id: crate::particles::ParticlesId, sort: bool) { self.particles.set_sort(id, sort); }
    /// Render a large soft/mist particle system at half resolution with depth-based bilateral upsampling (reduces fill-rate by ~3-4x)
    pub fn set_particle_half_res(&mut self, id: crate::particles::ParticlesId, half_res: bool) { self.particles.set_half_res(id, half_res); }
    /// Enable scene depth-buffer collision for a particle system (requires `set_scene_copy(true)`): 0 = off, >0 = bounce restitution, <0 = kill on hit
    pub fn set_particle_depth_collision(&mut self, id: crate::particles::ParticlesId, restitution: f32) { self.particles.set_depth_collision(id, restitution); }
    pub fn remove_particles(&mut self, id: crate::particles::ParticlesId) { self.particles.remove(id); }
    /// Moves every particle system forward by dt \[s\] in the next frame (call once per frame; pauses longer than 0.25 s are skipped)
    pub fn advance_particles(&mut self, dt: f32) { self.particles.advance(dt); }
    /// Particle slots over all systems (GPU work per frame is proportional to this)
    pub fn particle_slots(&self) -> u32 { self.particles.slots() }

    pub fn set_lights(&mut self, lights: &[crate::scene::Light]) {
        self.lights.splice(..self.n_dyn, lights.iter().copied());
        self.n_dyn = lights.len();
        if self.light_pick.capacity() < self.lights.len() { self.light_pick.reserve(self.lights.len() - self.light_pick.len()); }
        // Shadowed spots need room for their culling views (reserved once, here, not inside a frame)
        if !self.spot_req && self.tune.shadows && lights.iter().any(|l| l.shadow && l.spot.is_some()) {
            self.spot_req = true;
            if let Some(sc) = self.scene.as_mut() { let total: usize = sc.parts.iter().map(|p| p.data.len()).sum(); grow_vis(&self.device, sc, total * VIEWS); }
        }
    }
    /// Lights whose diffuse light is already in the baked lighting (`Scene::bake`): they add only their specular
    /// highlights (materials with `roughness` > 0 or a metal-roughness map), so lamp reflections show on glossy floors and
    /// painted steel without counting the lamp twice. Shares the per-frame budget (`MAX_LIGHTS`) with `set_lights`; no shadows.
    /// Replaces the previous baked set
    pub fn set_baked_lights(&mut self, lights: &[crate::scene::Light]) {
        self.lights.truncate(self.n_dyn + self.n_fix);
        self.lights.extend(lights.iter().map(|l| crate::scene::Light { shadow: false, ..*l }));
        if self.light_pick.capacity() < self.lights.len() { self.light_pick.reserve(self.lights.len() - self.light_pick.len()); }
    }
    /// Lights that never move, with shadows cached per light: each spot light with `shadow` set gets a `tile`² shadow map drawn from the
    /// parts that do not move, a few lights per frame after this call (`fixed_shadow::PER_FRAME`) and again whenever parts are added,
    /// removed or start to move. After that the cost per frame is only the lookup while shading (no shadow pass), so every
    /// lamp of a hall can cast shadows. Parts that move (`update_instances`) and skinned parts are left out of the cached maps.
    /// Memory is 4 bytes × tile² per shadowed light (96 lights at 384 px ≈ 57 MB). Lights compete with `set_lights` and
    /// `set_baked_lights` for the per-frame budget (`MAX_LIGHTS`, nearest and brightest first). Replaces the previous fixed set
    pub fn set_fixed_lights(&mut self, lights: &[crate::scene::Light], tile: u32) {
        let n_old = self.n_fix;
        self.lights.splice(self.n_dyn..self.n_dyn + n_old, lights.iter().copied());
        self.n_fix = lights.len();
        if self.light_pick.capacity() < self.lights.len() { self.light_pick.reserve(self.lights.len() - self.light_pick.len()); }
        let n = lights.len() as u32;
        let tile = if n == 0 { 1 } else { tile.clamp(64, 2048) };
        if self.fix.cap() < n || self.fix.size != tile || (n == 0 && self.fix.cap() > 0) {
            let bgl = self.spot_pipe.get_bind_group_layout(0);
            self.fix = crate::passes::fixed_shadow::FixedShadows::new(&self.device, &bgl, &self.joint_buf, n, tile);
            self.rebuild_frame_bgs();
        }
        let mut vp = vec![[[0.0f32; 4]; 4]; n.max(1) as usize];
        let mut cam = vec![0u8; 256 * n.max(1) as usize];
        for (k, l) in lights.iter().enumerate() {
            let Some(s) = l.spot else { continue };
            let m = spot_cam(l, &s).0.to_cols_array_2d();
            vp[k] = m;
            cam[256 * k..256 * k + 64].copy_from_slice(bytemuck::cast_slice(&m));
        }
        self.queue.write_buffer(&self.fix.vp_buf, 0, bytemuck::cast_slice(&vp));
        self.queue.write_buffer(&self.fix.cam_buf, 0, &cam);
        self.fix.n = n;
        self.fix.rev = u64::MAX;
        self.fix_lights_shadowed = lights.iter().enumerate().filter(|(_, l)| l.shadow && l.spot.is_some()).map(|(k, _)| k as u32).collect();
    }
    /// What glossy surfaces reflect besides the sky (kept across scenes). The shader function `refl_ground` gives the same reflection to
    /// shader extensions (for example a facade material)
    pub fn set_reflections(&mut self, r: crate::scene::Reflections) { self.refl = r; }
    /// Surface map of the moon drawn by `NightSky` (None = the plain moon with noise maria). Builds mipmaps and slopes on the CPU,
    /// so call it once, not per frame
    pub fn set_moon_map(&mut self, m: Option<&crate::moonmap::MoonMap>) {
        let (t, v, s) = crate::moonmap::upload(&self.device, &self.queue, m);
        (self.moon_tex, self.moon_view, self.moon_scale) = (t, v, s);
        self.rebuild_frame_bgs();
        if let Some(sc) = &mut self.scene { sc.bundles = None; }
    }
    /// Box-projected reflection probes (see `scene::Probe`), replacing the previous set; kept across scenes and captured
    /// again for each scene. `size` = face size in pixels (64..=512; 256 is a good default). Each probe takes 6 faces to
    /// capture (one face per frame by default, see `set_probe_budget`; every part that does not move drawn once per face) and is used once its capture is done.
    /// Memory: 8 bytes × 6 × size² × 4/3 per probe (256 px ≈ 4.2 MB). At most `MAX_PROBES`
    pub fn set_probes(&mut self, probes: &[crate::scene::Probe], size: u32) {
        let probes = &probes[..probes.len().min(crate::passes::probes::MAX_PROBES)];
        let n = probes.len() as u32;
        let size = if n == 0 { 1 } else { size.clamp(64, 512) };
        if self.probes.cap() < n || self.probes.size != size || (n == 0 && self.probes.cap() > 0) {
            self.probes = crate::passes::probes::Probes::new(&self.device, &self.probe_kit, self.kit.format, self.kit.msaa, n, size, &self.spot_pipe.get_bind_group_layout(0), &self.joint_buf);
            self.rebuild_frame_bgs();
        }
        self.probes.set(&self.queue, probes);
        self.probes.rev = self.scene.as_ref().map_or(u64::MAX, |sc| sc.rev);
    }
    /// Probe faces captured per frame (default 1, at most `MAX_FACES_PER_FRAME`). Each face draws every part that does not
    /// move once, so raise it only while frame time does not matter (a loading screen: 36 fills 6 probes per frame) and set
    /// it back to 1 for play, where one face per frame keeps capture cost out of frame-time spikes
    pub fn set_probe_budget(&mut self, faces: usize) { self.probe_budget = faces.clamp(1, crate::passes::probes::MAX_FACES_PER_FRAME); }
    /// Captures probes again by themselves when the light has visibly changed since their last capture: the sun by 1.5°, or a light,
    /// sky or fog colour or a glow channel gain (`set_glow_gain`: street lamps, lit windows) by 8 %. One round at a time within
    /// `set_probe_budget`, nothing while the light stays. Moved or switched lamps of `set_lights` and `update_ext` values are not
    /// watched: call `recapture_probes` for those. Off by default
    pub fn set_probe_auto(&mut self, on: bool) { self.probe_auto = on; }
    /// Captures every probe again (lighting or time of day changed); the old captures stay in use until the new ones are done.
    /// May be called every frame while time runs: a probe under way is finished first and the rest take turns
    pub fn recapture_probes(&mut self) { self.probes.queue_all(); }
    /// Probe faces still to capture (0 once every probe is up to date)
    pub fn probes_pending(&self) -> usize { if self.scene.as_ref().is_some_and(|sc| sc.rev != self.probes.rev) { self.probes.list.len() * 6 } else { self.probes.pending.len() } }
    /// Cached fixed-light shadow layers still to draw (0 once the cache is complete)
    pub fn fixed_shadows_pending(&self) -> usize { if self.scene.as_ref().is_some_and(|sc| sc.rev != self.fix.rev) { self.fix_lights_shadowed.len() } else { self.fix.pending.len() } }
    pub fn set_lighting(&mut self, e: &Env) {
        if let Some(sc) = &mut self.scene { let on = sc.frame_u.sun_col[3] > 0.5; light_u(&mut sc.frame_u, e, on); sc.shadow_init = false; }
        if self.tune.ibl { self.ibl.bake_env(&self.device, &self.queue, e); }
    }
    /// Toggle scene copy after opaque: when on, blended materials can read group(2) color and depth copies (water refraction and thickness, heat haze).
    /// Works both with and without MSAA (resolving MSAA depth when MSAA is active). When off, the pass is not split, so it costs nothing
    pub fn set_scene_copy(&mut self, on: bool) { if self.grab != on { self.grab = on; self.retarget(); } }
    /// Enable shoreline/piling/rock wetness darkening & glossy sheen in the 0–0.25 m band above water level `z` (None = off).
    pub fn set_wetness_level(&mut self, z: Option<f32>) {
        self.wetness = z;
        if let Some(sc) = &mut self.scene {
            sc.frame_u.shadow_px3[2] = if z.is_some() { 1.0 } else { 0.0 };
            sc.frame_u.shadow_px3[3] = z.unwrap_or(0.0);
        }
    }
    /// Replaces the start of a shader extension uniform (`binding` = index in `ShaderExt::bindings`) for the current scene, for
    /// values that change while running (time of day, a lighting level). Bytes past `data` keep their value. Returns false (and
    /// changes nothing) without a scene, for a texture binding, when `data` is longer than the declared size or its length is not a
    /// multiple of 4 bytes
    pub fn update_ext(&mut self, binding: usize, data: &[u8]) -> bool {
        let (Some(sc), Some(crate::ext::ExtBinding::Uniform { size })) = (self.scene.as_ref(), self.ext_bind.get(binding)) else { return false };
        let Some(ExtRes::Buf(b)) = sc.frame_res.ext.get(binding) else { return false };
        if data.len() as u64 > *size || data.len() % 4 != 0 { return false; }
        self.queue.write_buffer(b, 0, data);
        true
    }
    /// Brightness of glow channel `ch` (1..15; see `Material::glow_ch`), taking effect on the next frame without uploading
    /// anything again: lamp heads, lit windows or LEDs dimmed or switched by the time of day. 1 = as authored, 0 = off.
    /// Kept across scenes. Channel 0 and channels past the last are ignored
    pub fn set_glow_gain(&mut self, ch: u8, gain: f32) {
        let c = ch as usize;
        if c == 0 || c >= GLOW_CHANNELS { return; }
        self.glow[c / 4][c % 4] = gain.max(0.0);
        if let Some(sc) = &mut self.scene { sc.frame_u.glow = self.glow; }
    }
    pub fn glow_gain(&self, ch: u8) -> f32 { let c = ch as usize; if c == 0 || c >= GLOW_CHANNELS { 1.0 } else { self.glow[c / 4][c % 4] } }
    /// Mud in the water of rivers (`Material::mode` 5 with `swap[0]` = 2): its linear colour and how much, with the colours of
    /// [`crate::sea::SeaPlume`] for the same amount, so a river runs into its plume without a seam. 0 = the material's own colour
    /// (default). Costs nothing to change, so it can follow the weather. Kept across scenes
    pub fn set_river_mud(&mut self, mud: [f32; 3], amount: f32) {
        self.river_mud = [mud[0], mud[1], mud[2], amount.max(0.0)];
        if let Some(sc) = &mut self.scene { sc.frame_u.river_mud = self.river_mud; }
    }
    /// Open sea with large waves around the camera ([`crate::sea::Sea`]), None = none. Call it every frame with the waves of that moment
    /// (no allocation once the lists have their size). Shallow water, breaking waves and shore foam come from the depth of the scene behind the surface
    /// and need `set_scene_copy(true)`; short wind ripples come from `water` (time and wind). Kept across scenes. The surface is centred on
    /// the main camera, also in `render_screen`
    pub fn set_sea(&mut self, sea: Option<&crate::sea::Sea>) {
        match (sea, &mut self.sea) {
            (Some(s), Some(st)) => st.set(s),
            (Some(s), None) => self.sea = Some(crate::sea::SeaState::new(s)),
            (None, st) => {
                if let Some(id) = st.take().and_then(|st| st.part) { self.remove_part(id); }
                // Rivers look at the mask too
                if let Some(sc) = &mut self.scene { sc.frame_u.sea.clear_mask(); }
            }
        }
    }
    /// Water to look through whenever a camera is below its level (a lake, a pool), None = none. Set the level over the camera, or none
    /// where there is no water. The open sea ([`Self::set_sea`]) needs no call: below its waves the view turns by itself, unless water set
    /// here covers the camera. The surface from below shows the sky bent into Snell's window; with `set_scene_copy(true)` and `set_water_ssr` also what stands
    /// above the water and what it mirrors from below. The change happens for the whole picture as the camera passes the surface.
    /// The pipelines for it are built on another thread once the camera is within 30 m of the water; until then the view from below stays dry
    /// (a frame saved as a picture waits for them)
    pub fn set_underwater(&mut self, w: Option<crate::underwater::Underwater>) { self.under = w; }
    /// Upload the surface of the sea when it is new, its look changed or the scene was replaced
    fn ensure_sea(&mut self) {
        if self.scene.is_none() { return; }
        let Some(mut st) = self.sea.take() else { return };
        if st.stale() || st.part.is_none_or(|id| self.part_gpu(id).is_none()) {
            if let Some(id) = st.part.take() { self.remove_part(id); }
            st.part = self.add_part(st.build());
        }
        let mut renewed = self.sea_grids.update(&self.device, &self.queue, &mut st);
        if st.sea.trails && self.sea_grids.net.is_none() {
            let net = crate::sea::net();
            self.sea_grids.net = Some(self.mipped_views(net.w, net.h, &net.rgba).lin); renewed = true;
        }
        if renewed { self.rebuild_frame_bgs(); }
        self.sea = Some(st);
    }
    /// Planar water reflection: water (`mode: 5`) at height `z` \[m\] mirrors the scene, drawn once more at half resolution from the
    /// camera mirrored in that level (None = off). Water at other heights has `set_water_ssr` or the sky colour. The picture holds
    /// opaque and alpha-cut parts and the sky, not grass, particles or clouds. Drawn every 2nd frame (every 8th high over the water), or at once when the camera moves
    pub fn set_water_reflection(&mut self, z: Option<f32>) { self.set_mirror(z.map(crate::passes::water_refl::Mirror::Level)); }
    /// Like `set_water_reflection`, for scenes with water at several heights: mirrors the water that reflects most in the current view and
    /// changes over as the camera travels (tilted water too, such as map cells on a curved earth). Costs next to nothing while no water is in view
    pub fn set_water_reflection_auto(&mut self, on: bool) { self.set_mirror(on.then_some(crate::passes::water_refl::Mirror::Auto)); }
    fn set_mirror(&mut self, z: Option<crate::passes::water_refl::Mirror>) {
        if self.water_refl == z { return; }
        let changed = self.water_refl.is_some() != z.is_some();
        self.water_refl = z;
        if z.is_some() {
            if self.water_refl_tex.is_none() {
                let msaa = if self.quality.msaa { MSAA } else { 1 };
                self.water_refl_tex = Some(crate::passes::water_refl::WaterRefl::new(&self.device, self.scene_fmt, msaa, self.rsize));
                self.rebuild_frame_bgs();
            } else if let Some(w) = &mut self.water_refl_tex {
                w.invalidate();
            }
        } else {
            self.water_refl_tex = None;
        }
        if changed {
            self.retarget();
        }
    }
    /// Screen-space reflections on water (`mode: 5`): each water pixel follows its reflected ray through the scene copy for up to
    /// `steps` steps (0 = off, 16 = low, 32 = good, 64 = thin objects too; at most 64). Works at any water height, where
    /// `set_water_reflection` mirrors one level at a time; water at that level keeps the planar reflection. Reflects opaque
    /// objects that are on screen; elsewhere the sky colour. Needs `set_scene_copy(true)`. Takes effect on the next frame
    pub fn set_water_ssr(&mut self, steps: u32) { self.tune.water_ssr = steps; }
    /// Screen-space reflections on glossy opaque surfaces (`roughness` below 0.5: wet or polished floors, glass, painted metal): each such
    /// pixel follows its reflected ray through the previous frame's scene copy for up to `steps` steps (0 = off, 16 = low, 32 = good; at most
    /// 64). Shows what is on screen, moving things included (one frame late); rays that leave the screen or meet nothing fall back to probes,
    /// ground and sky. Needs `set_scene_copy(true)`, costs no memory beyond it. Not used in live screens, probe captures and planar water reflections
    pub fn set_glossy_ssr(&mut self, steps: u32) { self.tune.glossy_ssr = steps; }
    /// Update post-processing settings (tone mapping, exposure, bloom, FXAA) at runtime.
    /// The HDR scene target is chosen in `Renderer::new`: if `Options::tune.post` was inactive then, the scene stays in the
    /// display format and later post settings work on clipped 8-bit values. To change exposure at runtime with full HDR range,
    /// create the renderer with post active (for example exposure 1.0002, which matches exposure 1 within one step).
    pub fn set_post(&mut self, post: Post) {
        let was = self.tune.post.active();
        self.tune.post = post;
        if was != post.active() { self.retarget(); }
    }
    /// Scene copy is actually enabled
    pub fn scene_copy(&self) -> bool { self.tg.grab.is_some() }
    /// Scene draw size (resolution scale and quality tier cap applied)
    pub fn render_size(&self) -> (u32, u32) { self.rsize }
    pub fn size(&self) -> (u32, u32) { self.target.size() }
    /// Current frame latency and number of automatic changes (None if not automatic)
    pub fn latency_auto(&self) -> Option<(u32, u32)> { self.auto_lat.as_ref().map(|a| (a.cur, a.switches)) }
    pub fn aspect(&self) -> f32 { let (w, h) = self.target.size(); w as f32 / h as f32 }

    /// Draw and present one frame. Without view, draws without a scene (start screen). With shot, saves that frame as PNG (only when surface copy is possible)
    pub fn frame(&mut self, view: Option<&View>, ui: Option<Ui>, shot: Option<&std::path::Path>) -> Result<(), crate::Error> {
        self.pump_uploads();
        self.ensure_sea();
        let t0 = web_time::Instant::now();
        let uncap = self.target.uncap();
        if uncap {
            use std::sync::atomic::Ordering;
            while self.inflight.load(Ordering::Acquire) >= 2 { let _ = self.device.poll(wgpu::PollType::Poll); std::thread::yield_now(); }
            if self.frame_n % 120 == 0 { self.target.refresh_period(); }
        }
        self.frame_n = self.frame_n.wrapping_add(1);
        let now = web_time::Instant::now();
        if let Some(t) = self.sh_clock {
            let dt = (now - t).as_secs_f32().min(0.25);
            self.sh_dt = if self.sh_dt > 0.0 { self.sh_dt + (dt - self.sh_dt) * 0.1 } else { dt };
        }
        self.sh_clock = Some(now);
        // Late acquire: the scene is drawn to a separate image (off) and submitted first; the screen surface is acquired just before the copy.
        // Mac waits 2~5 ms for the surface to be handed over, and the GPU draws the scene during that time
        let late = self.target.late() && view.is_some() && self.scene.is_some() && self.tg.off.is_some();
        let mut tex: Option<Out> = if late { self.target.take_pending() } else { match self.target.get(&self.device)? { Some(o) => Some(o), None => return Ok(()) } };
        // Whether to present this frame (decoupled window: only after 0.9 of a display period has passed; capture frames always)
        let present = self.target.want_present(late, shot.is_some());
        let t1 = web_time::Instant::now();
        let mut t2 = t1;
        let t_sync = self.diag.gpu_sync.then(web_time::Instant::now); // Diagnostics: draw recording start → GPU end (independent of present wait)
        let mut enc = self.device.create_command_encoder(&Default::default());
        if let (Some(r), Some(sc), true) = (&mut self.rays, &mut self.scene, view.is_some()) {
            let did = r.update(&self.device, &self.queue, &mut enc, sc);
            if did != crate::rays::Did::Nothing { sc.bundles = None; }
            if did == crate::rays::Did::Replaced { self.rebuild_frame_bgs(); }
        }
        // Read back GPU times of past frames and pick this frame's slot
        let mut ts_slot = None;
        if let (Some(t), true) = (&self.timer, view.is_some()) { ts_slot = t.begin(&self.device, &mut self.gpu_pass, &mut self.gpu_ms); }
        // Begin/end timestamps of passes (pass count x 2 slots per slot)
        let tw = |p: Pass| match (&self.timer, ts_slot) {
            (Some(t), Some(k)) => Some(t.writes(k, p)),
            _ => None,
        };
        let twc = |p: Pass| match (&self.timer, ts_slot) {
            (Some(t), Some(k)) => Some(t.cwrites(k, p)),
            _ => None,
        };
        let clear = self.clear;
        match (view, self.scene.as_mut()) {
            (Some(v), Some(sc)) => {
                sc.frame_u.view_proj = v.view_proj.to_cols_array_2d();
                // The inverse matrix for sky directions excludes the camera position (f64): an inverse containing the absolute position loses precision in f32, making sky and clouds jitter with the camera
                sc.frame_u.inv_vp = (v.view_proj.as_dmat4() * glam::DMat4::from_translation(v.eye.as_dvec3())).inverse().as_mat4().to_cols_array_2d();
                sc.frame_u.cam = [v.eye.x, v.eye.y, v.eye.z, 1.0];
                sc.frame_u.night[11][3] = self.moon_scale;
                sc.frame_u.cam_fwd = [v.fwd.x, v.fwd.y, v.fwd.z, 0.0];
                let (rg, ro) = (self.refl.ground, self.refl.single_origin);
                sc.frame_u.refl = rg.map(|g| [g.albedo[0], g.albedo[1], g.albedo[2], g.z]).unwrap_or([0.0; 4]);
                sc.frame_u.probe = [self.probes.ready as f32, (self.probes.mips() - 1) as f32, 0.0, 0.0];
                sc.frame_u.shadow_px2[3] = if self.tg.grab.is_some() { self.tune.water_ssr.min(WATER_SSR_MAX) as f32 } else { 0.0 };
                let hist = self.hist_vp.filter(|_| self.tg.grab.is_some());
                sc.frame_u.hist = [hist.map_or(0.0, |_| self.tune.glossy_ssr.min(WATER_SSR_MAX) as f32), 0.0, 0.0, 0.0];
                sc.frame_u.hist_vp = hist.unwrap_or(v.view_proj).to_cols_array_2d();
                sc.frame_u.refl2 = match (rg, ro) { (None, _) => [0.0; 4], (Some(_), None) => [0.0, 0.0, 0.0, 1.0], (Some(_), Some(o)) => [o[0], o[1], o[2], 2.0] };
                sc.spots = pick_lights(&mut sc.frame_u, &self.lights, self.n_dyn, self.n_fix, self.fix.size, &mut self.light_pick, v.eye, sc.spot_t, self.tune.shadows && self.spot_req, self.tune.light_clusters);
                for k in 0..sc.spots as usize { self.uploads.write(&self.device, &self.spot_buf, 256 * k as u64, bytemuck::cast_slice(&sc.frame_u.spot_vp[k])); }
                let kpx = self.rsize.1 as f32 / (2.0 * (v.fov_y * 0.5).tan());
                sc.frame_u.rays = match &self.rays { Some(r) if r.placed > 0 && r.on => [1.0, crate::rays::LIFT_PX / kpx, crate::rays::REACH, 0.0], _ => [0.0; 4] };
                // Time-sliced far shadow cascades: cascade 0 every frame, cascades 1 and 2 every 2nd and 4th frame, or less often when frames come
                // faster than Tune::shadow_far_hz needs (all on the first frame and after a sun change). Never both far cascades in one frame
                // unless cascade 2 is already a frame late, so the extra work is spread out.
                let clear_all_shadows = !sc.shadow_init;
                let period = |base: u32, hz: f32| if hz > 0.0 && self.sh_dt > 0.0 { base.max((1.0 / (hz * self.sh_dt)) as u32) } else { base };
                let (p1, p2) = (period(2, self.tune.shadow_far_hz[0]), period(4, self.tune.shadow_far_hz[1]));
                self.sh_age = [self.sh_age[0].saturating_add(1), self.sh_age[1].saturating_add(1)];
                let upd_c1 = clear_all_shadows || self.sh_age[0] >= p1;
                let upd_c2 = clear_all_shadows || (self.sh_age[1] >= p2 && !upd_c1) || self.sh_age[1] > p2;
                if upd_c1 { self.sh_age[0] = 0; }
                if upd_c2 { self.sh_age[1] = 0; }
                if let Some((size, half, far, half2, half3)) = &sc.shadow {
                    // Shadow box follows the camera, snapped to shadow texels (prevents shimmering)
                    let l = Vec3::from_slice(&sc.frame_u.sun_dir[..3]).normalize();
                    let up = if l.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                    let lv0 = Mat4::look_to_rh(Vec3::ZERO, -l, up);
                    let lv0_inv = lv0.transpose(); // orthonormal rotation matrix
                    let texel = 2.0 * half / *size as f32;
                    let fc = lv0.transform_point3(v.focus);
                    let snap = Vec3::new((fc.x / texel).round() * texel, (fc.y / texel).round() * texel, fc.z);
                    let center = lv0_inv.transform_point3(snap);
                    let lv = Mat4::look_to_rh(center + l * (far * 0.5), -l, up);
                    let pr = Mat4::orthographic_rh(-half, *half, -half, *half, 0.0, *far);
                    sc.frame_u.shadow_vp = (pr * lv).to_cols_array_2d();
                    // Cascade 2 & optional cascade 3: placed 0.6x half-width ahead in the view direction
                    let make_far = |h: f32| {
                        let f = Vec3::new(v.fwd.x, v.fwd.y, 0.0).normalize_or_zero();
                        let texel = 2.0 * h / *size as f32;
                        let mut c0 = v.focus + f * (h * 0.6);
                        if let Some(g) = self.shadow_ground { c0.z = g; }
                        let fc = lv0.transform_point3(c0);
                        let snap = Vec3::new((fc.x / texel).round() * texel, (fc.y / texel).round() * texel, fc.z);
                        let center = lv0_inv.transform_point3(snap);
                        let far_d = 3.0 * h;
                        let lv = Mat4::look_to_rh(center + l * (far_d * 0.5), -l, up);
                        (Mat4::orthographic_rh(-h, h, -h, h, 0.0, far_d) * lv).to_cols_array_2d()
                    };
                    if *half2 > 0.0 && upd_c1 { sc.frame_u.shadow_vp2 = make_far(*half2); }
                    if *half3 > 0.0 && upd_c2 { sc.frame_u.shadow_vp3 = make_far(*half3); }
                }
                // Detail map: same depth range as the near cascade, a small square around the given spot
                sc.frame_u.detail = [0.0; 4];
                let mut detail_texel = 0.0;
                if let (Some((_, _, far, _, _)), Some((at, half))) = (&sc.shadow, self.shadow_detail) {
                    let l = Vec3::from_slice(&sc.frame_u.sun_dir[..3]).normalize();
                    let up = if l.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                    let texel = 2.0 * half / sc.spot_t as f32;
                    detail_texel = texel;
                    let lv0 = Mat4::look_to_rh(Vec3::ZERO, -l, up);
                    let c = lv0.transform_point3(at.into());
                    let center = lv0.transpose().transform_point3(Vec3::new((c.x / texel).round() * texel, (c.y / texel).round() * texel, c.z));
                    let vp = Mat4::orthographic_rh(-half, half, -half, half, 0.0, *far) * Mat4::look_to_rh(center + l * (far * 0.5), -l, up);
                    sc.frame_u.detail_vp = vp.to_cols_array_2d();
                    sc.frame_u.detail = [texel, -0.5 * texel / far, 1.0, 0.0];
                    self.uploads.write(&self.device, &self.spot_buf, 256 * DETAIL_TILE as u64, bytemuck::cast_slice(&sc.frame_u.detail_vp));
                }
                // Screen height in pixels / (2 tan(fov/2)): same value for tree leaf thinning (shader) and LOD selection
                sc.frame_u.shadow_px[3] = kpx;
                // Water: wave slope and ripple variance from wind (baked four-octave variance 0.1464)
                let ws = self.water[1].hypot(self.water[2]);
                let slope = (0.025 + 0.015 * ws).min(0.26);
                let (wx, wy) = if ws > 0.05 { (self.water[1] / ws, self.water[2] / ws) } else { (1.0, 0.0) };
                sc.frame_u.water = [self.water[0] % 3600.0, wx, wy, slope];
                sc.frame_u.water2 = [(0.003 + 0.00512 * ws - 0.1464 * slope * slope).max(0.0), self.water[0] % 1600.0, 1.0 / self.rsize.0.max(1) as f32, 1.0 / self.rsize.1.max(1) as f32];
                if let Some(st) = &self.sea { st.place(sc, v.eye); }
                let under = water_over(&self.under, &self.sea, v.eye);
                let wet = self.wet.update(&self.device, &self.kit, &self.dry, &self.spec_of, &self.pipe_ids, over_water(&under, &self.under, &self.sea, v.eye), shot.is_some());
                crate::underwater::Underwater::fill(under.as_ref().filter(|_| wet), &mut sc.frame_u, v.eye.z);
                sc.frame_u.water_plane = crate::passes::water_refl::OFF;
                // from below there is nothing for the planar picture to mirror
                if let (Some(m), Some(wr), true) = (self.water_refl, &mut self.water_refl_tex, sc.frame_u.under[0][3] == 0.0) {
                    let pick = crate::passes::water_refl::Pick { kpx, lod_px: self.lod_px, px_cull: if self.px_cull { self.quality.px_cull } else { 0.0 }, shape_lod: self.quality.shape_lod, cull: self.cull };
                    wr.prepare(&self.device, &mut self.uploads, sc, v, m, &pick, self.frame_n.into());
                }
                self.uploads.write(&self.device, &sc.frame_buf, 0, bytemuck::bytes_of(&sc.frame_u));
                // Frustum culling: main view uses the view frustum (four sides + near plane), shadow uses a sun-aligned box
                let shadow_vp = sc.shadow.as_ref().map(|_| Mat4::from_cols_array_2d(&sc.frame_u.shadow_vp));
                let shadow_vp2 = sc.shadow.as_ref().filter(|s| s.3 > 0.0 && upd_c1).map(|_| Mat4::from_cols_array_2d(&sc.frame_u.shadow_vp2));
                let shadow_vp3 = sc.shadow.as_ref().filter(|s| s.4 > 0.0 && upd_c2).map(|_| Mat4::from_cols_array_2d(&sc.frame_u.shadow_vp3));
                // vs_shadow reads only its camera, and the viewer and screen size for thinned leaf cards: no full copies (~10 KB each)
                for (m, b) in [(shadow_vp2.map(|_| sc.frame_u.shadow_vp2), &sc.frame_buf2), (shadow_vp3.map(|_| sc.frame_u.shadow_vp3), &sc.frame_buf3)] {
                    let Some(m) = m else { continue };
                    self.uploads.write(&self.device, b, SHADOW_VP_OFF, bytemuck::cast_slice(&m));
                    self.uploads.write(&self.device, b, std::mem::offset_of!(FrameU, cam) as u64, bytemuck::cast_slice(&sc.frame_u.cam));
                    self.uploads.write(&self.device, b, std::mem::offset_of!(FrameU, shadow_px) as u64, bytemuck::cast_slice(&sc.frame_u.shadow_px));
                }
                let mut planes = [[glam::Vec4::ZERO; 6]; VIEWS];
                planes[0] = crate::cull::visibility::frustum(&v.view_proj, false);
                if let Some(m) = shadow_vp { planes[1] = crate::cull::visibility::frustum(&m, true); }
                if let Some(m) = shadow_vp2 { planes[2] = crate::cull::visibility::frustum(&m, true); }
                if let Some(m) = shadow_vp3 { planes[3] = crate::cull::visibility::frustum(&m, true); }
                for k in 0..sc.spots as usize { planes[4 + k] = crate::cull::visibility::frustum(&Mat4::from_cols_array_2d(&sc.frame_u.spot_vp[k]), true); }
                if detail_texel > 0.0 { planes[4 + DETAIL_TILE] = crate::cull::visibility::frustum(&Mat4::from_cols_array_2d(&sc.frame_u.detail_vp), true); }
                // LOD selection, culling, front-to-back sort (cull/visibility.rs)
                let cpx = if self.px_cull { self.quality.px_cull } else { 0.0 };
                let shadow_texel = sc.shadow.as_ref().map_or([0.0; 3], |(sz, h1, _, h2, h3)| {
                    let inv = 2.0 / (*sz as f32).max(1.0);
                    [*h1 * inv, *h2 * inv, *h3 * inv]
                });
                // Time-sliced spot shadows: update all on first frame, then alternate even/odd spot tiles (2 spots per frame)
                let spot_mask: u32 = if clear_all_shadows || sc.spots <= 2 {
                    (1u32 << sc.spots.min(31)) - 1
                } else {
                    (0..sc.spots).fold(0u32, |m, k| if ((k as u64) & 1) == ((self.frame_n as u64) & 1) { m | (1u32 << k) } else { m })
                };
                let drawn = crate::cull::visibility::select(&mut sc.parts, &mut sc.scratch, &crate::cull::visibility::Params { eye: v.eye, planes, shadow: [shadow_vp.is_some(), shadow_vp2.is_some(), shadow_vp3.is_some()], shadow_texel, shadow_lod: self.quality.shadow_lod, shape_lod: self.quality.shape_lod, spots: sc.spots as usize, spot_mask, detail_texel, cull: self.cull, kpx, lod_px: self.lod_px, px_cull: cpx });
                self.drawn = drawn;
                if self.diag.part_stats && { static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0); N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 120 == 0 } { // Diagnostics: parts with many visible instances
                    let mut v: Vec<(u32, u64, &str)> = sc.parts.iter().filter(|p| p.show).map(|p| { let n: u32 = (0..p.lod_err.len()).map(|l| p.vis[l][0].1).sum(); let t: u64 = (0..p.lod_err.len()).map(|l| p.lod_tris[l] * p.vis[l][0].1 as u64).sum(); (n, t, p.name.as_str()) }).collect();
                    v.sort_unstable_by(|a, b| b.1.cmp(&a.1)); eprintln!("parts: {:?}", &v[..v.len().min(12)]);
                }
                t2 = web_time::Instant::now();
                if !sc.scratch.is_empty() { self.uploads.write(&self.device, &sc.vis_buf, 0, bytemuck::cast_slice(&sc.scratch)); }
                if wet { sc.bundles = None; } // recorded with the dry pipelines
                if !wet && self.tune.bundles && self.device.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
                    if sc.bundles.is_none() {
                        let s = crate::passes::bundle::Spec { pipes: &self.dry.pipes, spec: &self.dry.spec, dpipes: &self.dry.dpipes, dspec: &self.dry.dspec, sky: &self.dry.sky, cut_pre: self.cut_pre, scene_bg: &self.tg.scene_bg,
                            color: self.scene_fmt, depth: DEPTH, msaa: if self.quality.msaa { MSAA } else { 1 }, shadow_pipe: &self.shadow_pipe };
                        sc.bundles = Some(crate::passes::bundle::Bundles::build(&self.device, sc, &s));
                    }
                    if let Some(mut b) = sc.bundles.take() { b.fill(&self.queue, sc); sc.bundles = Some(b); }
                }
                // Pass order is PASSES (render graph): each pass has a name and GPU time slot. For a new pass, add a name to Pass and a branch here
                for pass in PASSES { match pass {
                    Pass::Shadow => {
                        if sc.rev != self.fix.rev { self.fix.rev = sc.rev; self.fix.pending.clear(); self.fix.pending.extend_from_slice(&self.fix_lights_shadowed); }
                        if !self.fix.pending.is_empty() && self.tune.shadows { crate::passes::fixed_shadow::record(&mut enc, sc, &mut self.fix, &self.spot_pipe); }
                        if sc.rev != self.probes.rev { self.probes.rev = sc.rev; self.probes.queue_all(); }
                        let sh_mask = 1u8 | if upd_c1 { 2u8 } else { 0u8 } | if upd_c2 { 4u8 } else { 0u8 };
                        let sun = sc.shadow.as_ref().map(|(_, _, _, h2, h3)| (if *h3 > 0.0 { 3 } else if *h2 > 0.0 { 2 } else { 1 }, sh_mask));
                        if sun.is_some() || sc.spots > 0 {
                            crate::passes::shadow::record(&mut enc, sc, sun, (&self.shadow_opaque_pipe, &self.shadow_pipe), (&self.spot_opaque_pipe, &self.spot_pipe, &self.spot_bg, spot_mask | if detail_texel > 0.0 { 1 << DETAIL_TILE } else { 0 }), clear_all_shadows, tw(Pass::Shadow));
                            sc.shadow_init = true;
                        } }
                    Pass::GrassBake => {
                        if let Some(g) = &mut self.grass { g.prepare(&self.queue, v.view_proj, v.eye, self.water[0], [self.water[1], self.water[2]]); let ts = if g.needs_bake() { tw(Pass::GrassBake) } else { None }; g.bake(&self.queue, &mut enc, &sc.frame_bg, ts); }
                    }
                    Pass::CloudMarch => {
                        // Volumetric cloud march (before scene passes): drift [m] (x −= east wind x 2 x time, z += north wind x 2 x time)
                        if let Some(cl) = &mut self.clouds {
                            let f = &sc.frame_u;
                            let fog_sigma = if f.fog[0] > 1.5 { f.fog[1] } else { 0.0 };
                            // Core wind is an instantaneous value with gusts, so smooth it (time constant 5 s) then accumulate over frame time (instant wind x total time makes clouds jump on every gust)
                            let (fl, wm, t0) = &mut self.cloud_flow;
                            let dt = (self.water[0] - *t0).clamp(0.0, 0.1); *t0 = self.water[0];
                            let k = 1.0 - (-dt / 5.0).exp();
                            wm[0] += (self.water[1] - wm[0]) * k; wm[1] += (self.water[2] - wm[1]) * k;
                            fl[0] -= wm[0] * 2.0 * dt; fl[1] += wm[1] * 2.0 * dt;
                            let wind = *fl;
                            // Cloud buffer size does not follow dynamic resolution: when the scene shrinks, cloud cells grow and jitter/reprojection look unstable
                            let (sw, sh) = self.target.size();
                            let crs = crate::quality::render_size(sw, sh, self.dpr, &self.quality, 1.0);
                            cl.march(&self.device, &self.queue, &mut enc, tw(Pass::CloudMarch), crs, f.view_proj, f.inv_vp, f.cam, f.sun_dir, f.sun_col, f.hemi_sky, fog_sigma, wind, self.quality.cloud_checker);
                        }
                    }
                    Pass::Particles => {
                        let dv = self.tg.grab.as_ref().map(|g| &g.depth_copy_v);
                        self.particles.simulate(&self.device, &self.queue, &mut enc, twc(Pass::Particles), v.eye, self.prev_vp, dv, self.tune.particle_sort, self.tune.particle_depth_collision);
                    }
                    Pass::LightCull => { if sc.frame_u.nlight[3] > 0.5 { self.light_culler.cull(&mut enc, &sc.cull_bg, twc(Pass::LightCull)); } }
                    Pass::Reflect => if let Some(wr) = self.water_refl_tex.as_ref().filter(|w| w.due()) {
                        let res = crate::passes::probes::Res { pipes: &self.dry.pipes, spec: &self.dry.spec, dpipes: &self.dry.dpipes, dspec: &self.dry.dspec, sky: &self.dry.sky, scene_bg: &self.dummy_scene_bg, clear };
                        crate::passes::water_refl::record(&mut enc, &self.queue, sc, wr, &res, &self.dummy_scene_bg, tw(Pass::Reflect));
                    },
                    Pass::Scene => {
                        if self.probe_auto { self.probes.queue_changed(&sc.frame_u); }
                        // Lamps with cached shadows still to draw would light a capture through walls: wait for them
                        if !self.probes.pending.is_empty() && (self.fix.pending.is_empty() || !self.tune.shadows) {
                            let mut lit = crate::passes::probes::Lit { lights: &self.lights, n_dyn: self.n_dyn, n_fix: self.n_fix, fix_t: self.fix.size, pick: &mut self.light_pick, points: &self.points, pools: &self.pools, shadow_pipe: &self.spot_pipe };
                            let res = crate::passes::probes::Res { pipes: &self.dry.pipes, spec: &self.dry.spec, dpipes: &self.dry.dpipes, dspec: &self.dry.dspec, sky: &self.dry.sky, scene_bg: &self.tg.scene_bg, clear };
                            crate::passes::probes::record(&mut enc, &self.queue, sc, &mut self.probes, &self.probe_kit, &res, &mut lit, self.probe_budget);
                        }
                        // Scene target: (with MSAA, multisample → resolve) scene image (off when drawn smaller, otherwise the surface)
                        // Diagnostics (NATIVE_BENCH=n): draw the scene pass n times to keep the GPU busy and time only the last (background windows lower clocks and make values unstable)
                        let reps = self.diag.bench_reps.max(1);
                        for rep in 0..reps {
                        let single = self.tg.off.as_ref().map(|o| &o.0).unwrap_or_else(|| &tex.as_ref().expect("surface").view);
                        let (cv, rv, st) = match &self.tg.ms { Some(m) => (m, Some(single), wgpu::StoreOp::Discard), None => (single, None, wgpu::StoreOp::Store) };
                        // Display pass targets: non-sRGB views of the same images (made only when the scene has display-space draws)
                        let disp_u = (!sc.disp_order.is_empty()).then(|| {
                            let single_u = self.tg.off_u.clone().unwrap_or_else(|| unorm_view(self.target.texture(tex.as_ref().expect("surface"))));
                            match &self.tg.ms_u { Some(m) => (m.clone(), Some(single_u)), None => (single_u, None) }
                        });
                        let use_half = self.tune.half_res_mist && self.particles.has_half_res();
                        let ps = self.wet.set().filter(|_| wet).unwrap_or(&self.dry);
                        let res = crate::passes::scene::Res { pipes: &ps.pipes, spec: &ps.spec, dpipes: &ps.dpipes, dspec: &ps.dspec, disp_pipes: &ps.disp_pipes, disp_target: disp_u.as_ref().map(|(c, r)| (c, r.as_ref())), sky: &ps.sky, grass: self.grass.as_ref(), clouds: self.clouds.as_ref(), cut_pre: self.cut_pre, front_to_back: self.tune.front_to_back, scene_bg: &self.tg.scene_bg, particles: (!self.particles.is_empty()).then_some(&self.particles), points: (!self.points.is_empty()).then_some(&self.points), pools: (!self.pools.is_dark(&self.glow)).then_some((&self.pools, &self.glow)), half_res_mist: use_half };
                        let grab = self.tg.grab.as_ref().map(|g| crate::passes::scene::Grab { color: &g.color, depth: &g.depth, color_copy: &g.color_copy, depth_copy: &g.depth_copy, msaa_resolve: g.msaa_depth_bg.as_ref().map(|bg| (&self.post, bg, &g.depth_copy_v)), half_copy: g.half_copy_bg.as_ref().map(|bg| (&self.post, bg, &g.color_copy_v, &g.depth_copy_v)) });
                        crate::passes::scene::record(&mut enc, sc, &res, (cv, rv, st), &self.tg.depth, clear, if rep + 1 == reps { tw(Pass::Scene) } else { None }, grab);
                        if use_half {
                            let full_dep = self.tg.grab.as_ref().filter(|g| g.half_copy_bg.is_none()).map(|g| &g.depth_copy_v).unwrap_or(&self.tg.depth);
                            let hr = self.half_res.get_or_insert_with(|| crate::passes::half_res::HalfResPass::new(&self.device, &self.queue, self.scene_fmt));
                            let (hcv, hdv) = hr.ensure(&self.device, &self.queue, self.rsize.0, self.rsize.1);
                            {
                                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    multiview_mask: None,
                                    label: Some("particles-half-res"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        depth_slice: None,
                                        view: hcv,
                                        resolve_target: None,
                                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                                    })],
                                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                        view: hdv,
                                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                                        stencil_ops: None,
                                    }),
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                rp.set_bind_group(0, &sc.frame_bg, &[]);
                                // from above the clouds, what is below them was drawn before the clouds (passes/scene.rs)
                                let over = self.clouds.is_some() && sc.frame_u.cam[2] > crate::clouds::Clouds::BASE;
                                self.particles.draw_filtered(&mut rp, &self.tg.scene_bg, Some(true), if over { Side::High } else { Side::All });
                            }
                            if self.tg.ms.is_none() || self.tg.grab.is_some() {
                                let dst = self.tg.off.as_ref().map(|o| &o.0).unwrap_or_else(|| &tex.as_ref().expect("surface").view);
                                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    multiview_mask: None,
                                    label: Some("particles-bilateral-upsample"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        depth_slice: None,
                                        view: dst,
                                        resolve_target: None,
                                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                                    })],
                                    depth_stencil_attachment: None,
                                    timestamp_writes: None,
                                    occlusion_query_set: None,
                                });
                                hr.upsample(&self.device, &mut rp, full_dep);
                            }
                        }
                        }
                    }
                    Pass::Blit => {
                        if let (Some((off_v, bg)), true) = (&self.tg.off, present) {
                            if tex.is_none() {
                                let done = std::mem::replace(&mut enc, self.device.create_command_encoder(&Default::default()));
                                self.uploads.submit(&self.queue, done.finish());
                                let ta = web_time::Instant::now();
                                let Some(t) = self.target.get(&self.device)? else { return Ok(()) };
                                self.prof[0] += ta.elapsed().as_secs_f64() * 1e3;
                                tex = Some(t);
                            }
                            let out = &tex.as_ref().expect("surface").view;
                            if self.tune.post.active() {
                                self.post.record(&self.device, &self.queue, &mut enc, off_v, out, &self.s_lin, self.rsize, self.tune.post, tw(Pass::Blit));
                            } else {
                                let mut bp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("blit"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: out, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                                    depth_stencil_attachment: None, timestamp_writes: tw(Pass::Blit), occlusion_query_set: None });
                                bp.set_pipeline(&self.blit_pipe); bp.set_bind_group(0, bg, &[]); bp.draw(0..3, 0..1);
                            }
                        }
                    }
                } }
                self.prev_vp = Some(v.view_proj);
                self.hist_vp = self.tg.grab.is_some().then_some(v.view_proj);
            }
            _ => {
                let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &tex.as_ref().expect("surface").view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None });
            }
        }
        match (&ui, &tex) {
            (Some(ui), None) => { self.ov.write_textures(&self.device, &self.queue, ui); self.ov.free(ui); } // frame not presented: only sync textures
            (Some(ui), Some(o)) => { let size = self.target.size(); self.ov.pass(&self.device, &self.queue, &mut enc, &o.view, size, ui, None); }
            _ => {}
        }
        let readback = match (shot, &tex) { (Some(_), Some(o)) if self.target.can_copy() => {
            let (w, h) = self.target.size();
            let bpr = (w * 4).div_ceil(256) * 256;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            enc.copy_texture_to_buffer(self.target.texture(o).as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
            Some((buf, bpr, w, h))
        } _ => None };
        if let Some(t) = &self.timer { t.resolve(&mut enc); }
        let t3 = web_time::Instant::now();
        self.uploads.submit(&self.queue, enc.finish());
        if uncap {
            let n = self.inflight.clone(); n.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.queue.on_submitted_work_done(move || { n.fetch_sub(1, std::sync::atomic::Ordering::AcqRel); });
        }
        if let Some(t) = t_sync { let _ = self.device.poll(wgpu::PollType::wait_indefinitely()); if self.lat.len() < self.lat.capacity() { self.lat.push(t.elapsed().as_secs_f32() * 1e3); } }
        let t4 = web_time::Instant::now();
        if let Some(t) = &self.timer { t.submitted(&self.queue, ts_slot.filter(|_| view.is_some() && self.scene.is_some())); }
        let presented = tex.is_some();
        if let Some(t) = tex { self.target.present(&self.queue, t); }
        let t5 = web_time::Instant::now();
        if let (Some(a), true, true, Target::Window(_)) = (self.auto_lat.as_mut(), presented, view.is_some(), &self.target) {
            if self.frame_n % 120 == 0 { self.target.refresh_period(); }
            let cpu = ((t4 - t1).as_secs_f64() * 1e3) as f32;
            if let Some(n) = a.after_present(web_time::Instant::now(), self.target.period(), cpu, self.gpu_ms) { if !self.target.set_latency(&self.device, n) { a.cur = 3 - n; } }
        }
        if let Some(ti) = self.lat_in.take() {
            self.lat_n = self.lat_n.wrapping_add(1);
            if self.lat_n % 8 == 0 { let _ = self.device.poll(wgpu::PollType::wait_indefinitely()); if self.lat.len() < self.lat.capacity() { self.lat.push(ti.elapsed().as_secs_f32() * 1e3); } }
        }
        let ms = |a: web_time::Instant, b: web_time::Instant| (b - a).as_secs_f64() * 1e3;
        for (k, v) in [ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5)].into_iter().enumerate() { self.prof[k] += v; }
        if let (Some((buf, bpr, w, h)), Some(path)) = (readback, shot) {
            buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let data = buf.slice(..).get_mapped_range().expect("map readback buffer");
            let bgra = matches!(self.target.format(), wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm);
            let mut px = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h { let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize]; for c in row.chunks(4) { if bgra { px.extend_from_slice(&[c[2], c[1], c[0], 255]); } else { px.extend_from_slice(&[c[0], c[1], c[2], 255]); } } }
            image::save_buffer(path, &px, w, h, image::ColorType::Rgba8).map_err(crate::Error::Shot)?;
        }
        Ok(())
    }
}

/// Copy scene light values (Env) into frame values. shadow = shadows on (sun_col.w)
/// Grow the visible-instance buffer and scratch to hold `n` entries (between frames only)
fn grow_vis(device: &wgpu::Device, sc: &mut SceneGpu, n: usize) {
    if (n * 80) as u64 > sc.vis_buf.size() {
        sc.vis_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("vis"), size: (n * 80) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    }
    if sc.scratch.capacity() < n { sc.scratch.reserve(n - sc.scratch.len()); }
}

/// Fill the frame's light slots. With more lights than slots, keep those giving the most light at the camera
/// (intensity / distance², lights whose range does not reach the camera's surroundings count less)
/// Shadow camera of a spot light: perspective over the cone (clipped to 150°), near 5 cm, far = range. Returns (view-projection, field of view)
pub(crate) fn spot_cam(l: &crate::scene::Light, s: &crate::scene::Spot) -> (Mat4, f32) {
    let dir = Vec3::from(s.dir).normalize_or(Vec3::NEG_Z);
    let fov = (2.0 * s.outer.clamp(1e-3, 3.1) + 0.05).min(2.62);
    let up = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    (Mat4::perspective_rh(fov, 1.0, 0.05, l.range.max(0.1)) * Mat4::look_to_rh(Vec3::from(l.pos), dir, up), fov)
}

/// lights = dynamic [0, n_dyn), fixed with cached shadow layers [n_dyn, n_dyn + n_fix) (layer = index − n_dyn, tile fix_t), then baked (specular only)
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_lights(fu: &mut FrameU, lights: &[crate::scene::Light], n_dyn: usize, n_fix: usize, fix_t: u32, pick: &mut Vec<(f32, u32)>, eye: Vec3, spot_t: u32, shadows: bool, clustered: bool) -> u32 {
    pick.clear();
    for (k, l) in lights.iter().enumerate() {
        if l.range <= 0.0 || l.intensity <= 0.0 { continue; }
        let d = (Vec3::from(l.pos) - eye).length();
        let lum = l.intensity * (0.2126 * l.color[0] + 0.7152 * l.color[1] + 0.0722 * l.color[2]);
        let reach = if d > l.range { l.range / d } else { 1.0 };
        pick.push((lum * reach * reach / (1.0 + d * d), k as u32));
    }
    if pick.len() > MAX_LIGHTS { pick.select_nth_unstable_by(MAX_LIGHTS - 1, |a, b| b.0.total_cmp(&a.0)); pick.truncate(MAX_LIGHTS); }
    // Brightest first, so shadow tiles go to the lights that matter most
    pick.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut slots = 0u32;
    let mut max_reach = 0.0f32;
    for (j, &(_, k)) in pick.iter().enumerate() {
        let l = &lights[k as usize];
        max_reach = max_reach.max((Vec3::from(l.pos) - eye).length() + l.range);
        let c = [l.color[0] * l.intensity, l.color[1] * l.intensity, l.color[2] * l.intensity];
        let (dir, co, ci) = match l.spot {
            Some(s) => { let d = Vec3::from(s.dir).normalize_or(Vec3::NEG_Z); let o = s.outer.clamp(1e-3, 3.1); (d, o.cos(), s.inner.clamp(0.0, o - 1e-3).cos()) }
            None => (Vec3::NEG_Z, -2.0, 1.0),
        };
        // sh = (per-frame shadow tile or -1, world size of one shadow texel at 1 m, 1 = specular only (baked light), cached shadow layer + 1 or 0)
        let k = k as usize;
        let fixed = k >= n_dyn && k < n_dyn.saturating_add(n_fix);
        let mut sh = [-1.0, 0.0, if k < n_dyn || fixed { 0.0 } else { 1.0 }, 0.0];
        if let (true, Some(s)) = (fixed && l.shadow && fix_t > 1, l.spot) {
            let (_, fov) = spot_cam(l, &s);
            sh = [-1.0, 2.0 * (fov * 0.5).tan() / fix_t as f32, 0.0, (k - n_dyn + 1) as f32];
        } else if let (true, true, Some(s)) = (k < n_dyn && shadows && l.shadow && (slots as usize) < SPOT_SHADOWS, spot_t > 1, l.spot) {
            let (vp, fov) = spot_cam(l, &s);
            fu.spot_vp[slots as usize] = vp.to_cols_array_2d();
            sh = [slots as f32, 2.0 * (fov * 0.5).tan() / spot_t as f32, 0.0, 0.0];
            slots += 1;
        }
        fu.lights[j] = [[l.pos[0], l.pos[1], l.pos[2], l.range], [dir.x, dir.y, dir.z, co], [c[0], c[1], c[2], ci], sh];
    }
    let (z_near, inv_log_ratio) = crate::passes::lights::depth_params(max_reach);
    fu.nlight = [pick.len() as f32, z_near, inv_log_ratio, if clustered && !pick.is_empty() { 1.0 } else { 0.0 }];
    slots
}

fn light_u(fu: &mut FrameU, e: &Env, shadow: bool) {
    let v4 = |a: [f32; 3], w: f32| [a[0], a[1], a[2], w];
    let up = e.sun_above();
    fu.sun_dir = v4(e.sun_dir, 1.0); fu.sun_col = v4(e.sun.map(|c| c * up), if shadow && up > 0.0 { 1.0 } else { 0.0 });
    fu.hemi_sky = v4(e.hemi_sky, 0.0); fu.hemi_gnd = v4(e.hemi_ground, 0.0);
    let hz = e.haze.unwrap_or_default();
    fu.fog = [e.fog_mode as f32, e.fog_a, e.fog_b, hz.end.max(0.0)]; fu.fog_col = v4(e.fog, hz.sky.clamp(0.0, 1.0));
    fu.zenith = v4(e.zenith, if hz.height > 0.0 { 1.0 / hz.height } else { 0.0 }); fu.horizon = v4(e.horizon, hz.base); fu.sun_disc = v4(e.sun_disc, e.sun_visible * up); fu.cloud = v4(e.cloud, e.veil);
    fu.night = match &e.night {
        Some(n) => {
            let c = Vec3::from(n.moon_pos);
            let mk = if c == Vec3::ZERO || n.moon_radius <= 0.0 { 0.0 } else { n.moon_k.max(0.0) };
            // Moon-fixed axes: x toward the scene origin (the near side faces the earth), z the moon's north made square to x
            let ax = (-c).normalize_or(Vec3::X);
            let up = Vec3::from(n.moon_north).try_normalize().unwrap_or(Vec3::Z);
            let az = (up - ax * ax.dot(up)).try_normalize().unwrap_or(Vec3::Y);
            [[n.night_w.clamp(0.0, 1.0), n.stars.max(0.0), n.mag_limit, n.milky_way.max(0.0)], v4(n.glow, n.star_grid.max(1.0)), v4(n.city_glow, n.star_density.clamp(0.0, 1.0)),
             [n.mag_min, n.mag_max, 0.0, 0.0], v4(n.sky_rot[0], 0.0), v4(n.sky_rot[1], 0.0), v4(n.sky_rot[2], 0.0),
             v4(n.moon_pos, mk), v4(n.moon_color, n.moon_radius.max(0.0)), v4(moon_sun(c, n), n.moon_illum.clamp(0.0, 1.0)),
             v4(ax.to_array(), if n.moon_in_air { 1.0 } else { 0.0 }), v4(az.to_array(), 0.0)]
        }
        None => [[0.0; 4]; 12],
    };
}

/// Direction toward the sun that lights the moon at c: `moon_sun_dir` when given, else from `moon_illum` seen from the origin
/// (elongation ψ with illum = (1 − cos ψ) / 2), turned from the moon's direction toward straight down
fn moon_sun(c: Vec3, n: &crate::scene::NightSky) -> [f32; 3] {
    if let Some(s) = Vec3::from(n.moon_sun_dir).try_normalize() { return s.to_array(); }
    let Some(m) = c.try_normalize() else { return [0.0; 3] };
    let b = (Vec3::NEG_Z - m * -m.z).try_normalize().unwrap_or(Vec3::X);
    let k = 1.0 - 2.0 * n.moon_illum.clamp(0.0, 1.0);
    (m * k + b * (1.0 - k * k).max(0.0).sqrt()).to_array()
}

#[cfg(test)]
mod light_tests {
    use super::*;
    use crate::scene::Light;

    #[test]
    fn keeps_the_brightest_nearest_lights() {
        let mut fu: FrameU = bytemuck::Zeroable::zeroed();
        let mut pick = Vec::with_capacity(64);
        // More equal lights than slots in a row east of the camera, plus one bright light far away
        let n = MAX_LIGHTS + 24;
        let mut ls: Vec<Light> = (0..n).map(|k| Light { pos: [k as f32 * 5.0, 0.0, 0.0], ..Default::default() }).collect();
        ls.push(Light { pos: [5000.0, 0.0, 0.0], intensity: 1e9, range: 10000.0, ..Default::default() });
        ls.push(Light { pos: [1.0, 0.0, 0.0], intensity: 0.0, ..Default::default() }); // off: never drawn
        pick_lights(&mut fu, &ls, usize::MAX, 0, 1, &mut pick, Vec3::ZERO, 1, false, true);
        assert_eq!(fu.nlight[0] as usize, MAX_LIGHTS);
        assert_eq!(fu.nlight[3], 1.0);
        let xs: Vec<f32> = (0..MAX_LIGHTS).map(|j| fu.lights[j][0][0]).collect();
        assert!(xs.contains(&5000.0), "the far but very bright light is kept");
        assert!(xs.contains(&0.0) && xs.contains(&5.0), "the nearest lights are kept");
        assert!(!xs.contains(&((n - 1) as f32 * 5.0)), "the farthest equal light is dropped");
        assert!(fu.lights.iter().take(MAX_LIGHTS).all(|l| l[2][0] > 0.0), "a light with zero intensity is not drawn");
        // Point light: cone marker; spot: cosines of the angles
        pick_lights(&mut fu, &[Light { spot: Some(crate::scene::Spot { dir: [0.0, 2.0, 0.0], inner: 0.2, outer: 0.4 }), ..Default::default() }], usize::MAX, 0, 1, &mut pick, Vec3::ZERO, 1, false, true);
        assert_eq!(fu.nlight[0], 1.0);
        assert!((fu.lights[0][1][1] - 1.0).abs() < 1e-6 && (fu.lights[0][1][3] - 0.4f32.cos()).abs() < 1e-6 && (fu.lights[0][2][3] - 0.2f32.cos()).abs() < 1e-6);
        pick_lights(&mut fu, &[Light::default()], usize::MAX, 0, 1, &mut pick, Vec3::ZERO, 1, false, false);
        assert_eq!(fu.lights[0][1][3], -2.0);
        assert_eq!(fu.nlight[3], 0.0);
    }
}
#[cfg(test)]
mod warm_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Blended and added quads, and what fades: a solid and an alpha-cut quad
    fn quads() -> (Scene, Vec<crate::scene::Part>) {
        use crate::scene::{Env, Material, Part};
        let quad = |x: f32, mat: Material| {
            let v = |a: f32, b: f32| Vertex { pos: [x + a, 6.0, b + 1.0], nrm: [0.0, -1.0, 0.0], uv: [a, b], col: [1.0; 4], ext: [0.0; 4] };
            Part::new("quad", vec![v(-0.8, -0.8), v(0.8, -0.8), v(0.8, 0.8), v(-0.8, 0.8)], vec![0, 1, 2, 0, 2, 3], mat, vec![Mat4::IDENTITY])
        };
        let solid = Material { base: [0.2, 0.5, 0.3, 1.0], ..Default::default() };
        let cut = Material { base: [0.6, 0.5, 0.3, 1.0], cut: 0.5, double: true, ..Default::default() };
        let glow = Material { base: [0.2, 0.3, 0.9, 0.5], blend: true, unlit: true, display: true, ..Default::default() };
        let add = Material { add: true, blend: false, ..glow.clone() };
        (Scene { env: Some(Env { shadow: false, ..Default::default() }), parts: vec![quad(0.0, glow), quad(1.8, add)], ..Default::default() }, vec![quad(-1.8, solid), quad(-3.6, cut)])
    }

    /// The scene shader compiles for these and for an open sea. Nothing is drawn, so FXC can be checked on WARP: that crashes in its own
    /// shader translation when the next test draws with what FXC made
    #[test]
    fn warmed_pipelines_compile() {
        let (scene, fades) = quads();
        let w = Renderer::new_headless((64, 64), &Options::default()).unwrap().warm_with(&scene, WarmExtra { fades: &fades, sea: true });
        assert!(w.run(None, None, &|| {}).pipes.len() > 4);
    }

    /// What warm_with builds on another thread is all that a scene, its fading groups and an open sea draw with: nothing is left to build on
    /// the draw thread, and the picture is the same as without warming
    #[test]
    fn warming_leaves_nothing_to_the_draw_thread() {
        let (scene, _) = quads();
        let fades = || quads().1;
        let view = View { view_proj: Mat4::perspective_infinite_reverse_rh(1.1, 1.5, 0.1) * Mat4::look_to_rh(Vec3::new(0.0, 0.0, 1.0), Vec3::Y, Vec3::Z), eye: Vec3::new(0.0, 0.0, 1.0), fwd: Vec3::Y, focus: Vec3::Y, fov_y: 1.1 };
        let shot = |r: &mut Renderer, warm: bool| {
            if warm {
                let w = r.warm_with(&scene, WarmExtra { fades: &fades(), sea: true });
                let (n, done) = (w.count(), std::sync::atomic::AtomicU32::new(0));
                let made = std::thread::scope(|sc| sc.spawn(|| w.run(None, None, &|| { done.fetch_add(1, Ordering::Relaxed); })).join().unwrap());
                assert_eq!(done.load(Ordering::Relaxed), n, "steps told");
                r.set_scene_warmed(&scene, made);
                assert_eq!(r.missing(scene.parts.iter(), &fades(), true, true), vec![], "left to build after warming");
            } else { r.set_scene(&scene); }
            let have = r.dry.spec.len();
            let g = r.add_group(crate::world::GroupDesc { name: "g".into(), parts: fades(), images: vec![] }).unwrap();
            for _ in 0..50 { r.pump_uploads(); r.frame(Some(&view), None, None).unwrap(); }
            r.set_group_dither(g, 0.0, 0.5);
            r.set_sea(Some(&crate::sea::Sea { level: -3.0, ..Default::default() }));
            let out = std::env::temp_dir().join(format!("trilit_warm_{warm}.png"));
            for _ in 0..3 { r.frame(Some(&view), None, None).unwrap(); }
            r.frame(Some(&view), None, Some(&out)).unwrap();
            if warm { assert_eq!(r.dry.spec.len(), have, "a material pipeline was built after warming"); } else { assert!(r.dry.spec.len() > have, "the check sees pipelines built late"); }
            image::open(&out).unwrap().to_rgba8()
        };
        let new = || Renderer::new_headless((300, 200), &Options::default()).unwrap();
        let (a, b) = (shot(&mut new(), false), shot(&mut new(), true));
        assert!(a == b, "warming changes the picture");
    }
}
