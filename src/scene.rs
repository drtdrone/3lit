//! Scene data that the renderer receives. All coordinates are ENU (x east, y north, z up). Reading files is outside the renderer (the caller's loader).
use glam::Mat4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex { pub pos: [f32; 3], pub nrm: [f32; 3], pub uv: [f32; 2], pub col: [f32; 4], pub ext: [f32; 4] }

pub struct Image { pub w: u32, pub h: u32, pub rgba: Vec<u8> }

/// Image surface (part material image): projected from three directions in part coordinates. size = length covered by one tile \[m\], gain = brightness scale,
/// turn = rotate 90°, vary = offset the image per placed object and flip half of them
#[derive(Clone, Copy)]
pub struct Photo { pub image: usize, pub size: f32, pub gain: f32, pub turn: bool, pub vary: bool }

/// image = base color texture (UV), photo = image surface of the part material, decal = sheet applied on a face (depth bias), cut = alpha-cut threshold (0 = off),
/// double = double-sided, unlit = color as-is without lighting, add = additive blending, ground = outdoor ground (macro variation)
/// Billboard orientation of a standard material. Author the quad in the part's XZ plane, centred on its Z axis: x maps to the view's right,
/// z to the view's up (`Face`) or stays along the instance's own Z axis (`Axis`, the quad only turns about it). Instance scale applies per axis,
/// instance colour and alpha apply as usual. In shadow passes the quad faces the light. Billboard parts are never merged
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Billboard { #[default] Off, Face, Axis }

#[derive(Default, Clone)]
pub struct Material { pub base: [f32; 4], pub emissive: [f32; 3], pub metal: f32,
    /// Roughness factor for Mode 0 PBR (0.0 = legacy Lambert-only without specular; > 0.0 or with `mr_map` enables Cook-Torrance GGX specular, clamped to [0.04, 1.0])
    pub roughness: f32,
    pub blend: bool, pub image: Option<usize>, pub photo: Option<Photo>,
    /// Mode 0 tangent-space normal map (linear Rgba8Unorm, OpenGL +Y) and strength scale (0.0 defaults to 1.0)
    pub normal_map: Option<usize>, pub normal_scale: f32,
    /// Mode 0 metallic-roughness map (glTF convention: G = roughness, B = metallic; linear Rgba8Unorm)
    pub mr_map: Option<usize>,
    /// Mode 0 ambient occlusion map (R channel; linear Rgba8Unorm) and strength (0.0 defaults to 1.0)
    pub ao_map: Option<usize>, pub ao_strength: f32,
    /// Mode 0 emissive texture (sRGB Rgba8UnormSrgb, multiplied by `emissive`)
    pub emissive_map: Option<usize>,
    /// Optional UV offset & scale `[off_u, off_v, scale_u, scale_v]` for Mode 0 PBR maps (`normal_map`, `mr_map`, `ao_map`, `emissive_map`). All-zero defaults to `[0, 0, 1, 1]`
    pub pbr_uv: [f32; 4],
    /// When true (Mode 0, unskinned), `Vertex::ext` holds a MikkTSpace vertex tangent `(tx, ty, tz, handedness)` instead of using screen-space derivatives for normal mapping
    pub has_tangent: bool,
    /// Ground (modes 0 and 3, with or without `ground`) that is sand where `Vertex::ext[0]` says so (0..1): grains, shell bits, wind ripples and patches instead of
    /// one flat colour. At an open sea (`Renderer::set_sea`) the waves wet it: a sheet of water, then sand full of water that shines, then
    /// seconds later air gets in and it turns matt, and a line of drift at the reach of the waves
    pub sand: bool,
    pub decal: bool,
    pub cut: f32, pub double: bool, pub unlit: bool, pub add: bool, pub ground: bool,
    /// Priority among coplanar overlaps (0 = base). Higher values win the depth test by being pulled forward in proportion to distance (render.rs LAYER_PULL)
    pub layer: u8,
    /// Shadow pass only (shadow-only group: all vertices are discarded in the view pass), does not cast shadows (view-only group)
    pub shadow_only: bool, pub no_cast: bool,
    /// Blended or additive materials: blend in display (sRGB-encoded) space like WebGL / three.js instead of linear space, for thin overlays
    /// (prop discs, lines, marks) to match the web build. Drawn in a pass after all other translucent draws (far to near among themselves)
    pub display: bool,
    /// Standard materials (mode 0): camera-facing quads (lamp glow sprites, beacon flares, exhaust or plume cards); see [`Billboard`]
    pub billboard: Billboard,
    /// Standard materials (mode 0): lit as if nothing shadows them (no sun or spot shadows on it), e.g. thin prop blades that would show self-shadow streaks
    pub no_receive: bool,
    /// Draw mode: 0 default, 1 tree leaves, 2 tree bark, 3 heightmap terrain, 4 tree impostor, 5 water. 6 and up = shader extension (ext.rs).
    /// swap = switch between tree mesh and impostor (switch screen size \[part m/pixel\], cross-fade band width ratio), imp = impostor (half extent, center height, light coming through the crown: 0 green leaves .. 1 pale petals, variant);
    /// on tree leaves (mode 1) imp = thinning with distance, filled in by `lod::card_lods` (all zero = none)
    pub mode: u8, pub swap: [f32; 2], pub imp: [f32; 4],
    /// Extension material values (mat.ext in the shader; meaning is defined by the extension)
    pub ext: [[f32; 4]; 22],
    /// Standard materials (mode 0): curtain-wall panes that each tilt and bow a little, so reflections break up per pane (see [`Panes`])
    pub panes: Panes,
    /// Standard materials (mode 0): see-through welded wire mesh (fence panels); see [`WireMesh`]
    pub wire: WireMesh,
    /// Glow channel (1..15, 0 = none): `Renderer::set_glow_gain` scales `emissive` (and `emissive_map`) of every material on the
    /// channel, and the whole colour of `unlit` materials, at run time. For lamp heads, lit windows, LEDs that follow the time of day
    pub glow_ch: u8,
    /// Standard materials (mode 0): live screen (`Renderer::add_screen`) shown on the surface: as the emissive map (colour = `emissive` × screen,
    /// replacing `emissive_map`), or for `unlit` materials as the colour image (colour = `base` × screen). Light and reflections still fall on
    /// a lit screen, so a dark glossy `base` with `emissive` 1 looks like a backlit display behind glass. The screen must exist when the part is
    /// uploaded; a removed screen keeps showing its last image
    pub screen: Option<crate::screens::ScreenId> }

impl Material {
    /// Value of GROUND in the shader: 0 = no ground, 1 = ground, 2 = ground with sand, 3 = sand without what `ground` adds
    /// Water that is neither a river nor the open sea
    pub(crate) fn is_lake(&self) -> bool { self.mode == 5 && !self.ground && !(self.swap[0] > 1.5 && self.swap[0] < 2.5) }
    pub(crate) fn ground_kind(&self) -> u8 { if self.sand && matches!(self.mode, 0 | 3) { if self.ground { 2 } else { 3 } } else { self.ground as u8 } }
}
/// Welded wire mesh (`Material::wire`): only the wires are drawn, the gaps are transparent. The grid is laid out in world space on
/// each face (vertical wires every `pitch[0]` \[m\] along the face, horizontal wires every `pitch[1]` \[m\] up it), so stretched panels
/// keep the same mesh size and adjoining panels line up. `width` = wire thickness \[m\]. Where wires get thinner than a pixel, the mesh
/// fades to a film of its average coverage (no shimmer or moiré). Near-horizontal faces (panel top and bottom edges) are not drawn.
/// The pattern sets alpha, so use it with `blend` (or `cut` for a hard, alpha-tested edge that loses the distant film).
/// Blended materials do not cast shadows. `pitch[0]` = 0 turns it off
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct WireMesh { pub pitch: [f32; 2], pub width: f32 }

/// Glass panes of a curtain wall (`Material::panes`, or `pane_normal` in shader extensions). Panes are laid out in world space on
/// the surface (horizontal along the wall, vertical up it; on near-horizontal surfaces along world X), so they do not swim with the
/// camera. Each pane tilts by a random angle up to `tilt` \[rad\] about both pane axes and bows by `bow` (normal tilt at the pane
/// edge \[rad\], convex). The variation fades out where a pane is smaller than about two pixels. `size` = 0 turns it off
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Panes { pub size: [f32; 2], pub tilt: f32, pub bow: f32 }


/// Tree impostor bake request (baked by passes/impostor.rs when the scene is uploaded). bark, leaf, out = indices into images (out is a slot with no image; the baked image goes there)
pub struct ImpBake { pub name: String, pub vars: Vec<ImpVar>, pub bark: usize, pub leaf: usize, pub out: usize }
/// One variant: bark and leaf meshes (body coordinates ENU), impostor frame half extent and center height \[m\]
pub struct ImpVar { pub wood: (Vec<Vertex>, Vec<u32>), pub leaf: (Vec<Vertex>, Vec<u32>), pub half: f32, pub cy: f32 }

pub struct Prim { pub verts: Vec<Vertex>, pub idx: Vec<u32>, pub mat: Material }

/// One part: pieces (one per material) and the instances where the part is placed (icol = per-instance color, white if absent).
/// lods = prebuilt far LOD levels (LOD error \[part m\], indices per piece). lod_auto = when lods is empty, the renderer builds reduced versions during upload
/// (when upload time matters, as for cell groups, build them beforehand with lod::build on the loader thread; this then becomes false).
/// lod_shape = bit l set: `lods[l]` keeps only the shape (texture coordinates and normals not preserved, so textures and shading may
/// shift); the main view uses such levels only on quality tiers that allow it (`Quality::shape_lod`), shadow maps always may
pub struct Part { pub name: String, pub prims: Vec<Prim>, pub instances: Vec<Mat4>, pub icol: Option<Vec<[f32; 3]>>, pub lods: Vec<(f32, Vec<Vec<u32>>)>, pub lod_auto: bool, pub lod_shape: u32 }

/// Dynamic point or spot light, set every frame with `Renderer::set_lights`.
/// `color` is linear and `intensity` uses the same scale as `Env::sun`: at 1 m a light of intensity 1 lights a facing
/// surface as much as a sun of strength 1. Light falls off with the square of distance and fades to zero at `range` \[m\].
/// Lights add to the sun and sky outdoors and to baked light indoors. Spot lights can cast shadows (`shadow`).
/// Active lights are culled per 16×9×24 view-frustum cluster on the GPU (`Tune::light_clusters`)
#[derive(Clone, Copy, Debug)]
pub struct Light { pub pos: [f32; 3], pub color: [f32; 3], pub intensity: f32, pub range: f32, pub spot: Option<Spot>,
    /// Spot lights only: cast shadows (up to 4 shadowed spots per frame, the ones giving the most light at the camera; cones wider than about 150° are clipped to that)
    pub shadow: bool }
/// Reflections of the surroundings in glossy surfaces (`Renderer::set_reflections`). Without them, glossy surfaces reflect only the sky.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reflections {
    /// Ground plane seen in reflections: a reflected ray going down from the surface point hits the plane and shows the ground there,
    /// painted by the shader extension's `ext_ground_refl` (optional, default unpainted) and lit by the sun (with shadows) and the sky. Because the ray starts at the
    /// surface point, near ground moves with the right parallax as the eye moves (unlike a reflection looked up by direction only)
    pub ground: Option<ReflGround>,
    /// Comparison only: start every reflected ray at this one point instead of the surface point, as one infinite-distance
    /// cubemap captured there would show it (the reflection then does not move with the eye)
    pub single_origin: Option<[f32; 3]>,
}
/// Flat ground for `Reflections::ground`: height \[m\] and diffuse colour (linear) before `ext_ground_refl` paints it
#[derive(Clone, Copy, Debug)]
pub struct ReflGround { pub z: f32, pub albedo: [f32; 3] }

/// Spot cone: `dir` points where the light shines (ENU, need not be unit length), `outer` is the half angle where light ends,
/// `inner` the half angle where it starts to fade \[rad\]
#[derive(Clone, Copy, Debug)]
pub struct Spot { pub dir: [f32; 3], pub inner: f32, pub outer: f32 }
impl Default for Light {
    fn default() -> Self { Self { pos: [0.0; 3], color: [1.0; 3], intensity: 10.0, range: 20.0, spot: None, shadow: false } }
}

/// Reflection probe (`Renderer::set_probes`): a cube captured from `pos`, looked up by projecting the reflected ray onto the
/// box (`min`, `max`), so surfaces lying on the box faces reflect at the right place as the eye moves. Fit the box to the space
/// around the capture point: a street canyon between two rows of facades, the ground at its bottom, as high as the taller
/// facade (rays leaving through the top read the sky by direction). Surfaces inside the box
/// or within `margin` of it use the probe; where probes overlap they blend by that distance
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probe {
    /// Capture point \[m\], inside the box and clear of geometry (street centre a few metres up)
    pub pos: [f32; 3],
    /// Projection box \[m\]
    pub min: [f32; 3], pub max: [f32; 3],
    /// Fade distance outside the box \[m\]: weight 1 on the box, 0 this far outside
    pub margin: f32,
}

/// Outdoor light, sky, fog. Colors are linear; light colors include intensity. Directions are ENU
#[derive(Clone)]
pub struct Env {
    pub sun_dir: [f32; 3], pub sun: [f32; 3], pub hemi_sky: [f32; 3], pub hemi_ground: [f32; 3], pub shadow: bool, pub shadow_half: f32, pub shadow_far: f32, pub shadow_size: u32,
    /// Mid shadow cascade half width \[m\] (0 = none): placed next to the near map at the same size, draws coarse shadows over a wide area (buildings and terrain of a large region)
    pub shadow_half2: f32,
    /// Optional 3rd (ultra-far) shadow cascade half width \[m\] (0 = none, active when `shadow_half2 > 0`): covers city/terrain scale while keeping cascade 0 tight for close-up chasing
    pub shadow_half3: f32,
    /// Fog: 0 none, 1 linear (near, far), 2 exponential (σ)
    pub fog_mode: u32, pub fog: [f32; 3], pub fog_a: f32, pub fog_b: f32,
    pub zenith: [f32; 3], pub horizon: [f32; 3], pub sun_disc: [f32; 3], pub sun_visible: f32, pub cloud: [f32; 3], pub veil: f32,
    /// Volumetric cloud coverage (0-1)
    pub cover: f32,
    /// Ground macro variation (prefabs.json groundMacro): dark-side and bright-side colors (normalized to mean 1)
    pub macro_lo: [f32; 3], pub macro_hi: [f32; 3],
    /// Night and twilight sky terms (None = day sky only, unchanged). See [`NightSky`]
    pub night: Option<NightSky>,
    /// How fog meets the sky and thins with height (None = one flat fog colour and density everywhere). See [`Haze`]
    pub haze: Option<Haze>,
}

/// Fog over long views (`Env::haze`), on top of `Env::fog_mode`. For everything that takes fog: solid and see-through surfaces, water,
/// grass, particles, shader extensions; light points and pools dim by the same amount. The default changes nothing
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Haze {
    /// Share of the fog colour taken from the sky behind the point (its bearing; its height above the horizon, or the horizon below it)
    /// instead of `Env::fog`. At 1 far things melt into the sky: brighter toward a low sun, with the twilight and city glow
    pub sky: f32,
    /// Horizontal distance \[m\] by which fog is complete whatever its density, closing from half of it on (0 = never).
    /// Set it to the draw distance and the edge of the drawn world does not show
    pub end: f32,
    /// Height \[m\] over which the density falls to 1/e (0 = the same at every height). Exponential fog only (`fog_mode` 2)
    pub height: f32,
    /// Height z \[m\] where the density is `Env::fog_a`, usually ground or sea level
    pub base: f32,
}

/// Night and twilight additions to the sky (`Env::night`). The base colours (`Env::zenith`, `horizon`) and the lights stay the
/// caller's; this adds what a day sky has not: a glow low on the horizon toward the set sun, the glow of a city's lights near the
/// horizon, a generated star field with a limiting magnitude, and the Milky Way. Stars turn with the sky (`sky_rot`), fade near
/// the horizon, keep the same total light at any resolution, and are dimmed by the thin cloud veil (`Env::veil`).
/// The glow terms also reach reflections of the sky; stars and the Milky Way are drawn on the sky background only
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NightSky {
    /// Share of the twilight glow (0 = none, 1 = full)
    pub night_w: f32,
    /// Twilight glow colour toward the sun's bearing, low over the horizon (linear)
    pub glow: [f32; 3],
    /// City light glow near the horizon in every direction (linear, added)
    pub city_glow: [f32; 3],
    /// Star strength (0 = none, 1 = full)
    pub stars: f32,
    /// Faintest visible star magnitude (6 = dark country sky, 3 = city)
    pub mag_limit: f32,
    /// Milky Way strength (0 = none)
    pub milky_way: f32,
    /// World (ENU) to equatorial axes (x toward right ascension 0 h, y toward 6 h, z the north celestial pole), rows:
    /// `e = sky_rot · d`. Turn it with sidereal time and the observer's latitude so the stars move across the sky
    pub sky_rot: [[f32; 3]; 3],
    /// Star field: cells across a unit direction, share of cells holding a star, brightest and faintest generated magnitude
    pub star_grid: f32, pub star_density: f32, pub mag_min: f32, pub mag_max: f32,
    /// Moon, an exact sphere at its real place: centre in world coordinates \[m\] (zero = no moon; about 384 000 km away seen
    /// from the scene origin, so the camera's own position gives parallax and a camera can fly up to it), radius \[m\], strength
    /// (0 = none), colour (linear). It is drawn in the sky pass behind all geometry
    pub moon_pos: [f32; 3], pub moon_radius: f32, pub moon_k: f32, pub moon_color: [f32; 3],
    /// Direction toward the sun that lights the moon (world). Zero = from `moon_illum` (lit fraction seen from the scene origin,
    /// 0 new, 1 full) with the lit side facing down, toward a sun below the horizon. `Env::sun_dir` is not used, because a scene
    /// often turns its sun light toward the moon to stand in for moonlight. Give it for cameras far from the origin
    pub moon_sun_dir: [f32; 3], pub moon_illum: f32,
    /// Direction of the moon's north pole (world). Zero = world up. With `Renderer::set_moon_map` the map's 0° longitude
    /// faces the scene origin and its north faces this way
    pub moon_north: [f32; 3],
    /// Seen through the air from the ground: hidden below the horizon and with a soft glow around it. Off for cameras in space
    pub moon_in_air: bool,
}

impl Env {
    /// Share of the sun above the horizon (1 = whole disc up, 0 = set, from −0.83° to +0.27° elevation of `sun_dir`).
    /// The renderer scales the sun light, disc and shadows by it, so a sun below the horizon leaves only the hemisphere light
    pub fn sun_above(&self) -> f32 {
        let d = self.sun_dir;
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l <= 0.0 { return 0.0; }
        let t = ((d[2] / l + 0.0145) / 0.0192).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Mean radius of the moon \[m\]
pub const MOON_RADIUS: f32 = 1_737_400.0;
/// Mean distance from the earth to the moon \[m\]
pub const MOON_DISTANCE: f32 = 384_400_000.0;

impl Default for NightSky {
    /// A dark sky: full stars to magnitude 6, a faint Milky Way (0.1), no glow, no moon; equatorial axes equal to ENU (north pole at
    /// the zenith)
    fn default() -> Self {
        Self { night_w: 0.0, glow: [0.0; 3], city_glow: [0.0; 3], stars: 1.0, mag_limit: 6.0, milky_way: 0.1,
               sky_rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], star_grid: 72.0, star_density: 0.11, mag_min: -1.0, mag_max: 6.5,
               moon_pos: [0.0; 3], moon_radius: MOON_RADIUS, moon_k: 0.0, moon_color: [0.9, 0.86, 0.76], moon_sun_dir: [0.0; 3], moon_illum: 1.0, moon_north: [0.0; 3], moon_in_air: true }
    }
}




/// Prebaked indoor lighting. Values are illuminance in display units (exposure and brightness scale already applied)
pub struct Bake {
    pub floor: Vec<f32>, pub fnx: u32, pub fny: u32, pub f0: [f32; 4],
    pub vol_a: Vec<f32>, pub vol_b: Vec<f32>, pub vnx: u32, pub vny: u32, pub vnz: u32, pub v0: [f32; 3], pub vs: [f32; 3],
    pub lamp_rgb: [f32; 3],
    /// Detail light maps (front and top faces of walls, shelves, cargo; 0.05 m): atlas texture RG half precision (R illuminance, G depth m, none −1), map headers (three RGBA per map), per-face-kind lookup table (1024 x 5 RGBA)
    pub det: Vec<u16>, pub det_w: u32, pub det_h: u32, pub meta: Vec<f32>, pub n_maps: u32, pub idx: Vec<f32>, pub det_r: [f32; 4],
}

pub struct Scene { pub parts: Vec<Part>, pub images: Vec<Image>, pub bake: Option<Bake>, pub env: Option<Env>, pub tris: usize, pub draws: usize, pub objects: usize, /** Tree impostors the renderer bakes on the GPU when the scene is uploaded */ pub imp_bakes: Vec<ImpBake>, /** Shader extension resource values (in ShaderExt::bindings order; None or missing slots are zero) */ pub ext: Vec<Option<crate::ext::ExtData>>, /** Optional skeletal skins attached by part index (`(part_index, Skin)`) */ pub skins: Vec<(usize, crate::skin::Skin)>, /** Optional block-compressed textures (BC7/BC5/ASTC) replacing `images[idx]` when supported by the GPU adapter */ pub compressed_images: Vec<(usize, crate::ktx2::CompressedImage)> }


/// Volumetric cloud noise: weather map 512² and shape 64³ (R8), threshold derived from coverage (0-1)
pub struct CloudNoise { pub weather: Vec<u8>, pub shape: Vec<u8>, pub threshold: f32 }

/// Grass field: clump mesh (f32 vertex data, indices), base height \[m\], cover mask (R8 where present, origin and size in m), strip (center line p, half width), heightmap (root height, grass fraction)
pub struct GrassField {
    pub clump_verts: Vec<f32>, pub clump_idx: Vec<u32>, pub ground: f32,
    pub mask: Option<GrassMask>,
    pub strip: Option<([f32; 4], f32)>,
    pub height: Option<GrassHeight>,
    /// None = lawn clumps (`clump_verts` heights normalised to 1, scaled to 7–13 cm, procedural lawn colour tinted by the vertex
    /// colour). Some = the clump is a real grass mesh in metres, coloured by its vertex colours; see [`GrassMesh`]
    pub mesh: Option<GrassMesh>,
}
/// Real grass mesh clumps (`GrassField::mesh`): `clump_verts` in metres (Y up, root at y = 0), vertex colour = linear albedo,
/// `tb.x` = height share along each blade (0 at the root, 1 at the tip; drives wind bending), `tb.y` = per-blade random 0..1 (far
/// clumps keep only the blades below a share that falls with distance), `tb.z` = per-blade phase. One clump per cell of
/// `spacing` metres on the high tier (coarser on lower tiers, in the same ratio as lawn clumps), each scaled by a random factor in
/// `scale` and turned to a random heading
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassMesh { pub spacing: f32, pub scale: [f32; 2] }
pub struct GrassMask { pub data: Vec<u8>, pub w: u32, pub h: u32, pub origin: [f32; 2], pub size: [f32; 2] }
/// Heights (w x rows f32), origin and size \[m\], cell count, grass fraction (0-1, own size)
pub struct GrassHeight { pub h: Vec<f32>, pub w: u32, pub rows: u32, pub origin: [f32; 2], pub size: [f32; 2], pub n: [f32; 2], pub share: Option<(Vec<f32>, u32, u32)> }

impl Default for Env {
    /// Clear day (sun elevation about 58°, southeast), no fog or volumetric clouds. Typical clear-sky brightness
    fn default() -> Self {
        let d = glam::Vec3::new(0.4, -0.3, 0.85).normalize();
        Env { sun_dir: d.into(), sun: [3.0, 2.9, 2.7], hemi_sky: [0.55, 0.65, 0.85], hemi_ground: [0.3, 0.27, 0.22], shadow: true, shadow_half: 60.0, shadow_far: 400.0, shadow_size: 2048, shadow_half2: 0.0, shadow_half3: 0.0,
            fog_mode: 0, fog: [0.7, 0.8, 0.9], fog_a: 0.0, fog_b: 0.0,
            zenith: [0.12, 0.3, 0.7], horizon: [0.55, 0.7, 0.88], sun_disc: [12.0, 11.0, 10.0], sun_visible: 1.0, cloud: [1.0; 3], veil: 0.0,
            cover: 0.0, macro_lo: [1.0; 3], macro_hi: [1.0; 3], night: None, haze: None }
    }
}

impl Default for Scene {
    /// Empty outdoor scene (Env::default). Indoor scenes need prebaked lighting (bake)
    fn default() -> Self { Scene { parts: vec![], images: vec![], bake: None, env: Some(Env::default()), tris: 0, draws: 0, objects: 0, imp_bakes: vec![], ext: vec![], skins: vec![], compressed_images: vec![] } }
}

impl Part {
    /// Part with a single piece
    pub fn new(name: &str, verts: Vec<Vertex>, idx: Vec<u32>, mat: Material, instances: Vec<Mat4>) -> Self {
        Part { name: name.into(), prims: vec![Prim { verts, idx, mat }], instances, icol: None, lods: vec![], lod_auto: true, lod_shape: 0 }
    }
}
