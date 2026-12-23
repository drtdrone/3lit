//! Ray-traced sun shadows (`Tune::ray_shadows`, `Renderer::set_ray_shadows`): solid parts that stand still are put into an acceleration
//! structure and every lit pixel asks it whether the sun is hidden. Everything else that casts (alpha-cut leaves, skinned, faded and moving
//! parts, billboards) keeps to the shadow maps, which then hold only those; a pixel is lit where both say so. Leaves stay out because testing
//! their holes along the ray costs more than all the rest, and moving parts because the list of placed parts would have to be rebuilt
//! every frame. Rays use wgpu's experimental ray queries: without them (or with the switch off) nothing here runs.
use crate::render::{PartGpu, SceneGpu};
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};

/// Frame binding of the acceleration structure
pub(crate) const BINDING: u32 = 35;
const STUB: &str = "fn sun_ray(p: vec3<f32>, n: vec3<f32>) -> f32 { return 1.0; }";
/// Longest ray \[m\]
pub(crate) const REACH: f32 = 20000.0;
/// Pixels by which a ray starts off the surface (LOD meshes stay within half a pixel, see `Tune::lod_px`)
pub(crate) const LIFT_PX: f32 = 1.5;

/// Extra use of vertex and index buffers that go into the structure
pub(crate) fn input(on: bool) -> wgpu::BufferUsages { if on { wgpu::BufferUsages::BLAS_INPUT } else { wgpu::BufferUsages::empty() } }

/// The renderer's shader with the ray function in place of its stand-in
pub(crate) fn source(src: String) -> String {
    assert!(src.contains(STUB), "sun_ray stand-in not found");
    format!("enable wgpu_ray_query;\n{}", src.replacen(STUB, include_str!("rays.wgsl"), 1))
}

pub(crate) struct Rays {
    pub(crate) on: bool,
    pub(crate) tlas: wgpu::Tlas,
    room: u32,
    /// Which parts were placed in the structure when it was built (hash)
    seen: u64,
    /// Meshes on their way through the GPU: (part, its generation, mesh), and whether they are done
    building: Option<(Vec<(usize, u32, wgpu::Blas)>, Arc<AtomicBool>)>,
    /// Meshes the structure refers to, and those of its earlier contents with the frames they are still kept for: wgpu does not keep the
    /// meshes of removed parts alive for frames the GPU is still drawing
    held: Vec<wgpu::Blas>, old: Vec<(u32, Vec<wgpu::Blas>)>,
    /// Instances in it, and triangles of their meshes (each mesh once)
    pub(crate) placed: u32,
    pub(crate) tris: u64,
}

/// What `Rays::update` did
#[derive(PartialEq)]
pub(crate) enum Did { Nothing, Rebuilt, /** `tlas` is a new object: bind groups must be made again */ Replaced }

/// Triangles built in one go, so that a big scene does not hold up a single frame
const BATCH_TRIS: u64 = 2_000_000;
/// Frames for which meshes no longer placed are kept (more than are ever in flight)
const KEEP: u32 = 8;

fn make(device: &wgpu::Device, n: u32) -> wgpu::Tlas {
    device.create_tlas(&wgpu::CreateTlasDescriptor { label: Some("sun-rays"), max_instances: n, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build })
}

impl Rays {
    /// None = the device was opened without ray queries
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) { return None; }
        // Built empty at once: a bind group may not hold one that was never built
        let tlas = make(device, 1);
        let mut enc = device.create_command_encoder(&Default::default());
        enc.build_acceleration_structures([], [&tlas]);
        queue.submit([enc.finish()]);
        Some(Rays { on: true, tlas, room: 1, seen: 0, building: None, held: vec![], old: vec![], placed: 0, tris: 0 })
    }
    /// Meshes still being built: their parts cast by the shadow maps until then
    pub(crate) fn pending(&self) -> bool { self.building.is_some() }

    /// Bring the structure up to date with the scene: sends meshes not built yet to the GPU, and rebuilds the list of placed parts when it
    /// changed. Sets `PartGpu::rayed`. Allocates only when something changed.
    /// The list is built only after its meshes are finished on the GPU: wgpu gives Metal no order between the two, and a list built over
    /// unfinished meshes stays wrong
    pub(crate) fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, sc: &mut SceneGpu) -> Did {
        self.old.retain_mut(|o| { o.0 -= 1; o.0 > 0 });
        if let Some((list, _)) = self.building.take_if(|b| b.1.load(Ordering::Acquire)) {
            for (i, gen, b) in list { if let Some(p) = sc.parts.get_mut(i).filter(|p| p.gen == gen) { p.blas = Some(b); } }
        }
        let on = self.on && sc.shadow.is_some();
        let fit = |p: &PartGpu| on && p.gen != 0 && p.ray && !p.moving && p.skin.is_none() && p.dith == [0.0, 1.0];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut lacking = false;
        for (i, p) in sc.parts.iter().enumerate() {
            if !fit(p) { continue; }
            if p.blas.is_none() { lacking = true; continue; }
            h = (h ^ (((i as u64) << 32) | p.gen as u64)).wrapping_mul(0x100_0000_01b3);
        }
        if lacking && self.building.is_none() { self.build(device, queue, sc, &fit); }
        if h == self.seen { return Did::Nothing; }
        self.seen = h;

        let mut n = 0u32;
        self.tris = 0;
        for p in &mut sc.parts {
            p.rayed = fit(p) && p.blas.is_some();
            if p.rayed { n += p.data.len() as u32; self.tris += p.lod_tris[0]; }
        }
        let held = sc.parts.iter().filter(|p| p.rayed).filter_map(|p| p.blas.clone()).collect();
        self.old.push((KEEP, std::mem::replace(&mut self.held, held)));
        let grown = n > self.room;
        if grown { self.room = n.next_power_of_two(); self.tlas = make(device, self.room); self.placed = 0; }
        let mut k = 0usize;
        for p in sc.parts.iter().filter(|p| p.rayed) {
            for (d, s) in p.data.iter().zip(&p.sph) {
                if s[3] < 0.0 { continue; } // hidden
                // Rows of the 3 x 4 matrix out of its columns
                let m = std::array::from_fn(|i| d[(i % 4) * 4 + i / 4]);
                self.tlas[k] = Some(wgpu::TlasInstance::new(p.blas.as_ref().expect("rayed parts have one"), m, 0, 0xff, 0, wgpu::AccelerationStructureInstanceFlags::empty()));
                k += 1;
            }
        }
        for i in k..self.placed as usize { self.tlas[i] = None; }
        self.placed = k as u32;
        enc.build_acceleration_structures([], [&self.tlas]);
        if grown { Did::Replaced } else { Did::Rebuilt }
    }

    /// Send the next meshes to the GPU, all pieces of a part as one
    fn build(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sc: &SceneGpu, fit: &dyn Fn(&PartGpu) -> bool) {
        let mut need: Vec<Vec<usize>> = vec![];
        let mut at = vec![usize::MAX; sc.parts.len()];
        let mut tris = 0;
        for (k, d) in sc.draws.iter().enumerate() {
            let p = &sc.parts[d.inst];
            if !d.ray || !fit(p) || p.blas.is_some() { continue; }
            if at[d.inst] == usize::MAX {
                if tris >= BATCH_TRIS { continue; }
                tris += p.lod_tris[0];
                at[d.inst] = need.len(); need.push(vec![]);
            }
            need[at[d.inst]].push(k);
        }
        let stride = std::mem::size_of::<crate::scene::Vertex>() as u64;
        let sizes: Vec<Vec<_>> = need.iter().map(|v| v.iter().map(|&k| { let d = &sc.draws[k];
            wgpu::BlasTriangleGeometrySizeDescriptor { vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: (d.vb.size() / stride) as u32,
                index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(d.lods[0].1), flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE } }).collect()).collect();
        let blas: Vec<wgpu::Blas> = sizes.iter().map(|s| device.create_blas(&wgpu::CreateBlasDescriptor { label: Some("sun-rays"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: s.clone() })).collect();
        let entries: Vec<wgpu::BlasBuildEntry> = need.iter().zip(&sizes).zip(&blas).map(|((v, s), blas)| wgpu::BlasBuildEntry { blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(v.iter().zip(s).map(|(&k, size)| { let d = &sc.draws[k];
                wgpu::BlasTriangleGeometry { size, vertex_buffer: &d.vb, first_vertex: 0, vertex_stride: stride, index_buffer: Some(&d.lods[0].0), first_index: Some(0), transform_buffer: None, transform_buffer_offset: None } }).collect()) }).collect();
        // Some at a time: one call needs working memory for all its meshes together
        let mut enc = device.create_command_encoder(&Default::default());
        for c in entries.chunks(64) { enc.build_acceleration_structures(c, []); }
        drop(entries);
        queue.submit([enc.finish()]);
        let done = Arc::new(AtomicBool::new(false));
        let d2 = done.clone();
        queue.on_submitted_work_done(move || d2.store(true, Ordering::Release));
        self.building = Some((need.iter().zip(blas).map(|(v, b)| { let i = sc.draws[v[0]].inst; (i, sc.parts[i].gen, b) }).collect(), done));
    }
}
