//! LOD meshes (meshopt), and thinning of leaf cards with distance (`card_lods`). Built when the renderer uploads a part, or prebuilt by the caller with build on a loader thread (cell groups: so the upload frame does no simplification).
use crate::scene::{Part, Vertex};

/// Parts that get LOD levels: when the piece triangle total exceeds this and instance count x triangles exceeds this
const LOD_MIN_TRIS: u64 = 1500;
const LOD_MIN_TOTAL: u64 = 40_000;

/// Simplification result: merged vertices and indices per piece (used for drawing when LOD levels exist), the LOD levels produced (error, indices per piece),
/// shape = bit l set when level l kept only the shape for some piece (as `Part::lod_shape`)
pub(crate) struct Auto { pub welded: Vec<Option<(Vec<Vertex>, Vec<u32>)>>, pub levels: Vec<(f32, Vec<Vec<u32>>)>, pub shape: u32 }

/// Prebuild: if LOD levels are produced, replace pieces with merged vertices and indices and fill lods. In every case lod_auto = false (the renderer does not redo it)
pub fn build(part: &mut Part, tune: &crate::options::Tune) {
    if !part.lods.is_empty() || !part.lod_auto { return; }
    part.lod_auto = false;
    if !tune.lod { return; }
    let Some(a) = auto(part, tune, false) else { return };
    for (p, w) in part.prims.iter_mut().zip(a.welded) { if let Some((v, i)) = w { p.verts = v; p.idx = i; } }
    part.lods = a.levels;
    part.lod_shape = a.shape;
}

/// Simplify if the part qualifies for LOD levels. Levels that do not shrink more than 15 % below the previous level are skipped. None if no levels are produced
pub(crate) fn auto(part: &Part, tune: &crate::options::Tune, stats: bool) -> Option<Auto> {
    let tris: u64 = part.prims.iter().map(|p| p.idx.len() as u64 / 3).sum();
    if tris < LOD_MIN_TRIS || tris * (part.instances.len() as u64) < LOD_MIN_TOTAL { return None; }
    let errs = [0.0005f32, 0.002, 0.008, 0.025, 0.075, 0.18];
    let mut welded: Vec<Option<(Vec<Vertex>, Vec<u32>)>> = part.prims.iter().map(|_| None).collect();
    let mut all: Vec<Vec<(Vec<u32>, f32, bool)>> = Vec::new();
    for (k, p) in part.prims.iter().enumerate() {
        if p.idx.is_empty() { all.push(vec![]); continue; }
        let (v, i, l) = make_lods(p, &errs, tune.lod_normal_weight);
        welded[k] = Some((v, i)); all.push(l);
    }
    let (mut last_t, mut last_e) = (tris, 0.0f32);
    let mut levels = vec![];
    let mut shape = 0u32;
    for l in 0..errs.len() {
        let t: u64 = part.prims.iter().enumerate().map(|(k, p)| all[k].get(l).map(|x| x.0.len()).unwrap_or(p.idx.len()) as u64 / 3).sum();
        if stats { println!("  try {} lod {l}: {t} triangles, {} pieces, error {:?}", part.name, part.prims.len(), all.iter().filter_map(|a| a.get(l).map(|x| x.1)).collect::<Vec<_>>()); }
        if t as f32 > last_t as f32 * 0.85 { continue; }
        let e = all.iter().filter_map(|a| a.get(l).map(|x| x.1)).fold(0.0f32, f32::max).max(last_e);
        if all.iter().any(|a| a.get(l).is_some_and(|x| x.2)) { shape |= 1 << levels.len(); }
        levels.push((e, all.iter().enumerate().map(|(k, a)| a.get(l).map(|x| x.0.clone()).unwrap_or_else(|| welded[k].as_ref().map(|w| w.1.clone()).unwrap_or_default())).collect()));
        last_t = t; last_e = e;
    }
    if levels.is_empty() { return None; }
    Some(Auto { welded, levels, shape })
}

/// LOD levels for one piece (meshopt, also preserving normals). First weld vertices that match including attributes (if a GLB keeps separate vertices per triangle, every edge is a border and nothing simplifies).
/// Returns: (merged vertices, merged source indices, per level (indices, error in part coordinates m, shape only))
fn make_lods(p: &crate::scene::Prim, errs: &[f32], nw: f32) -> (Vec<Vertex>, Vec<u32>, Vec<(Vec<u32>, f32, bool)>) {
    let (nv, remap) = meshopt::generate_vertex_remap(&p.verts, Some(&p.idx));
    let mut verts = vec![p.verts[0]; nv];
    for (i, &r) in remap.iter().enumerate() { if r != u32::MAX { verts[r as usize] = p.verts[i]; } }
    let idx: Vec<u32> = p.idx.iter().map(|&i| remap[i as usize]).collect();
    let bytes: &[u8] = bytemuck::cast_slice(&verts);
    let stride = std::mem::size_of::<Vertex>();
    let Ok(ad) = meshopt::VertexDataAdapter::new(bytes, stride, 0) else { return (verts, idx, vec![]) };
    let fl: &[f32] = bytemuck::cast_slice(&verts);
    let lock = vec![false; verts.len()];
    // Attribute weights (convert attribute differences to length [m]): a normal deviation of 1 counts as 30 cm (large, since shading changes show early),
    // UV weight is piece size / UV range (a UV shift of that much moves the texture that much in the world; prevents stripes from jumping)
    let ext = |f: &dyn Fn(&Vertex) -> Vec<f32>| { let mut lo = vec![f32::MAX; 3]; let mut hi = vec![f32::MIN; 3];
        for v in &verts { for (k, x) in f(v).into_iter().enumerate() { lo[k] = lo[k].min(x); hi[k] = hi[k].max(x); } }
        lo.iter().zip(&hi).map(|(a, b)| (b - a).max(0.0).powi(2)).sum::<f32>().sqrt() };
    // Surface texturing (triplanar in part coordinates) picks the projection by the normal's dominant axis, so a small normal change swaps the whole pattern: normal weight x10
    let nw = if p.mat.photo.is_some() { nw * 10.0 } else { nw };
    let size = ext(&|v| v.pos.to_vec());
    let uvr = ext(&|v| v.uv.to_vec());
    let uw = if uvr > 1e-6 { (size / uvr).min(2.0) } else { 0.0 };
    // Give only an error limit per level and simplify as far as possible within it (pieces shrink by different amounts, but the part's level error stays under the same limit)
    let lv = errs.iter().enumerate().map(|(li, &lim)| {
        let target = 3;
        let mut err = 0.0f32;
        let mut shape = false;
        // Normal weight 0.02: a normal deviation of 1 counts as 2 cm error (shading changes count as error so the switch does not happen too early)
        let mut out = meshopt::simplify_with_attributes_and_locks(&idx, &ad, &fl[3..], &[nw, nw, nw, uw, uw], stride, &lock, target, lim,
            meshopt::SimplifyOptions::ErrorAbsolute | meshopt::SimplifyOptions::LockBorder, Some(&mut err)); // Lock borders: keeps seams with pieces of other materials from opening
        // If LockBorder blocked simplification on UV-heavy organic/scanned meshes (e.g. rocks, tree bark, timber planks),
        // retry WITH full normal+UV attribute weights before falling back to shape-only simplification.
        // Because normals & UVs are still protected by the error metric, this stays safe on `high`/`native` tiers.
        if p.mat.cut <= 0.0 && p.mat.photo.is_none() && out.len() * 10 > idx.len() * 7 {
            let mut a_err = 0.0f32;
            let a_out = meshopt::simplify_with_attributes_and_locks(&idx, &ad, &fl[3..], &[nw, nw, nw, uw, uw], stride, &lock, target, lim,
                meshopt::SimplifyOptions::ErrorAbsolute, Some(&mut a_err));
            if a_out.len() >= 3 && a_out.len() * 10 < out.len() * 9 {
                out = a_out;
                err = a_err;
            }
        }
        // For mid/far LODs (lim >= 0.025 m), if attribute-preserving simplification still could not reduce the piece,
        // fall back to pure geometric simplification. Its error measures the shape only: textures and shading can shift
        // well before that, so the level is marked shape-only and the main view uses it only on tiers that allow it (Quality::shape_lod)
        if p.mat.cut <= 0.0 && lim >= 0.025 && out.len() * 10 > idx.len() * 6 {
            let mut g_err = 0.0f32;
            let g_out = meshopt::simplify(&idx, &ad, target, lim, meshopt::SimplifyOptions::ErrorAbsolute, Some(&mut g_err));
            if g_out.len() >= 3 && g_out.len() < out.len() {
                out = g_out;
                err = g_err.max(lim * 0.5);
                shape = true;
            }
        }
        // Disconnected alpha-cut foliage cards cannot be collapsed with LockBorder: apply deterministic golden-ratio thinning for far LODs
        if p.mat.cut > 0.0 && lim >= 0.025 && out.len() * 10 > idx.len() * 8 && idx.len() >= 180 {
            let keep_frac = match li { 3 => 0.60f32, 4 => 0.36, _ => 0.22 };
            let ntri = idx.len() / 3;
            let mut thinned = Vec::with_capacity(((ntri as f32 * keep_frac) as usize + 1) * 3);
            for t in 0..ntri {
                if ((t as f32 * 0.618_034).fract()) < keep_frac {
                    thinned.extend_from_slice(&idx[t * 3..t * 3 + 3]);
                }
            }
            if thinned.len() >= 3 {
                out = thinned;
                err = lim;
            }
        }
        (out, err, shape)
    }).collect();
    (verts, idx, lv)
}

/// Share of the cards that is growing or shrinking at any distance (`card_lods`; the shader has the same value)
const CARD_BAND: f32 = 0.15;
/// Shape error [pixels] allowed for trunk and branches in those levels. They switch at once, unlike the cards: at 0.7 twigs seen against
/// the sky vanished in one frame (up to 57 pixels of a tree), at 0.1 a few pixels change
const WOOD_PX: f32 = 0.1;

/// Far levels for a part made of leaf cards (tree crowns, bushes: pieces with material mode 1) without visible switching. From `from` \[part m / pixel\]
/// on, cards shrink to nothing one after another in an evenly spread order while the remaining ones grow so that the crown keeps its density;
/// at `from / min` and beyond, the share `min` of the cards is left. The shader moves the vertices (`Vertex::ext` = offset from the card centre
/// and place in the order, `Material::imp` = `from`, `min`); the levels made here only leave out what has already shrunk away. Pieces of
/// other modes (trunk and branches) are simplified within a tenth of a pixel, too little to see the switch. `lod_px` = the renderer's `Tune::lod_px`.
/// The levels go before those already in `part.lods`. Ribbon cards (over 3 times as long as wide) keep their length.
pub fn card_lods(part: &mut Part, from: f32, min: f32, lod_px: f32) {
    let min = min.clamp(0.05, 1.0);
    if !(from > 0.0) || min >= 1.0 || !part.prims.iter().any(|p| p.mat.mode == 1 && !p.idx.is_empty()) { return; }
    let last = min * (1.0 + CARD_BAND);
    // (share of cards in the level, size of a pixel [part m] from which the others are gone)
    let steps: Vec<(f32, f32)> = [0.75f32, 0.55, 0.4].into_iter().filter(|f| *f > last * 1.15).map(|f| (f, from * (1.0 + CARD_BAND) / f)).chain([(last, from / min)]).collect();
    let mut levels: Vec<(f32, Vec<Vec<u32>>)> = steps.iter().map(|s| (s.1 * lod_px, vec![])).collect();
    for p in &mut part.prims {
        if p.mat.mode == 1 {
            let ends = spread_cards(&mut p.verts, &mut p.idx);
            p.mat.imp = [from, min, 0.0, 0.0];
            for (l, s) in levels.iter_mut().zip(&steps) { let n = ends.partition_point(|e| e.0 <= s.0); l.1.push(p.idx[..if n == 0 { 0 } else { ends[n - 1].1 }].to_vec()); }
        } else {
            for (l, s) in levels.iter_mut().zip(&steps) { l.1.push(simplify_far(p, s.1 * WOOD_PX)); }
        }
    }
    levels.append(&mut part.lods);
    part.lods = levels;
    part.lod_shape <<= steps.len();
}

/// Order the cards (connected pieces) evenly spread over the list, sort the indices by that order and write offset and place into `ext`.
/// Returns (place in the order 0..1, end in the index list) per card
fn spread_cards(verts: &mut [Vertex], idx: &mut Vec<u32>) -> Vec<(f32, usize)> {
    // Connected pieces: union of the vertices of each triangle, corners at the same place and in the same texture spot counting as one
    let mut root: Vec<u32> = (0..verts.len() as u32).collect();
    fn find(r: &mut [u32], mut i: u32) -> u32 { while r[i as usize] != i { r[i as usize] = r[r[i as usize] as usize]; i = r[i as usize]; } i }
    let mut same = std::collections::HashMap::new();
    for (i, v) in verts.iter().enumerate() {
        let k = (v.pos.map(f32::to_bits), v.uv.map(f32::to_bits));
        let j = *same.entry(k).or_insert(i as u32);
        root[i] = j;
    }
    for t in idx.chunks_exact(3) { for w in [t[1], t[2]] { let (a, b) = (find(&mut root, t[0]), find(&mut root, w)); if a != b { root[a.max(b) as usize] = a.min(b); } } }
    // Cards in the order they first appear (along the branches), then spread by the golden ratio
    let mut cards: Vec<(u32, Vec<u32>)> = vec![];
    let mut at = std::collections::HashMap::new();
    for t in idx.chunks_exact(3) {
        let r = find(&mut root, t[0]);
        let k = *at.entry(r).or_insert_with(|| { cards.push((r, vec![])); cards.len() - 1 });
        cards[k].1.extend_from_slice(t);
    }
    let n = cards.len();
    let mut order: Vec<usize> = (0..n).collect();
    let key = |k: usize| (k as f64 * 0.618_033_988_749_895).fract();
    order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    let mut ends = Vec::with_capacity(n);
    idx.clear();
    for (o, &k) in order.iter().enumerate() {
        let place = (o as f32 + 0.5) / n as f32;
        let c = &cards[k].1;
        let mut own: Vec<u32> = c.clone(); own.sort_unstable(); own.dedup();
        let pos = |i: &u32| glam::Vec3::from(verts[*i as usize].pos);
        let mid = own.iter().map(pos).sum::<glam::Vec3>() / own.len() as f32;
        // Longest direction: farthest vertex from the middle, twice
        let far = |f: glam::Vec3| own.iter().map(pos).max_by(|a, b| a.distance_squared(f).total_cmp(&b.distance_squared(f))).unwrap_or(f);
        let (a, len) = { let p = far(mid); let q = far(p); ((q - p).normalize_or_zero(), q.distance(p)) };
        let wide = 2.0 * own.iter().map(|i| { let d = pos(i) - mid; (d - a * d.dot(a)).length() }).fold(0.0, f32::max);
        let ribbon = len > 3.0 * wide;
        let off: Vec<(u32, glam::Vec3)> = own.iter().map(|i| { let d = pos(i) - mid; (*i, if ribbon { d - a * d.dot(a) } else { d }) }).collect();
        for (i, d) in off { verts[i as usize].ext = [d.x, d.y, d.z, place]; }
        idx.extend_from_slice(c);
        ends.push((place, idx.len()));
    }
    ends
}

/// Shape within `err` \[part m\]; separate small pieces (twigs) below that size go away
fn simplify_far(p: &crate::scene::Prim, err: f32) -> Vec<u32> {
    if p.idx.is_empty() { return vec![]; }
    let (n, remap) = meshopt::generate_vertex_remap(&p.verts.iter().map(|v| v.pos).collect::<Vec<_>>(), Some(&p.idx));
    // First vertex at each place, so that texture seams do not hold the shape
    let mut first = vec![u32::MAX; n];
    for &i in &p.idx { let r = remap[i as usize] as usize; if first[r] == u32::MAX { first[r] = i; } }
    let idx: Vec<u32> = p.idx.iter().map(|&i| first[remap[i as usize] as usize]).collect();
    let Ok(ad) = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&p.verts), std::mem::size_of::<Vertex>(), 0) else { return p.idx.clone() };
    let out = meshopt::simplify(&idx, &ad, 3, err, meshopt::SimplifyOptions::ErrorAbsolute | meshopt::SimplifyOptions::Prune, None);
    if out.len() < p.idx.len() { out } else { p.idx.clone() }
}
