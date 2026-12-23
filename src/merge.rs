//! Static batching: merge small opaque single-instance parts that share a cell (cell \[m\]) and material (ignoring color) into one part.
//! Color (material base, instance color) is baked into vertex colors and the instance matrix into vertices (the merged part has one identity-matrix instance). Merging is per cell, so frustum culling still works per cell.
//! Fewer draw calls means less CPU command recording (large effect on PCs with weak CPUs).
//! Single-instance parts never get LOD levels anyway (lod.rs: triangles x instances under 300 k), so merging loses no LOD levels.
//! Outdoor scenes only: the indoor shading (shade_in) does not use vertex colors. Parts to be moved by handle are excluded with keep.
use crate::scene::{Material, Part, Prim};
use std::collections::HashMap;

/// Merge result: part count before and after
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats { pub before: usize, pub merged_from: usize, pub after: usize }

/// Mergeable material: normal mode, no texture, opaque (not blend, additive or alpha-cut), no extension values
fn mergeable(m: &Material) -> bool {
    m.mode == 0 && m.billboard == crate::scene::Billboard::Off && m.image.is_none() && m.photo.is_none() && m.screen.is_none() && !m.blend && !m.add && m.cut <= 0.0 && m.wire.pitch[0] <= 0.0 && m.ext.iter().all(|v| *v == [0.0; 4])
}

/// Material key without color
fn key(m: &Material) -> [u32; 12] {
    [m.emissive[0].to_bits(), m.emissive[1].to_bits(), m.emissive[2].to_bits(), m.metal.to_bits(), m.double as u32, m.unlit as u32, m.ground_kind() as u32,
     m.layer as u32, m.decal as u32, m.shadow_only as u32, m.no_cast as u32, m.no_receive as u32 | (m.display as u32) << 1 | (m.glow_ch as u32) << 2]
}

/// Merge condition for a part: not in keep, one instance, no prebuilt LOD levels, all pieces have mergeable materials, fewer than max_tris triangles
pub fn merge_static(parts: Vec<Part>, cell: f32, max_tris: usize, keep: &dyn Fn(&Part) -> bool) -> (Vec<Part>, Stats) {
    let before = parts.len();
    let mut out = Vec::with_capacity(parts.len());
    // (cell x, cell y, material key) -> merged piece index
    let mut groups: HashMap<(i32, i32, [u32; 12]), usize> = HashMap::new();
    let mut merged: Vec<(String, Prim)> = vec![];
    let mut merged_from = 0;
    for p in parts {
        let tris: usize = p.prims.iter().map(|q| q.idx.len() / 3).sum();
        let ok = !keep(&p) && p.instances.len() == 1 && p.lods.is_empty() && tris < max_tris && p.prims.iter().all(|q| mergeable(&q.mat));
        if !ok { out.push(p); continue; }
        merged_from += 1;
        let m = p.instances[0];
        let ic = p.icol.as_ref().map(|c| c[0]).unwrap_or([1.0; 3]);
        let t = m.w_axis;
        let (cx, cy) = ((t.x / cell).floor() as i32, (t.y / cell).floor() as i32);
        for q in p.prims {
            let k = (cx, cy, key(&q.mat));
            let gi = *groups.entry(k).or_insert_with(|| {
                let mut mat = q.mat.clone(); mat.base = [1.0; 4];
                merged.push((format!("merged-{cx}-{cy}-{}", merged.len()), Prim { verts: vec![], idx: vec![], mat }));
                merged.len() - 1
            });
            let g = &mut merged[gi].1;
            let b = g.verts.len() as u32;
            let base = q.mat.base;
            for v in &q.verts {
                let mut w = *v;
                w.pos = m.transform_point3(glam::Vec3::from(v.pos)).into();
                w.nrm = m.transform_vector3(glam::Vec3::from(v.nrm)).into();
                w.col = [v.col[0] * ic[0] * base[0], v.col[1] * ic[1] * base[1], v.col[2] * ic[2] * base[2], v.col[3] * base[3]];
                g.verts.push(w);
            }
            g.idx.extend(q.idx.iter().map(|i| i + b));
        }
    }
    for (name, prim) in merged {
        out.push(Part { name, prims: vec![prim], instances: vec![glam::Mat4::IDENTITY], icol: None, lods: vec![], lod_auto: false, lod_shape: 0 });
    }
    let after = out.len();
    (out, Stats { before, merged_from, after })
}
