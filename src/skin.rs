//! Skeletal animation and GPU skinning helpers (zero extra dependencies).
//!
//! Vertices carry up to 4 bone influences packed into `Vertex::ext` via [`pack_skin_ext`]:
//! each component stores `joint_index + weight * 0.5`, decoded in the vertex shader without
//! increasing the 64-byte `Vertex` stride for non-skinned meshes.
use glam::{Mat4, Quat, Vec3};

/// One node in a skeleton hierarchy (local TRS in part/glTF space).
#[derive(Clone, Debug)]
pub struct JointNode {
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4], // xyzw quaternion
    pub scale: [f32; 3],
}

impl Default for JointNode {
    fn default() -> Self {
        Self { parent: None, translation: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3] }
    }
}

/// Skin binding for one part: maps joint indices `0..joints.len()` to node indices in `nodes`
/// and their inverse bind matrices.
#[derive(Clone, Debug)]
pub struct Skin {
    /// Node index in `nodes` for each joint slot (`0..joints.len()`).
    pub joints: Vec<usize>,
    /// Inverse bind matrix per joint (same length as `joints`).
    pub inverse_bind: Vec<Mat4>,
    /// Skeleton node hierarchy in topological order (parents before children).
    pub nodes: Vec<JointNode>,
    /// Optional mesh node index whose inverse world transform converts joints into mesh-local space.
    pub mesh_node: Option<usize>,
}

/// Property animated by a keyframe channel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ChannelPath { Translation, Rotation, Scale }

/// Keyframe interpolation mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Interp { Step, Linear }

/// One animation channel targeting a node in `Skin::nodes`.
#[derive(Clone, Debug)]
pub struct Channel {
    pub node: usize,
    pub path: ChannelPath,
    pub interp: Interp,
    pub times: Vec<f32>,
    /// Flat float array: 3 floats per key for Translation/Scale, 4 (xyzw) for Rotation.
    pub values: Vec<f32>,
}

/// Keyframe animation clip.
#[derive(Clone, Debug, Default)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<Channel>,
}

/// Pack 4 `(joint, weight)` influences into `Vertex::ext` (`joint as f32 + weight * 0.5`).
/// Weights are normalized to sum to 1 (if all zero, falls back to `[1, 0, 0, 0]`).
pub fn pack_skin_ext(joints: [u16; 4], weights: [f32; 4]) -> [f32; 4] {
    let mut w = [weights[0].max(0.0), weights[1].max(0.0), weights[2].max(0.0), weights[3].max(0.0)];
    let sum: f32 = w.iter().sum();
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for v in &mut w { *v *= inv; }
    } else {
        w = [1.0, 0.0, 0.0, 0.0];
    }
    [
        joints[0] as f32 + w[0].clamp(0.0, 1.0) * 0.5,
        joints[1] as f32 + w[1].clamp(0.0, 1.0) * 0.5,
        joints[2] as f32 + w[2].clamp(0.0, 1.0) * 0.5,
        joints[3] as f32 + w[3].clamp(0.0, 1.0) * 0.5,
    ]
}

impl Skin {
    /// Evaluate `clip` at `time` (seconds) and write one skinning matrix (`joint_world * inverse_bind`)
    /// per joint into `out`. Pass `clip = None` to evaluate the rest pose.
    pub fn pose(&self, clip: Option<&Clip>, time: f32, looping: bool, out: &mut Vec<Mat4>) {
        let n = self.nodes.len();
        let mut t: Vec<Vec3> = self.nodes.iter().map(|x| Vec3::from(x.translation)).collect();
        let mut r: Vec<Quat> = self.nodes.iter().map(|x| Quat::from_xyzw(x.rotation[0], x.rotation[1], x.rotation[2], x.rotation[3]).normalize()).collect();
        let mut s: Vec<Vec3> = self.nodes.iter().map(|x| Vec3::from(x.scale)).collect();

        if let Some(c) = clip {
            let tm = if c.duration > 1e-6 {
                if looping { time.rem_euclid(c.duration) } else { time.clamp(0.0, c.duration) }
            } else {
                0.0
            };
            for ch in &c.channels {
                if ch.node >= n || ch.times.is_empty() { continue; }
                let (i0, i1, frac) = sample_key(&ch.times, tm, ch.interp);
                match ch.path {
                    ChannelPath::Translation if ch.values.len() >= (i1 + 1) * 3 => {
                        let a = Vec3::from_slice(&ch.values[i0 * 3..i0 * 3 + 3]);
                        let b = Vec3::from_slice(&ch.values[i1 * 3..i1 * 3 + 3]);
                        t[ch.node] = a.lerp(b, frac);
                    }
                    ChannelPath::Scale if ch.values.len() >= (i1 + 1) * 3 => {
                        let a = Vec3::from_slice(&ch.values[i0 * 3..i0 * 3 + 3]);
                        let b = Vec3::from_slice(&ch.values[i1 * 3..i1 * 3 + 3]);
                        s[ch.node] = a.lerp(b, frac);
                    }
                    ChannelPath::Rotation if ch.values.len() >= (i1 + 1) * 4 => {
                        let a = Quat::from_slice(&ch.values[i0 * 4..i0 * 4 + 4]).normalize();
                        let b = Quat::from_slice(&ch.values[i1 * 4..i1 * 4 + 4]).normalize();
                        r[ch.node] = a.slerp(b, frac);
                    }
                    _ => {}
                }
            }
        }

        // Compute world transforms (parents before children; handle any order defensively)
        let mut world = vec![Mat4::IDENTITY; n];
        let mut done = vec![false; n];
        for i in 0..n {
            resolve_world(i, &self.nodes, &t, &r, &s, &mut world, &mut done);
        }
        let inv_mesh = self.mesh_node.and_then(|m| world.get(m).copied()).map(|m| m.inverse()).unwrap_or(Mat4::IDENTITY);
        out.clear();
        out.reserve(self.joints.len());
        for (j, &ni) in self.joints.iter().enumerate() {
            let jw = world.get(ni).copied().unwrap_or(Mat4::IDENTITY);
            let ibm = self.inverse_bind.get(j).copied().unwrap_or(Mat4::IDENTITY);
            out.push(inv_mesh * jw * ibm);
        }
    }
}

fn resolve_world(i: usize, nodes: &[JointNode], t: &[Vec3], r: &[Quat], s: &[Vec3], world: &mut [Mat4], done: &mut [bool]) {
    if done[i] { return; }
    done[i] = true; // guard against cycles
    let local = Mat4::from_scale_rotation_translation(s[i], r[i], t[i]);
    world[i] = match nodes[i].parent {
        Some(p) if p < nodes.len() && p != i => {
            resolve_world(p, nodes, t, r, s, world, done);
            world[p] * local
        }
        _ => local,
    };
}

fn sample_key(times: &[f32], t: f32, interp: Interp) -> (usize, usize, f32) {
    let last = times.len() - 1;
    if last == 0 || t <= times[0] { return (0, 0, 0.0); }
    if t >= times[last] { return (last, last, 0.0); }
    let i1 = times.partition_point(|&x| x <= t).min(last);
    let i0 = i1.saturating_sub(1);
    if interp == Interp::Step { return (i0, i0, 0.0); }
    let dt = times[i1] - times[i0];
    let f = if dt > 1e-7 { ((t - times[i0]) / dt).clamp(0.0, 1.0) } else { 0.0 };
    (i0, i1, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_skin_ext_round_trips_joints_and_weights() {
        let p = pack_skin_ext([0, 42, 127, 255], [0.25, 0.5, 0.25, 0.0]);
        let j: Vec<u16> = p.iter().map(|v| v.floor() as u16).collect();
        let w: Vec<f32> = p.iter().map(|v| (v - v.floor()) * 2.0).collect();
        assert_eq!(j, vec![0, 42, 127, 255]);
        assert!((w[0] - 0.25).abs() < 1e-4 && (w[1] - 0.5).abs() < 1e-4 && (w[2] - 0.25).abs() < 1e-4 && w[3].abs() < 1e-4);
        // Single joint with weight 1.0 must not overflow into joint + 1
        let p1 = pack_skin_ext([7, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(p1[0].floor() as u16, 7);
        assert!(((p1[0] - p1[0].floor()) * 2.0 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn skin_pose_evaluates_hierarchy_and_slerp() {
        let skin = Skin {
            joints: vec![0, 1],
            inverse_bind: vec![Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0))],
            nodes: vec![
                JointNode::default(),
                JointNode { parent: Some(0), translation: [0.0, 0.0, 1.0], ..Default::default() },
            ],
            mesh_node: None,
        };
        let q90 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let clip = Clip {
            name: "turn".into(),
            duration: 1.0,
            channels: vec![Channel {
                node: 0,
                path: ChannelPath::Rotation,
                interp: Interp::Linear,
                times: vec![0.0, 1.0],
                values: vec![0.0, 0.0, 0.0, 1.0, q90.x, q90.y, q90.z, q90.w],
            }],
        };
        let mut mats = Vec::new();
        skin.pose(Some(&clip), 0.5, false, &mut mats);
        assert_eq!(mats.len(), 2);
        // At t = 0.5, root rotated 45 deg around Z; point (1, 0, 1) skinned by joint 1 moves to (cos45, sin45, 1)
        let p = mats[1].transform_point3(Vec3::new(1.0, 0.0, 1.0));
        let c = std::f32::consts::FRAC_1_SQRT_2;
        assert!((p - Vec3::new(c, c, 1.0)).length() < 1e-4, "got {p}");
    }
}
