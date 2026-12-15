//! Axis conventions. trilit works in ENU: x east, y north, z up, metres, right-handed.
//!
//! Assets from Y-up tools (glTF, most game engines, Three.js) convert with the same rotation Blender uses
//! on glTF import: +90° about x, so (x, y, z) Y-up becomes (x, −z, y) ENU. A Y-up asset whose front faces +z
//! then faces south (−y); add a yaw of your own if you want it facing elsewhere.

use glam::{Mat4, Vec3, Vec4};

/// Y-up (x right, y up, z toward the viewer) to ENU. Apply to vertex positions and normals, or to a world transform
pub const Y_UP_TO_ENU: Mat4 = Mat4::from_cols(Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::new(0.0, 0.0, 1.0, 0.0), Vec4::new(0.0, -1.0, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, 1.0));
/// ENU to Y-up (the inverse of [`Y_UP_TO_ENU`])
pub const ENU_TO_Y_UP: Mat4 = Mat4::from_cols(Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::new(0.0, 0.0, -1.0, 0.0), Vec4::new(0.0, 1.0, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, 1.0));

/// A Y-up point or direction in ENU
pub fn y_up_to_enu(v: Vec3) -> Vec3 { Vec3::new(v.x, -v.z, v.y) }
/// An ENU point or direction in Y-up
pub fn enu_to_y_up(v: Vec3) -> Vec3 { Vec3::new(v.x, v.z, -v.y) }

/// A Y-up object transform (model to Y-up world) as an ENU transform for meshes whose vertices are still Y-up:
/// converts the world side only, so the mesh data can be used as it is
pub fn y_up_world(m: Mat4) -> Mat4 { Y_UP_TO_ENU * m }

/// A Y-up object transform as an ENU transform for meshes whose vertices were already converted with [`y_up_to_enu`]
pub fn y_up_transform(m: Mat4) -> Mat4 { Y_UP_TO_ENU * m * ENU_TO_Y_UP }

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: Vec3, b: Vec3) -> bool { (a - b).length() < 1e-6 }

    #[test]
    fn up_is_up_and_rotation_is_proper() {
        assert!(near(y_up_to_enu(Vec3::Y), Vec3::Z));
        assert!(near(y_up_to_enu(Vec3::Z), -Vec3::Y));
        assert!(near(Y_UP_TO_ENU.transform_vector3(Vec3::Y), Vec3::Z));
        assert!((Y_UP_TO_ENU.determinant() - 1.0).abs() < 1e-6, "must not mirror (keeps triangle winding)");
        assert!(near((Y_UP_TO_ENU * ENU_TO_Y_UP).transform_point3(Vec3::new(1.0, 2.0, 3.0)), Vec3::new(1.0, 2.0, 3.0)));
        let p = Vec3::new(3.0, -4.0, 5.0);
        assert!(near(enu_to_y_up(y_up_to_enu(p)), p));
    }

    #[test]
    fn both_transform_forms_agree() {
        // An object 10 m in front (+z) and 2 m up in a Y-up world, turned 90° about its up axis
        let m = Mat4::from_rotation_translation(glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), Vec3::new(0.0, 2.0, 10.0));
        let local = Vec3::new(1.0, 0.5, 0.0);
        let a = y_up_world(m).transform_point3(local);
        let b = y_up_transform(m).transform_point3(y_up_to_enu(local));
        assert!(near(a, b));
        assert!(near(a, y_up_to_enu(m.transform_point3(local))));
        assert!(near(y_up_world(m).transform_point3(Vec3::ZERO), Vec3::new(0.0, -10.0, 2.0)));
    }
}
