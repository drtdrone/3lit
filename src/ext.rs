//! Shader extension: the caller adds its own materials in WGSL. The extension is appended after the renderer shader and compiled as one module; it must define the five functions below (if there is no extension, DEFAULT_HOOKS is used).
//!
//! ```wgsl
//! fn ext_vs(v: VIn, o: ptr<function, VOut>)                                        // change vertex outputs (material mode 6 and up)
//! fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool            // shade the whole material (true = out is used)
//! fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32>                            // paint onto the diffuse color of the outdoor ground material (p = world x, y)
//! fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool // change diffuse color and alpha before lighting (false = transparent)
//! fn ext_bare(p: vec2<f32>, fw: f32) -> f32                                         // 1 where grass does not grow (fw = pixel footprint in m)
//! fn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32>                       // optional: ground paint seen in reflections (default: d unchanged)
//!
//! Extensions may call the renderer's `refl_ground(p, R, rough, sky)` (ground plane, `Renderer::set_reflections`) and
//! `probe_refl(p, R, rough, other)` (box-projected probes, `Renderer::set_probes`), e.g. `probe_refl(p, R, r, refl_ground(p, R, r, sky))`.
//! `pane_normal(n, p, size, tilt, bow)` gives curtain-wall panes their own small tilt and bow (as `scene::Panes`); call it on the
//! normal before `reflect`.
//! ```
//!
//! - Material modes 0-5 belong to the renderer (default, tree leaves, tree bark, heightmap terrain, tree impostor, water). Extensions use 6 and up and branch with `mmode()`.
//! - Available: material values `mat.ext[0..22]` (`Material::ext`), vertex values `v.ext` (`Vertex::ext`), frame values and the sun/fog functions (`fr`, `sunlit`, `fog_mix`; `sunlit` includes the dynamic lights, `dyn_lights(n, p)` gives them alone). Frame bindings 20-25 are reserved (20 = spot shadow camera, 21-22 = clustered light tables, 23 = skeletal skinning joint matrices, 24-25 = procedural sky IBL cubemap and BRDF LUT).
//! - Declare extension resources as `@group(0) @binding(EXT_BINDING0 + k)` (11, 12, ..., up to 19) and list them in the same order in `ShaderExt::bindings`. They are visible only in the fragment shader. Per-scene values come from `Scene::ext` (zero-filled if absent); uniforms can be changed while running with `Renderer::update_ext`.
//! - `ext_ground_refl` is optional (a pass-through is added when the extension does not define it). `refl_ground` is inlined into every
//!   standard (Mode 0) pipeline and every caller of it, so keep it cheap: a flat tint or a coarse lookup, not the full `ext_ground`
//!   painting. Large ground painting inlined at several call sites overflows the DX12 (FXC) shader compiler's stack.
//! - Do not use `discard` in opaque materials (return false from ext_surface and draw as a blended material).

/// Layout of one extension resource (group 0, order = binding number starting at `EXT_BINDING0`). Textures are 2D
#[derive(Clone, Debug)]
pub enum ExtBinding { Uniform { size: u64 }, Texture { filterable: bool } }

/// Extension resource value supplied per scene
#[derive(Clone, Debug)]
pub enum ExtData { Uniform(Vec<u8>), Texture { w: u32, h: u32, format: wgpu::TextureFormat, data: Vec<u8> } }

/// Extension: name, WGSL source (the five functions plus any other functions and resource declarations), resource layout, blend modes
#[derive(Clone, Debug)]
pub struct ShaderExt { pub name: String, pub wgsl: String, pub bindings: Vec<ExtBinding>, /** Material modes drawn in the blend pass (same as Material::blend; they still cast shadows) */ pub blend_modes: Vec<u8> }

/// First binding number of extension resources (group 0; lower numbers belong to the renderer)
pub const EXT_BINDING0: u32 = 11;

/// The five functions used when there is no extension
pub const DEFAULT_HOOKS: &str = r#"
fn ext_vs(v: VIn, o: ptr<function, VOut>) {}
fn ext_shade(i: VOut, ff: bool, out: ptr<function, vec4<f32>>) -> bool { return false; }
fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }
fn ext_surface(i: VOut, d: ptr<function, vec3<f32>>, a: ptr<function, f32>) -> bool { return true; }
fn ext_bare(p: vec2<f32>, fw: f32) -> f32 { return 0.0; }
"#;

/// Pass-through for the optional `ext_ground_refl` hook
const GROUND_REFL_DEFAULT: &str = "fn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }";

/// True when the WGSL source defines function `name` (a `fn name(` at the start of a line, comments ignored)
fn has_fn(src: &str, name: &str) -> bool {
    src.lines().any(|l| l.trim_start().strip_prefix("fn ").and_then(|r| r.trim_start().strip_prefix(name)).is_some_and(|r| r.trim_start().starts_with('(')))
}

/// Renderer shader + extension (DEFAULT_HOOKS if none).
/// Strips legacy duplicate `@group(2)` declarations for `t_scene` / `t_sdepth` now built into `shader.wgsl`.
pub(crate) fn source(ext: Option<&ShaderExt>) -> String {
    let tail = match ext {
        Some(e) => e.wgsl.lines().filter(|l| {
            let t = l.trim();
            !(t.starts_with("@group(2)") && (t.contains("var t_scene:") || t.contains("var t_sdepth:")))
        }).collect::<Vec<_>>().join("\n"),
        None => DEFAULT_HOOKS.to_string(),
    };
    let refl = if has_fn(&tail, "ext_ground_refl") { "" } else { GROUND_REFL_DEFAULT };
    format!("{}\n{}\n{}", include_str!("shader.wgsl"), tail, refl)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optional_ground_refl_hook() {
        assert!(has_fn("fn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }", "ext_ground_refl"));
        assert!(has_fn("  fn  ext_ground_refl (p: vec2<f32>, d: vec3<f32>) -> vec3<f32> {", "ext_ground_refl"));
        assert!(!has_fn("// fn ext_ground_refl(p: vec2<f32>)", "ext_ground_refl"));
        assert!(!has_fn("fn ext_ground_refl2(p: vec2<f32>)", "ext_ground_refl"));
        assert!(!has_fn("fn ext_ground(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> { return d; }", "ext_ground_refl"));
        // exactly one definition either way
        let none = source(None);
        assert_eq!(none.matches("fn ext_ground_refl(").count(), 1);
        let own = ShaderExt { name: "t".into(), wgsl: format!("{DEFAULT_HOOKS}\nfn ext_ground_refl(p: vec2<f32>, d: vec3<f32>) -> vec3<f32> {{ return d * 0.5; }}"), bindings: Vec::new(), blend_modes: Vec::new() };
        assert_eq!(source(Some(&own)).matches("fn ext_ground_refl(").count(), 1);
    }
}
