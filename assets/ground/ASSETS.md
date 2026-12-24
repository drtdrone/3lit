# Ground textures

Sixteen seamless ground, rock and coral surfaces, 1024 × 1024 (the three coral skins 512 × 512), made for `3lit` by script:
grass blades, leaves, twigs and stones laid out as real shapes and seen from above, the rest computed from height fields. No outside images or scans are in them.
Licensed like the rest of the repository (MIT OR Apache-2.0).

- `<name>_diff.jpg`: base colour, sRGB, with a little occlusion in it. Large blotches are left out so that repeats show less.
- `<name>_nor_gl.jpg`: tangent-space normal map, linear, OpenGL +Y (`Material::normal_map`, or `normalTexture` in glTF).

| Name | Surface | One tile covers | Roughness to start from |
| --- | --- | --- | --- |
| `turf` | Short grass with clover | 2.0 m | 0.95 |
| `litter` | Forest floor: leaves and twigs | 2.4 m | 0.9 |
| `dirt` | Bare soil with small stones | 2.4 m | 0.95 |
| `rock` | Weathered rock, cracks, lichen | 4.0 m | 0.85 |
| `gravel` | Rounded gravel | 2.0 m | 0.85 |
| `asphalt` | Road surface | 1.6 m | 0.85 |
| `concrete` | Broom-finished concrete | 2.4 m | 0.8 |
| `mud` | Tidal mud: runnels, crab holes | 3.0 m | 0.35 (wet) |
| `sandflat` | Rippled sand flat | 3.0 m | 0.6 (damp) |
| `coralline` | Reef rock under crusts of coralline algae | 1.6 m | 0.8 |
| `rubble` | Coral rubble bound by coralline algae | 1.6 m | 0.8 |
| `coral_rock` | Reef limestone with borings | 1.2 m | 0.85 |
| `coral_cups` | Skin of a branching stony coral (cups) | 0.04 m | 0.7 |
| `coral_fine` | Skin of a stony coral with small cups | 0.03 m | 0.7 |
| `coral_soft` | Skin of a soft coral | 0.024 m | 0.6 |
| `stone` | Grain of a boulder's face | 1.6 m | 0.8 |

The three coral skins are at the scale of single polyps: use them on models of corals, not on the sea floor.

Dry beach sand needs no texture: `Material::sand` draws it. See `examples/ground_textures.rs`.
