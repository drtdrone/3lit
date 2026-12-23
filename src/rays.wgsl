@group(0) @binding(35) var sun_tlas: acceleration_structure;
// Is anything of the traced parts between p and the sun? The start is lifted off the surface by a little more than the drawn mesh may lie
// under the traced one (far meshes are simplified to within a share of a pixel, the traced ones are not)
fn sun_ray(p: vec3<f32>, n: vec3<f32>) -> f32 {
  let lift = 0.002 + fr.rays.y * distance(p, fr.cam.xyz);
  var rq: ray_query;
  // 5 = every surface is opaque, stop at the first hit
  rayQueryInitialize(&rq, sun_tlas, RayDesc(5u, 0xffu, lift, fr.rays.z, p + n * lift, fr.sun_dir.xyz));
  rayQueryProceed(&rq);
  return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
}
