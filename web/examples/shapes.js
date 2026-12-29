// Small shapes for the examples: { positions, normals, uvs, indices } as Renderer.addMesh takes them
export function box(w = 1, h = 1, d = 1) {
  const s = { positions: [], normals: [], uvs: [], indices: [] }, size = [w, h, d];
  for (const [n, a, b] of [[[1, 0, 0], [0, 0, -1], [0, 1, 0]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]]) {
    const o = s.positions.length / 3;
    for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { for (let k = 0; k < 3; k++) s.positions.push((n[k] + a[k] * u + b[k] * v) / 2 * size[k]); s.normals.push(...n); s.uvs.push((u + 1) / 2, (1 - v) / 2); }
    s.indices.push(o, o + 1, o + 2, o, o + 2, o + 3); // counterclockwise seen from outside
  }
  return s;
}
export function sphere(r = 0.5, across = 48, down = 24) {
  const s = { positions: [], normals: [], uvs: [], indices: [] };
  for (let j = 0; j <= down; j++) for (let i = 0; i <= across; i++) {
    const a = i / across * 2 * Math.PI, b = j / down * Math.PI, n = [Math.sin(b) * Math.cos(a), Math.cos(b), -Math.sin(b) * Math.sin(a)];
    s.normals.push(...n); s.positions.push(n[0] * r, n[1] * r, n[2] * r); s.uvs.push(i / across, j / down);
  }
  for (let j = 0; j < down; j++) for (let i = 0; i < across; i++) { const p = j * (across + 1) + i, q = p + across + 1; s.indices.push(p, q, q + 1, p, q + 1, p + 1); }
  return s;
}
/** Matrix that only moves, column by column */
export const at = (x, y, z) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
