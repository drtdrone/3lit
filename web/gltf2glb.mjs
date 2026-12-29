// Packs a .gltf and the files it names into one .glb, which js/3lit.js can load.
//   node web/gltf2glb.mjs model.gltf [model.glb]
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, extname, join } from 'node:path';
const [src, dst = src?.replace(/\.gltf$/i, '') + '.glb'] = process.argv.slice(2);
if (!src) { console.error('node web/gltf2glb.mjs model.gltf [model.glb]'); process.exit(1); }
const g = JSON.parse(readFileSync(src, 'utf8')), chunks = [], start = [];
let size = 0;
const add = (b) => { const at = size, pad = (4 - (b.length % 4)) % 4; chunks.push(b, Buffer.alloc(pad)); size += b.length + pad; return at; };
const read = (uri) => (uri.startsWith('data:') ? Buffer.from(uri.slice(uri.indexOf(',') + 1), 'base64') : readFileSync(join(dirname(src), decodeURIComponent(uri))));
g.bufferViews ??= [];
for (const b of g.buffers ?? []) start.push(add(read(b.uri)));
for (const v of g.bufferViews) {
  v.byteOffset = (v.byteOffset ?? 0) + start[v.buffer]; v.buffer = 0;
  const m = v.extensions?.EXT_meshopt_compression; if (m) { m.byteOffset = (m.byteOffset ?? 0) + start[m.buffer]; m.buffer = 0; }
}
const types = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp' };
for (const i of g.images ?? []) if (i.uri) {
  const b = read(i.uri); i.mimeType ??= i.uri.startsWith('data:') ? i.uri.slice(5, i.uri.search(/[;,]/)) : types[extname(i.uri).toLowerCase()];
  g.bufferViews.push({ buffer: 0, byteOffset: add(b), byteLength: b.length }); i.bufferView = g.bufferViews.length - 1; delete i.uri;
}
g.buffers = [{ byteLength: size }];
let json = Buffer.from(JSON.stringify(g)); json = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 0x20)]);
const head = Buffer.alloc(20), bin = Buffer.alloc(8);
head.write('glTF', 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + json.length + size, 8); head.writeUInt32LE(json.length, 12); head.write('JSON', 16);
bin.writeUInt32LE(size, 0); bin.write('BIN\0', 4);
writeFileSync(dst, Buffer.concat([head, json, bin, ...chunks]));
console.log(`${dst} ${((28 + json.length + size) / 1e6).toFixed(2)} MB`);
