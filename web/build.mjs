// Builds pkg/ (trilit_web.js + trilit_web_bg.wasm) for js/3lit.js.
//   node web/build.mjs [--dev]
// Needs: rustup target wasm32-unknown-unknown, wasm-bindgen of the version in Cargo.lock (WASM_BINDGEN = path, else on PATH),
// and clang + llvm-ar for meshoptimizer (LLVM_BIN = folder, else on PATH)
import { execFileSync } from 'node:child_process';
import { readFileSync, statSync } from 'node:fs';
import { delimiter, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url)), ws = dirname(execFileSync('cargo', ['locate-project', '--workspace', '--message-format', 'plain'], { cwd: here, encoding: 'utf8' }).trim());
const dev = process.argv.includes('--dev');
const want = readFileSync(join(ws, 'Cargo.lock'), 'utf8').match(/name = "wasm-bindgen"\r?\nversion = "([^"]+)"/)[1];
const tool = process.env.WASM_BINDGEN || 'wasm-bindgen';
const has = execFileSync(tool, ['--version'], { encoding: 'utf8' }).trim().split(' ')[1];
if (has !== want) { console.error(`wasm-bindgen ${want} is needed, this one is ${has}: cargo install wasm-bindgen-cli --version ${want} --locked`); process.exit(1); }
const target = process.env.CARGO_TARGET_DIR || join(ws, 'target');
const cflags = `-include ${join(here, 'c', 'math_decl.h').replaceAll('\\', '/')}`; // the stripped-down headers of the meshopt crate leave out some float functions
const env = { ...process.env, CARGO_TARGET_DIR: target, CC_wasm32_unknown_unknown: 'clang', CXX_wasm32_unknown_unknown: 'clang++', AR_wasm32_unknown_unknown: 'llvm-ar',
  CARGO_PROFILE_RELEASE_LTO: 'thin', CARGO_PROFILE_RELEASE_CODEGEN_UNITS: '1',
  CFLAGS_wasm32_unknown_unknown: cflags, CXXFLAGS_wasm32_unknown_unknown: cflags };
const pathKey = Object.keys(env).find((k) => k.toUpperCase() === 'PATH');
if (process.env.LLVM_BIN) env[pathKey] = process.env.LLVM_BIN + delimiter + env[pathKey];
execFileSync('cargo', ['build', '-p', 'trilit_web', '--target', 'wasm32-unknown-unknown', ...(dev ? [] : ['--release'])], { cwd: ws, env, stdio: 'inherit' });
const out = join(here, 'pkg');
execFileSync(tool, ['--target', 'web', '--out-dir', out, join(target, 'wasm32-unknown-unknown', dev ? 'debug' : 'release', 'trilit_web.wasm')], { stdio: 'inherit' });
console.log(`pkg/trilit_web_bg.wasm ${(statSync(join(out, 'trilit_web_bg.wasm')).size / 1e6).toFixed(1)} MB`);
