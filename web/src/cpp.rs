//! `operator new` and `operator delete` for meshoptimizer: wasm32-unknown-unknown has no C++ library. Rust's allocator wants the size back
//! when freeing, so it stands in front of each block
use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
const HEAD: usize = 16;
fn layout(n: usize) -> Layout { Layout::from_size_align(n.checked_add(HEAD).expect("size"), HEAD).expect("size") }

#[no_mangle]
unsafe extern "C" fn _Znwm(n: usize) -> *mut u8 {
    let l = layout(n);
    let p = alloc(l);
    if p.is_null() { handle_alloc_error(l); }
    (p as *mut usize).write(n);
    p.add(HEAD)
}
#[no_mangle]
unsafe extern "C" fn _ZdlPv(p: *mut u8) {
    if p.is_null() { return; }
    let b = p.sub(HEAD);
    dealloc(b, layout((b as *const usize).read()));
}

// Arrays, and the forms of `delete` that are told the size (clang uses them by default since version 19)
#[no_mangle]
unsafe extern "C" fn _Znam(n: usize) -> *mut u8 { _Znwm(n) }
#[no_mangle]
unsafe extern "C" fn _ZdaPv(p: *mut u8) { _ZdlPv(p) }
#[no_mangle]
unsafe extern "C" fn _ZdlPvm(p: *mut u8, _: usize) { _ZdlPv(p) }
#[no_mangle]
unsafe extern "C" fn _ZdaPvm(p: *mut u8, _: usize) { _ZdlPv(p) }
