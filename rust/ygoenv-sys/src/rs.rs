//! `dyn-rust-core`: drive tsoj's Rust core from the same binary as the statically linked C++ env.
//!
//! `libygoenv_capi_rs.so` (`cpp/ygoenv/meson.build`, built with `-DYGOENV_RUST=1` and linked against
//! `build/rust/libocgcore_rs.so`, `scripts/dev/build_ext.sh YGO_CAPI_RS=1`) exports only the `ygo_*` C ABI. Opening it
//! here gives a second [`Abi`] (the same function list as [`crate::STATIC_ABI`]), so [`Engine`]/[`Env`] run on the
//! Rust core while the static ones keep running on the C++ core.
use std::ffi::CStr;
use std::path::{Path, PathBuf};

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

use crate::{Abi, Engine, check_layout_abi};

/// A dlopened Rust-core env library; its [`Abi`] outlives it (`'static`, leaked on purpose: one per process).
pub struct RustCore {
    _lib: Library,
    abi: &'static Abi,
}

impl RustCore {
    /// `$YGO_CAPI_RS`, else `<exe dir>/lib/libygoenv_capi_rs.so`, else `build/rust/libygoenv_capi_rs.so` under the
    /// working directory or an ancestor. No compile-time path: a shipped binary must not bake the builder's checkout
    /// (plan §1.4, §4.6); a desktop install ships the library in the app's directory and sets `YGO_CAPI_RS` for it.
    pub fn open_default() -> Result<RustCore, String> {
        let path = match std::env::var_os("YGO_CAPI_RS") {
            Some(p) => PathBuf::from(p),
            None => default_candidates()
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    "dyn-rust-core: no libygoenv_capi_rs.so (set YGO_CAPI_RS to its path; also tried \
                     <exe dir>/lib/libygoenv_capi_rs.so and build/rust/libygoenv_capi_rs.so)"
                        .to_string()
                })?,
        };
        RustCore::open(&path)
    }

    /// dlopen `path` with `RTLD_NOW | RTLD_LOCAL` and resolve the whole C ABI; fails loudly (path, symbol) and
    /// refuses a library whose env does not report the Rust core.
    pub fn open(path: &Path) -> Result<RustCore, String> {
        // SAFETY: dlopen runs the library's initialisers; this is the .so built from this repo by build_ext.sh.
        let lib = unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map_err(|e| {
            format!("dyn-rust-core: dlopen {}: {e} (set YGO_CAPI_RS to the library path)", path.display())
        })?;
        // SAFETY: every symbol is resolved and typed by the one signature list in src/lib.rs.
        let abi = unsafe { Abi::from_library(&lib) }
            .map_err(|e| format!("dyn-rust-core: {}: {e}", path.display()))?;
        check_layout_abi(&abi).map_err(|e| format!("dyn-rust-core: {}: {e}", path.display()))?;
        let name = core_name(&abi);
        if name != "rust" {
            return Err(format!(
                "dyn-rust-core: {} drives the {name:?} core, not the Rust one (build it with YGO_CORE=rust YGO_CAPI_RS=1)",
                path.display()
            ));
        }
        Ok(RustCore { _lib: lib, abi: Box::leak(Box::new(abi)) })
    }

    pub fn abi(&self) -> &'static Abi {
        self.abi
    }

    /// An engine on the Rust core (same wrapper, same API as [`Engine::new`]).
    pub fn engine(&self) -> Engine {
        Engine::with_abi(self.abi)
    }
}

/// The default search order for `open_default`: the library shipped in `<exe dir>/lib/` (a server tarball's
/// `bin/` + `lib/` layout), then the checkout's `build/rust/` under the working directory or one of its ancestors
/// (cargo runs a test with the crate directory as cwd).
fn default_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("lib/libygoenv_capi_rs.so"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        for dir in cwd.ancestors() {
            out.push(dir.join("build/rust/libygoenv_capi_rs.so"));
        }
    }
    out
}

/// `ygo_core_name()`: which core a library's env drives ("rust" or "cpp").
pub fn core_name(abi: &Abi) -> String {
    // SAFETY: ygo_core_name returns a static NUL-terminated string.
    let p = unsafe { (abi.ygo_core_name)() };
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}
