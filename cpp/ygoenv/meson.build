# Python extension decklight/_ygoenv, linked against the core built by scripts/build_core.sh.
# With -Dcore=rust: decklight/_ygoenv_rs against the Rust shim (scripts/dev/build_rust_core.sh).
project('ygoenv', 'cpp', default_options : ['cpp_std=c++20', 'buildtype=release', 'b_ndebug=true', 'warning_level=2'])

core_src = meson.project_source_root() / '../../third_party/ygopro-core'
core_build = meson.project_source_root() / '../../build/core'
cc = meson.get_compiler('cpp')
# -Dcapi_only: only the plain Rust-core env library (`libygoenv_capi_rs.so`) the Rust bot dlopens, no Python
# extension. That is the Android cross build (scripts/app/build_android_belief.sh): the target has no Python
# and no core built by build_core.sh.
capi_only = get_option('capi_only')

core_opt = get_option('core')
if get_option('belief') and core_opt != 'rust'
  error('the belief feature needs the Rust core (-Dcore=rust): its reconstruction links the Rust duel types')
endif
if capi_only and core_opt != 'rust'
  error('capi_only builds the Rust-core env library (the C++ core is statically linked by ygoenv-sys): pass -Dcore=rust')
endif
if not capi_only
  py = import('python').find_installation(pure : false)
  # The core's Lua (built as C++), to precompile scripts into bytecode the core can load.
  lua = cc.find_library('lua', dirs : [core_build / 'lua'], static : true)
  pybind11_inc = run_command(py, '-c', 'import pybind11; print(pybind11.get_include())', check : true).stdout().strip()
else
  # The env precompiles scripts with the core's own Lua (engine.cpp `compile_lua`), so a cross build needs
  # liblua for the target. Build it here exactly as third_party/ygopro-core/lua/meson.build does: C++, with
  # luaconf-customize.h prefixed to every source (the bytecode format must match the core's).
  cat = find_program('cat')
  lua_gen = generator(cat,
    output : '@BASENAME@.cpp',
    arguments : [core_src + '/lua/luaconf-customize.h', '@INPUT@'],
    capture : true,
  )
  lua_sources = []
  foreach name : [
    'lapi', 'lauxlib', 'lbaselib', 'lcode', 'lctype', 'ldebug', 'ldo', 'ldump', 'lfunc', 'lgc', 'liolib',
    'llex', 'lmathlib', 'lmem', 'lobject', 'lopcodes', 'lparser', 'lstate', 'lstring', 'lstrlib', 'ltable',
    'ltablib', 'ltm', 'lundump', 'lvm', 'lzio',
  ]
    lua_sources += '../../third_party/ygopro-core/lua/src/' + name + '.c'
  endforeach
  lua = static_library('lua',
    lua_gen.process(lua_sources),
    include_directories : ['../../third_party/ygopro-core/lua/src'],
    cpp_args : ['-w'],
    override_options : ['warning_level=0'],
  )
endif
if core_opt == 'rust'
  # -Docgcore_dir: where libocgcore_rs.so is (default build/rust). The Android cross build points it at the
  # library it built for the phone (build/android/rust), never at the laptop's.
  ocgcore_dir = get_option('ocgcore_dir')
  rs_build = ocgcore_dir != '' ? ocgcore_dir : (meson.project_source_root() / '../../build/rust')
  ocgcore = cc.find_library('ocgcore_rs', dirs : [rs_build])
  module_name = '_ygoenv_rs'
  core_rpath = rs_build
  core_args = ['-DYGOENV_RUST=1', '-DYGOENV_MODULE=_ygoenv_rs']
  if get_option('belief')
    core_args += ['-DYGOENV_BELIEF=1']
  endif
else
  ocgcore = cc.find_library('ocgcore', dirs : [core_build])
  module_name = '_ygoenv'
  core_rpath = core_build
  core_args = []
endif

if not capi_only
  py.extension_module(module_name,
    ['engine.cpp', 'decision.cpp', 'env.cpp', 'vecenv.cpp', 'bindings.cpp'],
    cpp_args : ['-isystem', core_src, '-isystem', core_src / 'lua/src', '-isystem', pybind11_inc] + core_args,  # both live inside the source tree
    dependencies : [ocgcore, lua, py.dependency(), dependency('threads')],
    install_rpath : core_rpath,
    build_rpath : core_rpath,
  )
endif

# The same env + C ABI (capi.cpp) as a plain shared library over the Rust core, for the Rust bot to dlopen
# (shared-engine plan step 3): only ygo_* is exported (capi_rs/exports.map) and -Bsymbolic binds its own
# references inside it, so it can live next to a statically linked C++ core in one process. scripts/dev/build_ext.sh
# copies it to build/rust/libygoenv_capi_rs.so when YGO_CAPI_RS=1.
if core_opt == 'rust'
  # The env links the same Lua as the core (engine.cpp precompiles scripts before the core sees them). A capi
  # build's Lua is the static_library built above (link_with); the desktop's is an external library.
  capi_deps = [dependency('threads')]
  capi_link = []
  capi_link_args = ['-Wl,-Bsymbolic', '-Wl,--version-script=' + (meson.current_source_dir() / 'capi_rs/exports.map')]
  if capi_only
    # Link the core by soname from its directory. A find_library dependency makes meson pass the library's
    # absolute path and add an absolute -rpath; Android finds it next to this library in the app's lib dir.
    capi_link_args += ['-L' + rs_build, '-locgcore_rs']
    if not meson.is_cross_build()
      # Host: the gate and the desktop install read DT_RUNPATH (plan §1.6), not the legacy DT_RPATH.
      capi_link_args += ['-Wl,--enable-new-dtags']
    endif
    capi_link += lua
  else
    capi_deps += [ocgcore, lua]
  endif
  # The C ABI library is loaded from a lib/ directory that holds the core too (the APK's native libs, the desktop
  # install, the server tarball's lib/): $ORIGIN resolves the bare-soname NEEDED without LD_LIBRARY_PATH. No absolute
  # path and no /build (plan §1.6). A non-capi build is a development artifact and keeps the checkout's core path.
  capi_rpath = capi_only ? '$ORIGIN' : core_rpath
  shared_library('ygoenv_capi_rs',
    ['engine.cpp', 'decision.cpp', 'env.cpp', 'vecenv.cpp', 'capi.cpp'],
    cpp_args : ['-isystem', core_src, '-isystem', core_src / 'lua/src', '-DYGOENV_RUST=1'],
    link_args : capi_link_args,
    dependencies : capi_deps,
    link_with : capi_link,
    install_rpath : capi_rpath,
    build_rpath : capi_rpath,
  )
endif
