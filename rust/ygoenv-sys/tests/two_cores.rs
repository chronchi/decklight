//! Both cores in one binary (shared-engine plan step 3, design spike).
//!
//! The test binary statically links the C++ env (`ygoenv-sys` without features). This test also dlopens
//! `build/rust/libygoenv_capi_rs.so` (`cpp/ygoenv` built with `-DYGOENV_RUST=1`, linked against
//! `build/rust/libocgcore_rs.so`, exports only `ygo_*`): one process, one binary, the same first-legal-option game
//! on the C++ core and on tsoj's Rust core. On BestowedDragon vs BestowedDragon2, seed 4242, the cores agree on
//! the first 177 decisions (what Python's `tests/unit/test_two_cores.py` measures with two extension modules).
//!
//! Build the library with `YGO_CORE=rust YGO_CAPI_RS=1 bash scripts/dev/build_ext.sh`, then
//! `cargo test -p ygoenv-sys --features dyn-rust-core -- --nocapture`.
#![cfg(all(feature = "dyn-rust-core", unix))]

use std::collections::BTreeMap;
use std::path::PathBuf;

use decklight_cards::{
    CardData, ScriptRef, default_cdbs, index_scripts, load_cards, parse_ydk, shuffle_main,
};
use ygoenv_sys::rs::{RustCore, core_name};
use ygoenv_sys::{DuelConfig, Engine, Env, MAX_OPTIONS, Obs, STATIC_ABI, TCG_FLAGS};

/// Decisions both cores must share on this deck pair and seed (Python's test_two_cores result).
const N: usize = 177;
const SEED: u64 = 4242;
const MAX_STEPS: usize = 5000;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fill_engine(e: &mut Engine, cards: &BTreeMap<u32, CardData>, scripts: &BTreeMap<String, ScriptRef>) {
    for cd in cards.values() {
        e.add_card(cd);
    }
    for (name, source) in scripts {
        match source {
            ScriptRef::File(p) => e.set_script(name, &p.to_string_lossy()),
            ScriptRef::Packed { pack, offset, len } => {
                e.set_script_range(name, &pack.to_string_lossy(), *offset, *len)
            }
        }
    }
    e.finalize();
}

fn config(main0: &[u32], extra0: &[u32], main1: &[u32], extra1: &[u32]) -> DuelConfig {
    let (mut m0, mut m1) = (main0.to_vec(), main1.to_vec());
    shuffle_main(&mut m0, SEED, 0);
    shuffle_main(&mut m1, SEED, 1);
    DuelConfig {
        main0: m0,
        extra0: extra0.to_vec(),
        main1: m1,
        extra1: extra1.to_vec(),
        seed: SEED,
        flags: TCG_FLAGS,
        lp: 8000,
        hand: 5,
        draw: 1,
        seed_state: None,
        team_order: [0, 1],
        edopro_add: false,
    }
}

/// The observation as bytes (the whole `Obs`, `repr(C)` over tight i32/u8 arrays).
fn obs_bytes(o: &Obs) -> &[u8] {
    // SAFETY: Obs has no padding, so its value is exactly size_of::<Obs>() initialised bytes.
    unsafe { std::slice::from_raw_parts(o as *const Obs as *const u8, std::mem::size_of::<Obs>()) }
}

/// First-legal-option game to the end; one observation snapshot per decision.
fn play(env: &mut Env<'_>, obs: &mut Obs) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    assert!(env.reset(obs).expect("reset failed"), "the duel offered no decision");
    for _ in 0..MAX_STEPS {
        out.push(obs_bytes(obs).to_vec());
        let idx = (0..MAX_OPTIONS)
            .find(|&i| obs.action_mask[i] != 0)
            .expect("a decision with no legal option");
        if !env.step(idx as i32, obs).expect("step failed") {
            return out;
        }
    }
    panic!("the game did not finish in {MAX_STEPS} decisions");
}

#[test]
fn two_cores_in_one_binary() {
    let root = repo_root();
    let cards = load_cards(&default_cdbs(&root.join("third_party/BabelCDB"), &[])).expect("load cards");
    let scripts = index_scripts(&root.join("third_party/CardScripts"), &[]).expect("index scripts");
    assert!(!cards.is_empty(), "no cards loaded (git submodules?)");
    assert!(!scripts.is_empty(), "no card scripts indexed (git submodules?)");

    let read_deck = |name: &str| {
        let path = root.join("decks/gauntlet").join(name);
        parse_ydk(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    };
    let (d0, d1) = (read_deck("BestowedDragon.ydk"), read_deck("BestowedDragon2.ydk"));
    let cfg = config(&d0.main, &d0.extra, &d1.main, &d1.extra);

    // The statically linked C++ core (what the phone app and every default build uses).
    let mut cpp_engine = Engine::new();
    fill_engine(&mut cpp_engine, &cards, &scripts);
    let mut cpp_env = Env::new(&cpp_engine, &cfg, true).expect("C++ env");
    let mut obs_a = Obs::zeroed();
    let a = play(&mut cpp_env, &mut obs_a);

    // The dlopened Rust core, in the same process and binary.
    let rust = RustCore::open_default().expect(
        "libygoenv_capi_rs.so: build it with `YGO_CORE=rust YGO_CAPI_RS=1 bash scripts/dev/build_ext.sh` \
         (or point YGO_CAPI_RS at it)",
    );
    assert_eq!(core_name(&STATIC_ABI), "cpp", "the statically linked env must drive the C++ core");
    assert_eq!(
        core_name(rust.abi()),
        "rust",
        "the dlopened env must report YGOENV_RUST, not the C++ core"
    );

    let mut rs_engine = rust.engine();
    fill_engine(&mut rs_engine, &cards, &scripts);
    let mut rs_env = Env::new(&rs_engine, &cfg, true).expect("Rust env");
    let mut obs_b = Obs::zeroed();
    let b = play(&mut rs_env, &mut obs_b);

    assert!(
        a.len() >= N && b.len() >= N,
        "only {} / {} decisions (need {N} to compare)",
        a.len(),
        b.len()
    );
    for i in 0..N {
        assert!(
            a[i] == b[i],
            "decision {i}: the C++ core and the Rust core disagree (obs bytes differ)"
        );
    }

    // Both libraries are mapped and the C++ core was never loaded a second time as a shared object.
    let maps = std::fs::read_to_string("/proc/self/maps").expect("/proc/self/maps");
    let mapped = |suffix: &str| {
        maps.lines().any(|l| l.split_whitespace().last().is_some_and(|p| p.ends_with(suffix)))
    };
    assert!(mapped("libocgcore_rs.so"), "libocgcore_rs.so is not mapped");
    assert!(mapped("libygoenv_capi_rs.so"), "libygoenv_capi_rs.so is not mapped");
    assert!(!mapped("/libocgcore.so"), "a second (C++) core library must not be loaded");

    println!(
        "two_cores: {N} decisions compared (C++ {}/{} steps, Rust {}/{} steps), winners cpp={} rust={}",
        a.len(),
        cpp_env.decisions(),
        b.len(),
        rs_env.decisions(),
        cpp_env.winner(),
        rs_env.winner()
    );
}
