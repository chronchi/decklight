//! A `/2` pack built by `scripts/app/build_card_pack.py` verifies in the Rust loader.
//!
//! The fixture pack is built from the shipped prior and a single card:
//!
//! ```text
//! uv run python scripts/app/build_card_pack.py --codes 89631139 --no-emb \
//!     --prior-dir data/cache/wsp_prior/public --id t3-pack --out /tmp/opencode/t3/pack.zip
//! DECKLIGHT_T3_PACK=/tmp/opencode/t3/pack.zip cargo test -p decklight-cards --test pack_prior
//! ```
//!
//! Without `DECKLIGHT_T3_PACK` the test skips (the public gate has no `data/`): the unit tests in `pack.rs` cover
//! the same `/2` rules on a synthetic prior, and this one checks the two implementations' hashes agree on the real
//! 500-list unit.

use std::fs;
use std::path::Path;

use decklight_cards::pack::PackStore;

#[test]
fn the_built_pack_with_the_shipped_prior_verifies() {
    let Ok(path) = std::env::var("DECKLIGHT_T3_PACK") else {
        eprintln!("pack_prior: DECKLIGHT_T3_PACK unset; skipping (unit tests cover the /2 rules)");
        return;
    };
    let path = Path::new(&path);
    let root = std::env::temp_dir().join(format!("dlpack-t3-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let store = PackStore::new(root.join("packs"));
    let r = store.install_zip(path, None).expect("a built /2 pack must verify");
    let decks = r.manifest.as_ref().and_then(|m| m.decks.clone()).expect("a /2 pack carries its prior");
    assert!(decks.files >= 504, "the shipped prior is 504 files, got {}", decks.files);
    let dir = r.dir.expect("an installed pack has a directory");
    assert!(dir.join("decks/prior/catalog.shipped.json").is_file());
    let ydk = fs::read_dir(dir.join("decks/prior"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("ydk"))
        .count();
    assert_eq!(ydk, 500, "the public unit holds 500 lists");
    let _ = fs::remove_dir_all(&root);
}
