//! A `.yrpX` imported by our engine becomes a complete v2 record: `import_yrpx` builds the base document
//! (`source: "yrpx"`, kind `full`, `game` = sha256 of the replay file, the honest `end`), `complete_v2` adds the
//! decision table and the §5 gate passes. `bot-001.yrpx` is a seeded bot game on our EDOPro host whose Python-built
//! record is `tests/fixtures/records2/bot-yrpx-001.json.gz`: the stored `table`, `end` and `game` must match; the
//! Multirole file imports, completes and replays. A replay our engine cannot reproduce is refused with a reason and an
//! action, never guessed. (The people-game replays are checked in the internal fixture set.)

use std::path::{Path, PathBuf};

use decklight_analysis::complete_v2;
use decklight_analysis::table::Ctx;
use decklight_edopro::yrp;
use decklight_record::load_gz;
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn import(ctx: &Ctx, root: &Path, file: &Path) -> Result<Value, Vec<String>> {
    let data = std::fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let seats = Some(vec![
        json!({"type": "human", "client": "decklight"}),
        json!({"type": "remote", "client": "unknown"}),
    ]);
    yrp::import_yrpx(&data, &ctx.engine, root, None, "decklight-import/2", seats, None)
}

/// Import, complete, validate and compare one replay with its stored v2 fixture; the problems when it cannot
/// be imported (fail loud: the caller prints every one).
fn compare(ctx: &Ctx, root: &Path, file: &Path, fixture: &Path) -> Result<usize, Vec<String>> {
    let mut rec = import(ctx, root, file)?;
    complete_v2(&mut rec, ctx).map_err(|e| vec![format!("{}: {e}", file.display())])?;
    decklight_analysis::validate(&rec).map_err(|e| vec![format!("{}: {e}", file.display())])?;
    let mut problems = Vec::new();
    if rec["source"] != "yrpx" {
        problems.push(format!("{}: source is {}", file.display(), rec["source"]));
    }
    if rec["kind"] != "full" {
        problems.push(format!("{}: kind is {}", file.display(), rec["kind"]));
    }
    let want = load_gz(fixture).map_err(|e| vec![format!("{}: {e}", fixture.display())])?;
    let mut n = 0;
    for field in ["table", "end", "game"] {
        n += 1;
        if rec[field] != want[field] {
            problems.push(format!(
                "{}: {field} differs\n  imported {}\n  fixture  {}",
                file.display(),
                rec[field],
                want[field]
            ));
        }
    }
    if problems.is_empty() { Ok(n) } else { Err(problems) }
}

#[test]
fn imported_yrpx_records_are_complete_v2_and_match_the_fixtures() {
    let root = repo_root();
    let ctx = Ctx::load(&root).expect("load cards/engine");
    let fixtures = root.join("tests/fixtures/yrpx");
    let records = root.join("tests/fixtures/records2");

    // A bot game over the EDOPro protocol with its Python-built v2 record (scripts/data/build_fixtures.py).
    let cases = [("bot-001.yrpx", "bot-yrpx-001.json.gz")];
    let mut comparisons = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (file, fixture) in cases {
        match compare(&ctx, &root, &fixtures.join(file), &records.join(fixture)) {
            Ok(n) => comparisons += n,
            Err(p) => failures.extend(p),
        }
    }

    // The Multirole file has no stored v2 fixture; it must import, complete, validate and replay identically.
    let mut multi = import(&ctx, &root, &fixtures.join("multirole-order10.yrpx"))
        .unwrap_or_else(|p| panic!("multirole-order10: cannot import: {p:?}"));
    complete_v2(&mut multi, &ctx).expect("multirole-order10: complete_v2");
    decklight_analysis::validate(&multi).expect("multirole-order10: validate");
    let problems = decklight_edopro::record::check_record(&ctx.engine, &multi);
    assert!(problems.is_empty(), "multirole-order10 does not replay: {problems:?}");
    assert_eq!(multi["deck_add"], "edopro");
    assert_eq!(multi["add_order"], json!([1, 0]));

    println!(
        "yrpx v2: {} records x 3 fields (table, end, game) = {comparisons} comparisons, {} mismatches; \
         multirole-order10: {} table rows, validated",
        cases.len(),
        failures.len(),
        multi["table"].as_array().map_or(0, Vec::len)
    );
    assert!(
        failures.is_empty(),
        "imported .yrpX records differ from their fixtures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A replay our engine cannot reproduce is refused, with no record and with an action the player can take: a
/// response that no option can send must never be dropped or guessed (a wrong game is worse than none).
#[test]
fn an_unreproducible_replay_is_refused_with_an_action() {
    let root = repo_root();
    let ctx = Ctx::load(&root).expect("load cards/engine");
    let data = std::fs::read(root.join("tests/fixtures/yrpx/bot-001.yrpx")).expect("bot-001.yrpx");
    let x = yrp::parse_yrpx(&data).expect("parse bot-001.yrpx");
    let mut y = x.yrp.clone().expect("embedded .yrp");
    y.responses[0] = vec![0x7F, 0, 0, 0]; // no select message offers this response
    let broken = yrp::write_yrpx(&y, &yrp::core_messages(&x), x.timestamp, true).expect("write the replay");
    let problems = yrp::import_yrpx(&broken, &ctx.engine, &root, None, "decklight-import/2", None, None)
        .expect_err("a replay whose response no option sends must not import");
    let text = problems.join("; ");
    assert!(text.contains("cannot reproduce this replay"), "no reason in {text:?}");
    assert!(text.contains("EDOPro"), "no action in {text:?}");
}
