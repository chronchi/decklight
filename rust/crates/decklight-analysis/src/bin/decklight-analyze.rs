//! `decklight-analyze`: validate v2 records and read a game from one seat's information set.
//!
//! Exit codes: 0 ok, 1 invalid record, 3 usage, IO, a missing card text or a repeated game key. Every error says
//! what to do.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use decklight_analysis::record::{self, Row};
use decklight_analysis::table::{Ctx, table_of};
use decklight_analysis::tools::{self, Filters};
use decklight_analysis::view;
use decklight_analysis::{metrics, validate};

const USAGE: &str = "\
decklight-analyze — read v2 match records from one seat's information set

usage:
  decklight-analyze validate <files...>
  decklight-analyze table <file> [--rebuild] [--json]
  decklight-analyze index <dir> [-o index.jsonl]
  decklight-analyze find <index.jsonl> [--source S] [--kind K] [--end-kind K] [--first 0|1]
                                   [--winner 0|1] [--deck-has CODE] [--t1-min N] [--t1-max N]
                                   [--turns-max N] [--json]
  decklight-analyze identify <record> [--seat S] [--json]
  decklight-analyze timeline <record> --seat S [--json]
  decklight-analyze decisions <record> --seat S [--turn T] [--json]
  decklight-analyze board <record> --seat S (--k K | --turn T [--start|--end]) [--json]
  decklight-analyze belief <record> --seat S (--k K | --turn T [--start|--end]) [--json]
  decklight-analyze card <code> [--record R] [--json]
  decklight-analyze metrics <record> [--seat S] [--json]
  decklight-analyze key-turns <record> --seat S [--json]
  decklight-analyze corpus <dir|records...> [--window W ...] [--json]

  validate   checks the JSON schema and the §5 invariants of every record
  table      prints the stored decision table (or rebuilds it from the replay)
  index      one row per record: ids, decks, end, turn-1 decision lengths
  find       filters an index; exit 3 when a game key repeats
  identify   source/kind/engine/format/seats/end/codes and both decks; --seat S shows only what S saw
  timeline   per turn: phases, LP, public actions, decisions with their step ids
  decisions  S's rows with every option labelled; an invalid row is marked not judgeable
  board      S's board at a step: zones, LP, chain, and the face-up continuous effects with their text
  belief     what S knows of the opponent's hand at a step (known slots, floating, maybe) and what it saw
  card       name, stats, full text and whether the code was a guessed remap
  metrics    T1 metrics (§3), plus t1_end_board and lp_lost_own_turn, read from seat S
  key-turns  the five key-turn criteria for S, each hit with its step ids
  corpus     aggregate T1 metrics over a directory or records; exit 3 on a repeated game or an empty window

  a step is --k K (the state at response K, the decision pending) or --turn T --start (just before T's
  first decision) / --turn T --end (after T's last message); --turn defaults to --start

exit codes: 0 ok, 1 invalid record, 3 usage, IO, missing card text or a repeated game key
";

fn main() -> ExitCode {
    match run() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code as u8),
        Err((code, msg)) => {
            eprintln!("{msg}");
            ExitCode::from(code as u8)
        }
    }
}

fn run() -> Result<i32, (i32, String)> {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        return Err((3, format!("no command given.\n\n{USAGE}")));
    };
    let rest: Vec<String> = args.collect();
    match cmd.as_str() {
        "-h" | "--help" | "help" => {
            emit(USAGE);
            Ok(0)
        }
        "validate" => validate_cmd(rest),
        "table" => table_cmd(rest),
        "index" => index_cmd(rest),
        "find" => find_cmd(rest),
        "identify" => identify_cmd(rest),
        "timeline" => timeline_cmd(rest),
        "decisions" => decisions_cmd(rest),
        "board" => board_cmd(rest),
        "belief" => belief_cmd(rest),
        "card" => card_cmd(rest),
        "metrics" => metrics_cmd(rest),
        "key-turns" => key_turns_cmd(rest),
        "corpus" => corpus_cmd(rest),
        other => Err((3, format!("unknown command {other:?}.\n\n{USAGE}"))),
    }
}

/// Positional arguments, `--flag value` options and bare flags of one subcommand.
type ParsedArgs = (Vec<String>, Vec<(String, String)>, Vec<String>);

fn split_args(args: &[String], with_value: &[&str], bools: &[&str], what: &str) -> Result<ParsedArgs, (i32, String)> {
    let mut pos = Vec::new();
    let mut opts: Vec<(String, String)> = Vec::new();
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let raw = &args[i];
        let mapped;
        let a: &str = if raw == "-o" {
            mapped = "--o".to_string();
            &mapped
        } else {
            raw.as_str()
        };
        if let Some(name) = a.strip_prefix("--") {
            if with_value.contains(&name) {
                let v = args.get(i + 1).ok_or_else(|| (3, format!("{what}: --{name} needs a value.\n\n{USAGE}")))?;
                opts.push((name.to_string(), v.clone()));
                i += 2;
                continue;
            }
            if bools.contains(&name) {
                flags.push(name.to_string());
                i += 1;
                continue;
            }
            return Err((3, format!("{what}: unknown option {a:?}.\n\n{USAGE}")));
        }
        pos.push(a.to_string());
        i += 1;
    }
    Ok((pos, opts, flags))
}

fn opt<'a>(opts: &'a [(String, String)], name: &str) -> Option<&'a str> {
    opts.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

fn num<T: std::str::FromStr>(opts: &[(String, String)], name: &str) -> Result<Option<T>, (i32, String)> {
    match opt(opts, name) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| (3, format!("--{name} {v:?} is not a number"))),
    }
}

fn load_record(file: &str) -> Result<(PathBuf, record::Record), (i32, String)> {
    let path = PathBuf::from(file);
    let value = record::load_value(&path).map_err(|e| (3, e))?;
    if let Err(e) = decklight_analysis::validate(&value) {
        return Err((1, format!("INVALID {file}: {e}; fix the record before reading it")));
    }
    let rec = record::Record::from_value(value).map_err(|e| (1, format!("INVALID {file}: {e}")))?;
    Ok((path, rec))
}

fn load_ctx() -> Result<Ctx, (i32, String)> {
    let root = decklight_analysis::find_root().map_err(|e| (3, e))?;
    Ctx::load(&root).map_err(|e| (3, e))
}

fn validate_cmd(files: Vec<String>) -> Result<i32, (i32, String)> {
    if files.is_empty() {
        return Err((3, format!("validate needs at least one record file.\n\n{USAGE}")));
    }
    let mut ok = 0usize;
    let mut bad = 0usize;
    for f in &files {
        let path = PathBuf::from(f);
        let value = record::load_value(&path).map_err(|e| (3, e))?;
        match decklight_analysis::validate(&value) {
            Ok(()) => ok += 1,
            Err(e) => {
                bad += 1;
                eprintln!("INVALID {f}: {e}");
            }
        }
    }
    emit(&format!("{ok} ok, {bad} invalid\n"));
    Ok(if bad == 0 { 0 } else { 1 })
}

fn table_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, _, flags) = split_args(&args, &[], &["rebuild", "json"], "table")?;
    let rebuild = flags.iter().any(|f| f == "rebuild");
    let json = flags.iter().any(|f| f == "json");
    if pos.len() != 1 {
        return Err((3, format!("table takes one record file.\n\n{USAGE}")));
    }
    let (path, rec) = load_record(&pos[0])?;
    let rows: Vec<Row> = if rebuild {
        let ctx = load_ctx()?;
        table_of(&rec, &ctx, true).map_err(|e| (3, e))?
    } else {
        table_of(&rec, &decklight_analysis::Ctx::empty(), false).map_err(|e| (1, e))?
    };
    if json {
        let text = serde_json::to_string_pretty(&rows)
            .map_err(|e| (3, format!("cannot write the table as JSON: {e}")))?;
        emit(&format!("{text}\n"));
    } else {
        emit(&table_text(&rows));
    }
    let _ = path;
    Ok(0)
}

fn index_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, _) = split_args(&args, &["o"], &[], "index")?;
    if pos.len() != 1 {
        return Err((3, format!("index takes one directory.\n\n{USAGE}")));
    }
    let rows = tools::build_index(Path::new(&pos[0])).map_err(|e| (3, e))?;
    if let Some(out) = opt(&opts, "o") {
        let mut text = String::new();
        for r in &rows {
            text.push_str(&serde_json::to_string(r).map_err(|e| (3, format!("cannot write the index: {e}")))?);
            text.push('\n');
        }
        std::fs::write(out, text).map_err(|e| (3, format!("{out}: cannot write the index: {e}")))?;
    }
    let by_source = rows.iter().fold(std::collections::BTreeMap::new(), |mut m, r| {
        *m.entry(r.source.clone()).or_insert(0) += 1;
        m
    });
    emit(&format!(
        "{} records ({}); end kinds: {:?}\n",
        rows.len(),
        by_source
            .iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect::<Vec<_>>()
            .join(", "),
        rows.iter().fold(std::collections::BTreeMap::new(), |mut m, r| {
            *m.entry(r.end_kind.clone()).or_insert(0) += 1;
            m
        })
    ));
    Ok(0)
}

fn find_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(
        &args,
        &["source", "kind", "end-kind", "first", "winner", "deck-has", "t1-min", "t1-max", "turns-max"],
        &["json"],
        "find",
    )?;
    if pos.len() != 1 {
        return Err((3, format!("find takes one index file.\n\n{USAGE}")));
    }
    let rows = tools::read_index(Path::new(&pos[0])).map_err(|e| (3, e))?;
    let f = Filters {
        source: opt(&opts, "source").map(str::to_string),
        kind: opt(&opts, "kind").map(str::to_string),
        end_kind: opt(&opts, "end-kind").map(str::to_string),
        first: num(&opts, "first")?,
        winner: num(&opts, "winner")?,
        deck_has: num(&opts, "deck-has")?,
        t1_min: num(&opts, "t1-min")?,
        t1_max: num(&opts, "t1-max")?,
        turns_max: num(&opts, "turns-max")?,
    };
    let hits = tools::find(&rows, &f);
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&hits).map_err(|e| (3, format!("cannot write the matches: {e}")))?
        ));
    } else {
        let mut text = String::new();
        for r in &hits {
            text.push_str(&tools::index_line(r));
            text.push('\n');
        }
        text.push_str(&format!("{} matches\n", hits.len()));
        emit(&text);
    }
    Ok(0)
}

fn identify_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat"], &["json"], "identify")?;
    if pos.len() != 1 {
        return Err((3, format!("identify takes one record file.\n\n{USAGE}")));
    }
    let (_, rec) = load_record(&pos[0])?;
    let seat: Option<i64> = num(&opts, "seat")?;
    let ctx = load_ctx()?;
    let value = tools::identify(&rec, seat, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value).map_err(|e| (3, format!("cannot write identify: {e}")))?
        ));
    } else {
        emit(&format!("{}\n", identify_text(&value)));
    }
    Ok(0)
}

fn identify_text(v: &serde_json::Value) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let s = |k: &str| match &v[k] {
        serde_json::Value::String(x) => x.clone(),
        other => other.to_string(),
    };
    let _ = writeln!(out, "source {} kind {}", s("source"), s("kind"));
    let _ = writeln!(out, "engine {}", v["engine"]);
    let _ = writeln!(out, "first {} end {}", v["first"], v["end"]);
    let _ = writeln!(out, "codes {}", v["codes"]);
    if let Some(decks) = v["decks"].as_array() {
        for d in decks {
            let main = d["main"].as_array().map_or(0, Vec::len);
            let extra = d["extra"].as_array().map_or(0, Vec::len);
            if d.get("seen_only").and_then(serde_json::Value::as_bool).unwrap_or(false) {
                let _ = writeln!(
                    out,
                    "seat {} (seen only): {} cards seen, {} unseen",
                    d["seat"],
                    d["visible"].as_array().map_or(0, Vec::len),
                    d["unseen"]
                );
            } else {
                let _ = writeln!(out, "seat {} deck: {} main, {} extra", d["seat"], main, extra);
            }
        }
    }
    if let Some(nk) = v["not_known"].as_array() {
        let _ = writeln!(out, "not known:");
        for x in nk {
            let _ = writeln!(out, "  - {x}");
        }
    }
    out
}

fn timeline_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat"], &["json"], "timeline")?;
    if pos.len() != 1 {
        return Err((3, format!("timeline takes one record file.\n\n{USAGE}")));
    }
    let seat: i64 = num(&opts, "seat")?
        .ok_or_else(|| (3, format!("timeline needs --seat S (a game is read from one seat's information set).\n\n{USAGE}")))?;
    let (_, rec) = load_record(&pos[0])?;
    let ctx = load_ctx()?;
    let turns = view::timeline(&rec, seat, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&turns).map_err(|e| (3, format!("cannot write the timeline: {e}")))?
        ));
    } else {
        emit(&tools::timeline_text(&turns));
    }
    Ok(0)
}

fn decisions_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat", "turn"], &["json"], "decisions")?;
    if pos.len() != 1 {
        return Err((3, format!("decisions takes one record file.\n\n{USAGE}")));
    }
    let seat: i64 = num(&opts, "seat")?
        .ok_or_else(|| (3, format!("decisions needs --seat S (never the opponent's rows).\n\n{USAGE}")))?;
    let turn: Option<i64> = num(&opts, "turn")?;
    let (_, rec) = load_record(&pos[0])?;
    let ctx = load_ctx()?;
    let rows = view::decisions(&rec, seat, turn, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&rows).map_err(|e| (3, format!("cannot write the decisions: {e}")))?
        ));
    } else {
        emit(&tools::decisions_text(&rows));
        emit(&format!("{} rows\n", rows.len()));
    }
    Ok(0)
}

fn step_of(
    opts: &[(String, String)], flags: &[String], what: &str,
) -> Result<view::Step, (i32, String)> {
    let k: Option<i64> = num(opts, "k")?;
    let turn: Option<i64> = num(opts, "turn")?;
    let start = flags.iter().any(|f| f == "start");
    let end = flags.iter().any(|f| f == "end");
    if start && end {
        return Err((3, format!("{what}: --start and --end cannot both be given")));
    }
    match (k, turn) {
        (Some(_), Some(_)) => Err((3, format!("{what}: give either --k K or --turn T, not both"))),
        (Some(k), None) => {
            if start || end {
                return Err((3, format!("{what}: --start/--end belong to --turn T, not --k K")));
            }
            Ok(view::Step::K(k))
        }
        (None, Some(t)) => Ok(if end { view::Step::TurnEnd(t) } else { view::Step::TurnStart(t) }),
        (None, None) => Err((
            3,
            format!("{what} needs a step: --k K or --turn T [--start|--end].\n\n{USAGE}"),
        )),
    }
}

fn board_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat", "k", "turn"], &["start", "end", "json"], "board")?;
    if pos.len() != 1 {
        return Err((3, format!("board takes one record file.\n\n{USAGE}")));
    }
    let seat: i64 = num(&opts, "seat")?
        .ok_or_else(|| (3, format!("board needs --seat S (a game is read from one seat's information set).\n\n{USAGE}")))?;
    let step = step_of(&opts, &flags, "board")?;
    let (_, rec) = load_record(&pos[0])?;
    let ctx = load_ctx()?;
    let value = view::board(&rec, seat, step, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value).map_err(|e| (3, format!("cannot write the board: {e}")))?
        ));
    } else {
        emit(&tools::board_text(&value));
    }
    Ok(0)
}

fn belief_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat", "k", "turn"], &["start", "end", "json"], "belief")?;
    if pos.len() != 1 {
        return Err((3, format!("belief takes one record file.\n\n{USAGE}")));
    }
    let seat: i64 = num(&opts, "seat")?
        .ok_or_else(|| (3, format!("belief needs --seat S (a game is read from one seat's information set).\n\n{USAGE}")))?;
    let step = step_of(&opts, &flags, "belief")?;
    let (_, rec) = load_record(&pos[0])?;
    let ctx = load_ctx()?;
    let value = view::belief(&rec, seat, step, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value).map_err(|e| (3, format!("cannot write the belief: {e}")))?
        ));
    } else {
        emit(&tools::belief_text(&value));
    }
    Ok(0)
}

fn card_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["record"], &["json"], "card")?;
    if pos.len() != 1 {
        return Err((3, format!("card takes one code.\n\n{USAGE}")));
    }
    let code: u32 = pos[0].parse().map_err(|_| (3, format!("card code {:?} is not a number", pos[0])))?;
    let rec = match opt(&opts, "record") {
        Some(f) => Some(load_record(f)?.1),
        None => None,
    };
    let ctx = load_ctx()?;
    let value = tools::card(rec.as_ref(), code, &ctx);
    if value["text_source"] == "missing" {
        return Err((
            3,
            format!(
                "card text not in the database: treat anything about this card as a hypothesis (code {code})"
            ),
        ));
    }
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value).map_err(|e| (3, format!("cannot write the card: {e}")))?
        ));
    } else {
        let alias = value["alias"].is_null().then(String::new).unwrap_or_else(|| format!("\nalias {}", value["alias"]));
        emit(&format!(
            "{code} {}\ntype {} attribute {} level {} atk {} def {}\n{}{alias}\ntext_source: {}\n",
            value["name"].as_str().unwrap_or("<unnamed>"),
            value["type"],
            value["attribute"],
            value["level"],
            value["atk"],
            value["def"],
            value["text"].as_str().unwrap_or(""),
            value["text_source"].as_str().unwrap_or("missing"),
        ));
    }
    Ok(0)
}

/// Write to stdout and ignore a closed pipe (`... | head`): a reader that stops early is not a failure of the
/// command.
fn emit(text: &str) {
    let _ = std::io::stdout().lock().write_all(text.as_bytes());
}

fn metrics_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat"], &["json"], "metrics")?;
    if pos.len() != 1 {
        return Err((3, format!("metrics takes one record file.\n\n{USAGE}")));
    }
    let (_, rec) = load_record(&pos[0])?;
    let seat = num(&opts, "seat")?.unwrap_or_else(|| rec.viewer.unwrap_or(0));
    if !(0..2).contains(&seat) {
        return Err((3, format!("--seat {seat} is not 0 or 1")));
    }
    let ctx = load_ctx()?;
    let m = metrics::all_metrics(&rec);
    let t1_end = view::t1_end_board(&rec, seat, &ctx).map_err(|e| (3, e))?;
    let lp = view::lp_lost_own_turn(&rec, seat, &ctx).map_err(|e| (3, e))?;
    if flags.iter().any(|x| x == "json") {
        let value = serde_json::json!({
            "record": rec.id,
            "seat": seat,
            "metrics": m,
            "t1_end_board": t1_end,
            "lp_lost_own_turn": lp,
        });
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value)
                .map_err(|e| (3, format!("cannot write the metrics: {e}")))?
        ));
    } else {
        emit(&tools::metrics_text(&rec, seat, &m, &t1_end, &lp));
    }
    Ok(0)
}

fn key_turns_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["seat"], &["json"], "key-turns")?;
    if pos.len() != 1 {
        return Err((3, format!("key-turns takes one record file.\n\n{USAGE}")));
    }
    let seat: i64 = num(&opts, "seat")?
        .ok_or_else(|| (3, format!("key-turns needs --seat S.\n\n{USAGE}")))?;
    let (_, rec) = load_record(&pos[0])?;
    let kt = match metrics::key_turns(&rec, seat) {
        metrics::Seat::Value(v) => v,
        metrics::Seat::Refused(r) => return Err((3, format!("{}; {}", r.refused, r.action))),
    };
    if flags.iter().any(|x| x == "json") {
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&kt)
                .map_err(|e| (3, format!("cannot write the key turns: {e}")))?
        ));
    } else {
        emit(&tools::key_turns_text(seat, &kt));
    }
    Ok(0)
}

fn corpus_cmd(args: Vec<String>) -> Result<i32, (i32, String)> {
    let (pos, opts, flags) = split_args(&args, &["window"], &["json"], "corpus")?;
    if pos.is_empty() {
        return Err((3, format!("corpus needs a directory or at least one record file.\n\n{USAGE}")));
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for p in &pos {
        let path = PathBuf::from(p);
        if path.is_dir() {
            let mut found: Vec<PathBuf> = std::fs::read_dir(&path)
                .map_err(|e| (3, format!("{}: cannot read the directory: {e}", path.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && (p.to_string_lossy().ends_with(".json.gz")
                            || p.to_string_lossy().ends_with(".json"))
                })
                .collect();
            found.sort();
            files.extend(found);
        } else {
            files.push(path);
        }
    }
    if files.is_empty() {
        return Err((3, "corpus: no JSON records found; check the path".into()));
    }
    let mut records = Vec::with_capacity(files.len());
    for path in &files {
        let value = record::load_value(path).map_err(|e| (3, e))?;
        if let Err(e) = validate(&value) {
            return Err((1, format!("INVALID {}: {e}; fix the record before aggregating it", path.display())));
        }
        records.push(record::Record::from_value(value).map_err(|e| (1, format!("INVALID {}: {e}", path.display())))?);
    }
    let c = metrics::corpus(&records).map_err(|e| (3, e))?;
    let wanted: Vec<&str> = opts
        .iter()
        .filter(|(k, _)| k == "window")
        .flat_map(|(_, v)| v.split(','))
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .collect();
    let windows = if wanted.is_empty() {
        std::collections::BTreeMap::new()
    } else {
        metrics::corpus_windows(&records, &wanted).map_err(|e| (3, e))?
    };
    if flags.iter().any(|x| x == "json") {
        let value = serde_json::json!({"corpus": c, "windows": windows});
        emit(&format!(
            "{}\n",
            serde_json::to_string_pretty(&value)
                .map_err(|e| (3, format!("cannot write the corpus: {e}")))?
        ));
    } else {
        emit(&tools::corpus_text(&c, &windows));
    }
    Ok(0)
}

fn table_text(rows: &[Row]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:>4} {:>4} {:>3} {:>2} {:>5} {:>4} {:>9} {:>3} {:>14} {:>28} {:>8} {:>5}",
        "k", "turn", "seat", "tp", "phase", "msg", "window", "chain", "lp", "count(seat0)", "pick",
        "forced"
    );
    for r in rows {
        let pick = match &r.pick {
            decklight_analysis::Pick::One(v) => v.to_string(),
            decklight_analysis::Pick::Many(v) => format!("{v:?}"),
        };
        let c = r.count[0];
        let _ = writeln!(
            out,
            "{:>4} {:>4} {:>3} {:>2} {:>5} {:>4} {:>9} {:>3} {:>5},{:<8} {:>28} {:>8} {:>5}",
            r.k,
            r.turn,
            r.seat,
            r.tp,
            r.phase,
            r.msg,
            r.window,
            r.chain,
            r.lp[0],
            r.lp[1],
            format!("[{},{},{},{},{},{},{}]", c[0], c[1], c[2], c[3], c[4], c[5], c[6]),
            pick,
            r.forced
        );
    }
    let _ = writeln!(out, "{} rows", rows.len());
    out
}
