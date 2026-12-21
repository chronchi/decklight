//! `decklight` — thin CLI over the offline tournament catalogue.
//!
//!     decklight catalog search [--archetype SLUG] [--archetype-match exact|prefix]
//!                              [--format tcg|ocg|genesys|genesys_ocg] [--from YYYY-MM-DD]
//!                              [--to YYYY-MM-DD] [--rank-max N] [--limit N] [--json]
//!     decklight catalog show <ID> [--json]
//!     decklight catalog export <ID> [--ydk PATH] [--manifest PATH] [--json] [--force]
//!     decklight catalog check [--catalog PATH] [--json]
//!     decklight catalog update --source ygoprodeck-tcg|PATH [--since YYYY-MM-DD]
//!                              [--max-requests N] [--cache DIR] [--out PATH] [--refresh] [--offline]
//!                              [--add-lists DIR]... [--json]
//!     decklight catalog prior --catalog-full PATH | --from-lists DIR ... --weights PATH
//!                            [--cards-db DIR] [--scripts DIR] [--gauntlet DIR] [--strings PATH]
//!                            --out DIR [--json]
//!     decklight catalog live search --archetype TERM [--format tcg|ocg] [--rank-max N]
//!                                    [--limit N] [--from YYYY-MM-DD] [--to YYYY-MM-DD]
//!                                    [--event TEXT] [--json]
//!     decklight catalog live show ygoprodeck:<number> [--json]
//!     decklight deck draft --base empty|catalog:<id>|saved:<id|name>|ydk:<path> --changes PATH
//!                          [--expect-list-sha256 HEX] [--ydk PATH] [--store DIR] [--json]
//!     decklight deck list [--store DIR] [--json]
//!     decklight deck show <ID|NAME> [--store DIR] [--json]
//!     decklight deck create --from empty|catalog:<id>|saved:<id|name>|ydk:<path>|live:<id>
//!                           [--name TEXT] [--changes PATH] [--expect-list-sha256 HEX]
//!                           [--cover CODE] [--op KEY] [--store DIR] [--json]
//!     decklight deck save <ID|NAME> --rev N [--changes PATH|--ydk PATH] [--name TEXT]
//!                         [--cover CODE|none] [--op KEY] [--store DIR] [--json]
//!                         (alias: deck update)
//!     decklight deck state <ID|NAME> --rev N --state ready|draft [--op KEY]
//!                          [--store DIR] [--json]
//!     decklight analyze <verb> ...   (the v2 record reads; `decklight analyze --help`)
//!
//! The catalogue defaults to `config/catalog/tournament.v2.json` relative to the current
//! directory.  The `catalog` verbs are offline except `catalog live` and `catalog update`;
//! `catalog check` is the zero-request gate on the checked-in file (hashes, ids, counts, terms).
//! `catalog update` re-reads a provider feed from offset 0, merges by id and refuses a source whose
//! `terms.allow` is not `yes`/`yes_undocumented` with exit 6.  `catalog live` and
//! `deck create --from live` use the shared fixed YGOPRODeck provider and never fall back to the
//! pinned file.  Saved-deck commands use the same `decks/user` store as the Decks editor and Ask
//! (default: `decks/user` from the project root).  `deck show`, `deck list` and `deck draft` never
//! write; a saved action writes only the store, never a caller-named output file.  Draft and
//! saved-deck validation is structural only: no banlist, no card database, no alias lookup.
//!
//! Exit codes: 0 success, 1 integrity/catalogue failure, 2 usage, I/O, edit or request conflict,
//! 3 unknown record or saved-deck id/name, 4 stale base or saved-deck revision, 5 live provider
//! unavailable, 6 refused (terms or a failed Ready check).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use decklight_catalog::{
    ArchetypeMatch, BaseContent, BaseIdentity, Catalog, CatalogError, Change, DraftError,
    DraftExport, DraftResult, Format, Query, Record, SearchResult, SECTIONS,
};
use decklight_catalog::prior::{PriorError, PriorOptions};
use serde::Serialize;

mod cli_decks;
mod cli_score;

const DEFAULT_CATALOG: &str = "config/catalog/tournament.v2.json";
const EXIT_INTEGRITY: i32 = 1;
const EXIT_USAGE: i32 = 2;
const EXIT_NOT_FOUND: i32 = 3;
const EXIT_STALE: i32 = 4;
const EXIT_UNAVAILABLE: i32 = 5;
const EXIT_REFUSED: i32 = 6;

struct Failure {
    code: i32,
    message: String,
}

impl Failure {
    fn usage(message: impl Into<String>) -> Self {
        Self {
            code: EXIT_USAGE,
            message: message.into(),
        }
    }

    fn integrity(message: impl Into<String>) -> Self {
        Self {
            code: EXIT_INTEGRITY,
            message: message.into(),
        }
    }

    fn not_found(id: &str) -> Self {
        Self {
            code: EXIT_NOT_FOUND,
            message: format!("no catalogue record with id {id}"),
        }
    }

    fn stale(expected: &str) -> Self {
        Self {
            code: EXIT_STALE,
            message: format!(
                "base list_sha256 does not match --expect-list-sha256 {expected}; the base changed"
            ),
        }
    }

    fn unavailable(message: impl Into<String>) -> Self {
        Self { code: EXIT_UNAVAILABLE, message: message.into() }
    }
}

impl From<CatalogError> for Failure {
    fn from(value: CatalogError) -> Self {
        match value {
            CatalogError::NotFound(id) => Self::not_found(&id),
            CatalogError::Json(_) | CatalogError::Integrity(_) | CatalogError::Invalid(_) => {
                Self::integrity(value.to_string())
            }
            CatalogError::Io { .. } => Self::usage(value.to_string()),
        }
    }
}

impl From<decklight_catalog::feed::FeedError> for Failure {
    fn from(value: decklight_catalog::feed::FeedError) -> Self {
        use decklight_catalog::feed::FeedError;
        match value {
            FeedError::Refused(message) => Self {
                code: EXIT_REFUSED,
                message,
            },
            FeedError::Unavailable(message) => Self::unavailable(message),
            FeedError::Invalid(message) => Self::integrity(message),
            FeedError::Usage(message) => Self::usage(message),
        }
    }
}

impl From<PriorError> for Failure {
    fn from(value: PriorError) -> Self {
        match value {
            PriorError::Usage(message) => Self::usage(message),
            PriorError::Integrity(message) => Self::integrity(message),
        }
    }
}

impl From<DraftError> for Failure {
    fn from(value: DraftError) -> Self {
        match value {
            DraftError::Stale { expected, .. } => Self::stale(&expected),
            DraftError::Catalog(error) => error.into(),
            DraftError::Export(message) => Self::integrity(message),
            DraftError::Changes(message) | DraftError::Base(message) => Self::usage(message),
        }
    }
}

fn main() {
    let code = match run(std::env::args().skip(1).collect()) {
        Ok(()) => 0,
        Err(failure) => {
            eprintln!("decklight: {}", failure.message);
            failure.code
        }
    };
    std::process::exit(code);
}

fn run(args: Vec<String>) -> Result<(), Failure> {
    // Accept `--flag=value` everywhere by splitting it into two tokens once.
    let mut expanded: Vec<String> = Vec::with_capacity(args.len());
    for arg in args {
        if arg.starts_with("--")
            && let Some((flag, value)) = arg.split_once('=')
        {
            expanded.push(flag.to_string());
            expanded.push(value.to_string());
        } else {
            expanded.push(arg);
        }
    }
    let args = expanded;
    // The legacy commands keep their "any --help prints the shared usage" behaviour; `analyze` owns its own help
    // text, so `decklight analyze --help` must reach the dispatcher below.
    let wants_help = args.is_empty()
        || matches!(args[0].as_str(), "--help" | "-h" | "help")
        || (args[0] != "analyze"
            && args.iter().skip(1).any(|arg| arg == "--help" || arg == "-h"));
    if wants_help {
        print!("{USAGE}");
        return Ok(());
    }
    match args[0].as_str() {
        "score" => cli_score::run(&args[1..]),
        "analyze" => {
            // One dispatcher: the analysis command owns its remaining arguments, help text, stderr and exit codes.
            let code = decklight_analysis::cli::run(args[1..].to_vec());
            std::io::Write::flush(&mut std::io::stdout()).ok();
            std::process::exit(code);
        }
        "import" => Err(Failure::usage("decklight import is unavailable in this scoring slice. Supply a v2 record to decklight score.")),
        "catalog" => {
            let verb = args.get(1).map(String::as_str).unwrap_or("");
            let rest = &args[2..];
            match verb {
                "search" => cmd_search(rest),
                "show" => cmd_show(rest),
                "export" => cmd_export(rest),
                "check" => cmd_check(rest),
                "update" => cmd_update(rest),
                "prior" => cmd_prior(rest),
                "live" => {
                    let live_verb = rest.first().map(String::as_str).unwrap_or("");
                    let live_args = rest.get(1..).unwrap_or(&[]);
                    match live_verb {
                        "search" => cmd_live_search(live_args),
                        "show" => cmd_live_show(live_args),
                        _ => Err(Failure::usage(format!(
                            "expected 'catalog live search|show', got {live_verb:?}\n\n{USAGE}"
                        ))),
                    }
                }
                _ => Err(Failure::usage(format!(
                    "expected 'catalog search|show|export|check|update|prior|live', got {verb:?}\n\n{USAGE}"
                ))),
            }
        }
        "deck" => {
            let verb = args.get(1).map(String::as_str).unwrap_or("");
            let rest = &args[2..];
            match verb {
                "draft" => cmd_draft(rest),
                "list" | "show" | "create" | "save" | "update" | "state" => {
                    cli_decks::run(verb, rest, USAGE)
                }
                _ => Err(Failure::usage(format!(
                    "expected 'deck draft|list|show|create|save|update|state', got {verb:?}\n\n{USAGE}"
                ))),
            }
        }
        other => Err(Failure::usage(format!(
            "expected analyze, catalog, deck, score or import, got {other:?}\n\n{USAGE}"
        ))),
    }
}

const USAGE: &str = "\
usage: decklight analyze <verb> ...   (validate, table, index, find, identify, timeline, decisions,
                                      board, belief, card, metrics, key-turns, corpus; `decklight analyze --help`)
       decklight catalog search [options]
       decklight catalog show <ID> [--json]
       decklight catalog export <ID> [--ydk PATH] [--manifest PATH] [--json] [--force]
       decklight catalog check [--catalog PATH] [--json]
       decklight catalog update --source ygoprodeck-tcg|PATH [options]
       decklight catalog prior --catalog-full PATH | --from-lists DIR ... --weights PATH
                             [--cards-db DIR] [--scripts DIR] [--gauntlet DIR] [--strings PATH]
                             --out DIR [--json]
       decklight catalog live search --archetype TERM [options]
       decklight catalog live show ygoprodeck:<number> [--json]
       decklight deck draft --base empty|catalog:<id>|saved:<id|name>|ydk:<path> --changes PATH
                            [--expect-list-sha256 HEX] [--ydk PATH] [--store DIR] [--json]
       decklight deck list [--store DIR] [--json]
       decklight deck show <ID|NAME> [--store DIR] [--json]
       decklight deck create --from empty|catalog:<id>|saved:<id|name>|ydk:<path>|live:<id>
                             [--name TEXT] [--changes PATH] [--expect-list-sha256 HEX]
                             [--cover CODE] [--op KEY] [--store DIR] [--json]
       decklight deck save <ID|NAME> --rev N [--changes PATH|--ydk PATH] [--name TEXT]
                           [--cover CODE|none] [--op KEY] [--store DIR] [--json]
       decklight deck state <ID|NAME> --rev N --state ready|draft [--op KEY]
                            [--store DIR] [--json]

       decklight score <RECORD> [--profile public-core-v1] [--metric ID] [--seat 0|1] [--json]

common options:
  --catalog PATH        catalogue file (default: config/catalog/tournament.v2.json)
  --json                machine-readable JSON on stdout
  -h, --help            this text

search options:
  --archetype SLUG      exact archetype slug (a display name is slugified); quoted as needed
  --archetype-match R   'exact' (default) or 'prefix'
  --format F            event format tag: tcg, ocg, genesys or genesys_ocg; records with an
                        unknown format are counted as excluded
  --from YYYY-MM-DD     earliest event date (inclusive)
  --to YYYY-MM-DD       latest event date (inclusive)
  --rank-max N          best placement rank to include (1 = winner); 'Top 8' is rank 8
  --limit N             return at most N records (matched still counts all matches)

check options:
  --catalog PATH        the checked-in file to validate (v1 or v2)

update options:
  --source ID|PATH      'ygoprodeck-tcg' (default) or a path to a source JSON
  --since YYYY-MM-DD    keep reading while a page has an unknown row or a row on/after this day
  --max-requests N      request cap for this run (default 60)
  --cache DIR           page store (default: data/cache/catalog/ygoprodeck)
  --out PATH            output catalog (default: data/catalog/tournament.v2.full.json)
  --refresh             read the feed to its end even when page 0 is all known
  --offline             read the page store from --cache only (no network; the release build's
                        cache-only path)
  --add-lists DIR       import a tracked list directory (pool/meta/gauntlet) into the full
                        catalogue; a tracked record wins an id collision with a feed row
  update re-reads from offset 0 and merges by id; a second update with nothing new stops after
  one page and writes no record. A source whose terms.allow is not yes/yes_undocumented exits 6.

prior options:
  --catalog-full PATH   the v2 full catalogue (feed + tracked sources); mutually exclusive
                        with --from-lists
  --from-lists DIR      build prior-v1 from tracked .ydk files (repeatable); no catalogue is read
  --weights PATH        the prior weights config (decklight.prior-weights/v2 or /v1)
  --cards-db DIR        the loader's card table directory (cards.cdb + release-*.cdb +
                        prerelease-*.cdb); a single cards.cdb would drop replayable lists
  --scripts DIR         CardScripts root (root, official/ and pre-release/ are scanned)
  --gauntlet DIR        the test-deck directory for the coverage report (default decks/gauntlet)
  --strings PATH        edopro-strings.conf for family names (default third_party/edopro-strings.conf)
  --out DIR             output directory: the .ydk files, weights.json, SOURCES.json,
                        catalog.shipped.json and selection.json
  prior exits 1 on a stem collision, a tripped §4.3 alarm or an output that differs from a
  previous run; a rebuild of the same inputs is byte-identical.

live search options:
  --archetype TERM      provider name term matched against the returned deck name
                        ('Toon' can match 'Tri-Brigade Toon'); quoted as needed
  --archetype-match R   'exact' (default) or 'prefix' for the local name match
  --format tcg|ocg      verified provider category and local event tag; omit to scan both
  --from YYYY-MM-DD     earliest event date parsed from the provider description
  --to YYYY-MM-DD       latest event date parsed from the provider description
  --rank-max N          placement ceiling; no Top 8/Top 4 ceiling is applied by default
  --event TEXT          case-insensitive event-name filter
  --limit N             return at most N rows (default 5, cap 20)

live search reads the newest bounded window (at most 6 pages) of the fixed YGOPRODeck
Tournament Meta Decks category. It never falls back to the pinned catalogue. Every result
reports the fetch time, pages/rows scanned, coverage and exclusions.

export options:
  --ydk PATH            write the canonical .ydk (refuses to overwrite without --force)
  --manifest PATH       write the JSON provenance manifest (refuses to overwrite without --force)
  --force               overwrite existing output files

draft options:
  --base empty|catalog:<id>|saved:<id|name>|ydk:<path>
                        start from an empty list, a pinned record, a saved deck or a local .ydk
  --changes PATH        JSON array of {op:'add'|'remove',section,code,count} or
                        {op:'move',from,to,code,count}; unknown fields are rejected
  --expect-list-sha256 HEX
                        fail with exit 4 unless the base has this list hash
  --ydk PATH            write the draft as a new canonical .ydk (never overwrites)
  --store DIR           saved-deck directory (default: decks/user)

saved-deck options:
  --store DIR           the server's saved-deck directory (default: decks/user from the
                        project root); `deck list|show|create|save|state` and
                        `deck draft --base saved:` share it with Decks and Ask
  --rev N               the revision an update or transition is based on; a stale value exits 4
  --from SPEC           empty, catalog:<id>, saved:<id|name>, ydk:<path> or live:<id>
  --name TEXT           set/keep a deck name (omitted on save keeps the current name)
  --cover CODE          set the cover card; `none` clears it on save
  --op KEY              idempotency key: a repeated call with the same key and request returns
                        the same record, a different request with that key is a conflict
  --changes PATH        apply the same JSON edit array as `deck draft`
  --ydk PATH            (save only) replace the list from a local .ydk
                        `deck save` is the update verb; `deck update` is an alias

New and imported decks are Drafts. `deck state --state ready` runs the Standard structural check
(Main 40-60, Extra/Side 0-15, 3 copies) under the store lock and refuses with exit 6 when it
fails; banlists, card names, aliases and card types are unavailable. State is the user's workflow
intent and is never a legality claim.

Draft and saved-deck validation is structural only: no banlist is pinned and no card database is
read, so a draft is not a claim of current tournament legality.

Format tags describe the event source; they are not a legality statement.
";

struct Common {
    catalog: PathBuf,
    json: bool,
}

/// Parse a flag value, supporting both `--flag value` and `--flag=value`.
fn take_value(
    args: &[String],
    index: &mut usize,
    flag: &str,
) -> Result<String, Failure> {
    let arg = &args[*index];
    if let Some((_, value)) = arg.split_once('=')
        && !value.is_empty()
    {
        return Ok(value.to_string());
    }
    *index += 1;
    args.get(*index)
        .filter(|value| !value.starts_with("--"))
        .cloned()
        .ok_or_else(|| Failure::usage(format!("{flag} needs a value")))
}

fn parse_common(args: &[String]) -> Result<Common, Failure> {
    let mut common = Common {
        catalog: PathBuf::from(DEFAULT_CATALOG),
        json: false,
    };
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" => common.json = true,
            "--catalog" => common.catalog = PathBuf::from(take_value(args, &mut index, arg)?),
            _ => {}
        }
        index += 1;
    }
    Ok(common)
}

fn load(common: &Common) -> Result<Catalog, Failure> {
    if !common.catalog.is_file() {
        return Err(Failure::usage(format!(
            "catalogue not found at {} (pass --catalog PATH)",
            common.catalog.display()
        )));
    }
    Ok(Catalog::load(&common.catalog)?)
}

fn cmd_search(args: &[String]) -> Result<(), Failure> {
    let common = parse_common(args)?;
    let mut query = Query::default();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            "--archetype" => {
                let value = take_value(args, &mut index, arg)?;
                if value.trim().is_empty() {
                    return Err(Failure::usage("--archetype needs a non-empty slug"));
                }
                query.archetype = Some(value);
            }
            "--archetype-match" => {
                query.archetype_match = Some(match take_value(args, &mut index, arg)?.as_str() {
                    "exact" => ArchetypeMatch::Exact,
                    "prefix" => ArchetypeMatch::Prefix,
                    other => {
                        return Err(Failure::usage(format!(
                            "--archetype-match must be exact or prefix, got {other:?}"
                        )));
                    }
                });
            }
            "--format" => {
                let value = take_value(args, &mut index, arg)?;
                query.format = Some(Format::parse(&value).ok_or_else(|| {
                    Failure::usage(format!(
                        "--format must be tcg, ocg, genesys or genesys_ocg, got {value:?}"
                    ))
                })?);
            }
            "--from" => {
                let value = take_value(args, &mut index, arg)?;
                check_day("--from", &value)?;
                query.from = Some(value);
            }
            "--to" => {
                let value = take_value(args, &mut index, arg)?;
                check_day("--to", &value)?;
                query.to = Some(value);
            }
            "--rank-max" => {
                let value = take_value(args, &mut index, arg)?;
                let rank: u32 = value.parse().map_err(|_| {
                    Failure::usage(format!("--rank-max must be a positive integer, got {value:?}"))
                })?;
                if rank == 0 {
                    return Err(Failure::usage("--rank-max must be at least 1"));
                }
                query.rank_max = Some(rank);
            }
            "--limit" => {
                let value = take_value(args, &mut index, arg)?;
                query.limit = Some(
                    value
                        .parse()
                        .map_err(|_| Failure::usage(format!("--limit must be an integer, got {value:?}")))?,
                );
            }
            other => return Err(Failure::usage(format!("unknown search option {other:?}"))),
        }
        index += 1;
    }
    if query.archetype_match.is_some() && query.archetype.is_none() {
        return Err(Failure::usage("--archetype-match needs --archetype"));
    }

    let catalog = load(&common)?;
    let result = catalog.search(&query)?;
    if common.json {
        print_json(&SearchJson::new(&catalog, &result))?;
    } else {
        print_search(&catalog, &result);
    }
    Ok(())
}

fn check_day(flag: &str, value: &str) -> Result<(), Failure> {
    let bytes = value.as_bytes();
    let shape = bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit());
    let real = shape
        && (1..=12).contains(&value[5..7].parse::<u32>().unwrap_or(0))
        && (1..=31).contains(&value[8..10].parse::<u32>().unwrap_or(0));
    if real {
        Ok(())
    } else {
        Err(Failure::usage(format!(
            "{flag} must be a real YYYY-MM-DD date, got {value:?}"
        )))
    }
}

#[derive(Serialize)]
struct SearchJson<'a> {
    catalog_version: &'a str,
    catalog_content_sha256: &'a str,
    query: &'a decklight_catalog::QueryEcho,
    matched: usize,
    returned: usize,
    excluded: &'a decklight_catalog::Excluded,
    records: Vec<&'a Record>,
}

impl<'a> SearchJson<'a> {
    fn new(catalog: &'a Catalog, result: &'a SearchResult<'a>) -> Self {
        Self {
            catalog_version: &catalog.catalog_version,
            catalog_content_sha256: &catalog.content_sha256,
            query: &result.query,
            matched: result.matched,
            returned: result.returned,
            excluded: &result.excluded,
            records: result.records.clone(),
        }
    }
}

#[derive(Serialize)]
struct ShowJson<'a> {
    catalog_version: &'a str,
    catalog_content_sha256: &'a str,
    record: &'a Record,
}

fn print_json<T: Serialize>(value: &T) -> Result<(), Failure> {
    println!(
        "{}",
        serde_json::to_string_pretty(value)
            .map_err(|e| Failure::integrity(format!("cannot render JSON: {e}")))?
    );
    Ok(())
}

fn print_search(catalog: &Catalog, result: &SearchResult<'_>) {
    println!(
        "catalog {}: {} records; format tags are event tags, not a legality claim",
        catalog.catalog_version,
        catalog.counts.records
    );
    println!(
        "matched {}, returned {}{}",
        result.matched,
        result.returned,
        result
            .query
            .limit
            .map(|limit| format!(" (limit {limit})"))
            .unwrap_or_default()
    );
    println!(
        "excluded: format_unknown {}, date_unknown {}, placement_unknown {}",
        result.excluded.format_unknown,
        result.excluded.date_unknown,
        result.excluded.placement_unknown
    );
    println!(
        "{:<20} {:<10} {:<8} {:<5} {:<20} {:<10} {}",
        "id", "date", "format", "rank", "archetype", "placement", "event"
    );
    for record in &result.records {
        println!(
            "{:<20} {:<10} {:<8} {:<5} {:<20} {:<10} {}",
            record.id,
            record.event_date.as_deref().unwrap_or("unknown"),
            record.format.map(Format::as_str).unwrap_or("unknown"),
            record
                .placement_rank
                .map(|r| r.to_string())
                .unwrap_or_else(|| "?".into()),
            record.archetype,
            record.placement.as_deref().unwrap_or("unknown"),
            record.event
        );
    }
}

fn cmd_show(args: &[String]) -> Result<(), Failure> {
    let common = parse_common(args)?;
    let mut positionals: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown show option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let id = one_id(&positionals, "show")?;
    let catalog = load(&common)?;
    let record = catalog.require(id)?;
    if common.json {
        print_json(&ShowJson {
            catalog_version: &catalog.catalog_version,
            catalog_content_sha256: &catalog.content_sha256,
            record,
        })?;
        return Ok(());
    }
    println!("id: {}", record.id);
    println!("version: {}", catalog.catalog_version);
    println!("event: {} ({})", record.event, record.event_date.as_deref().unwrap_or("date unknown"));
    println!("date_source: {:?}", record.date_source);
    println!(
        "format: {} (source: {:?}; event tag only, not a legality claim)",
        record.format.map(Format::as_str).unwrap_or("unknown"),
        record.format_source
    );
    println!("archetype: {} ({})", record.archetype, record.archetype_label);
    println!(
        "player: {}",
        record.player.as_deref().unwrap_or("unknown")
    );
    println!(
        "placement: {}",
        record.placement.as_deref().unwrap_or("unknown")
    );
    println!(
        "source: {} ({}, fetched {})",
        record.url.as_deref().unwrap_or("none"),
        record.import,
        record.fetched
    );
    if let Some(source_id) = &record.source_id {
        println!("source_id: {source_id}");
    }
    if let Some(marker) = record.category_marker {
        println!("category_marker: {marker}");
    }
    if !record.source_path.is_empty() {
        println!("tracked file: {}", record.source_path);
    }
    for name in decklight_catalog::SECTIONS {
        let section = record.sections.get(name).expect("known section");
        println!(
            "{name}: {} ({} cards)",
            section.state.as_str(),
            record
                .counts
                .get(name)
                .map(|count| count.to_string())
                .unwrap_or_else(|| "unknown".into())
        );
    }
    println!("list_sha256: {}", record.list_sha256);
    println!("record_sha256: {}", record.record_sha256);
    Ok(())
}

fn cmd_live_search(args: &[String]) -> Result<(), Failure> {
    let mut query = Query::default();
    let mut json = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => json |= arg == "--json",
            "--catalog" => {
                // Accepted for symmetry; the live provider has no catalogue input.
                take_value(args, &mut index, arg)?;
            }
            "--archetype" => {
                let value = take_value(args, &mut index, arg)?;
                if value.trim().is_empty() {
                    return Err(Failure::usage("--archetype needs a non-empty deck name term"));
                }
                query.archetype = Some(value);
            }
            "--archetype-match" => {
                query.archetype_match = Some(match take_value(args, &mut index, arg)?.as_str() {
                    "exact" => ArchetypeMatch::Exact,
                    "prefix" => ArchetypeMatch::Prefix,
                    other => {
                        return Err(Failure::usage(format!(
                            "--archetype-match must be exact or prefix, got {other:?}"
                        )));
                    }
                });
            }
            "--format" => {
                let value = take_value(args, &mut index, arg)?;
                let format = Format::parse(&value).ok_or_else(|| {
                    Failure::usage(format!("--format must be tcg or ocg, got {value:?}"))
                })?;
                if matches!(format, Format::Genesys | Format::GenesysOcg) {
                    return Err(Failure::usage(
                        "live search supports tcg or ocg; genesys lists are not a live category",
                    ));
                }
                query.format = Some(format);
            }
            "--from" => {
                let value = take_value(args, &mut index, arg)?;
                check_day("--from", &value)?;
                query.from = Some(value);
            }
            "--to" => {
                let value = take_value(args, &mut index, arg)?;
                check_day("--to", &value)?;
                query.to = Some(value);
            }
            "--rank-max" => {
                let value = take_value(args, &mut index, arg)?;
                let rank: u32 = value.parse().map_err(|_| {
                    Failure::usage(format!("--rank-max must be a positive integer, got {value:?}"))
                })?;
                if rank == 0 {
                    return Err(Failure::usage("--rank-max must be at least 1"));
                }
                query.rank_max = Some(rank);
            }
            "--limit" => {
                let value = take_value(args, &mut index, arg)?;
                let limit: usize = value.parse().map_err(|_| {
                    Failure::usage(format!("--limit must be a positive integer, got {value:?}"))
                })?;
                if !(1..=20).contains(&limit) {
                    return Err(Failure::usage(format!(
                        "--limit must be from 1 to 20, got {limit}"
                    )));
                }
                query.limit = Some(limit);
            }
            "--event" => {
                let value = take_value(args, &mut index, arg)?;
                if value.trim().is_empty() {
                    return Err(Failure::usage("--event needs a non-empty text"));
                }
                query.event = Some(value);
            }
            other => return Err(Failure::usage(format!("unknown live search option {other:?}"))),
        }
        index += 1;
    }
    if query.archetype_match.is_some() && query.archetype.is_none() {
        return Err(Failure::usage("--archetype-match needs --archetype"));
    }
    if query.archetype.is_none() && query.event.is_none() && query.from.is_none() {
        return Err(Failure::usage(
            "give --archetype, --event or --from: a whole-category live search is not bounded",
        ));
    }

    let cancel = AtomicBool::new(false);
    let value = decklight_catalog::live::search(&query, &cancel).map_err(Failure::unavailable)?;
    if json {
        print_json(&value)?;
    } else {
        print_live_search(&value);
    }
    Ok(())
}

fn print_live_search(value: &serde_json::Value) {
    let summary = &value["summary"];
    println!(
        "live {} ({}) fetched {}",
        summary["provider"].as_str().unwrap_or("YGOPRODeck"),
        summary["category"].as_str().unwrap_or("unknown category"),
        summary["fetched_at"].as_str().unwrap_or("unknown")
    );
    println!(
        "matched {}, returned {}, pages scanned {}, rows seen {}, complete {}",
        summary["matched"],
        summary["returned"],
        summary["pages_scanned"],
        summary["rows_seen"],
        summary["complete"]
    );
    println!(
        "oldest event date: {}",
        summary["oldest_event_date"].as_str().unwrap_or("unknown")
    );
    println!(
        "excluded: name {}, event {}, format unknown {}, format other {}, date unknown {}, date out of range {}, placement unknown {}, above ceiling {}, rejected {}, duplicates {}",
        summary["excluded"]["name_mismatch"],
        summary["excluded"]["event_mismatch"],
        summary["excluded"]["format_unknown"],
        summary["excluded"]["format_mismatch"],
        summary["excluded"]["date_unknown"],
        summary["excluded"]["date_out_of_range"],
        summary["excluded"]["placement_unknown"],
        summary["excluded"]["placement_above_max"],
        summary["excluded"]["rejected"],
        summary["excluded"]["duplicates"]
    );
    println!(
        "{:<20} {:<10} {:<8} {:<5} {:<28} {:<24} placement",
        "id", "date", "format", "rank", "name", "event"
    );
    if let Some(rows) = summary["records"].as_array() {
        for row in rows {
            println!(
                "{:<20} {:<10} {:<8} {:<5} {:<28} {:<24} {}",
                row["id"].as_str().unwrap_or("?"),
                row["event_date"].as_str().unwrap_or("unknown"),
                row["format"].as_str().unwrap_or("unknown"),
                row["placement_rank"]
                    .as_u64()
                    .map(|rank| rank.to_string())
                    .unwrap_or_else(|| "?".into()),
                row["name"].as_str().unwrap_or("?"),
                row["event"].as_str().unwrap_or("unknown"),
                row["placement"].as_str().unwrap_or("unknown")
            );
        }
    }
    if let Some(note) = summary["note"].as_str() {
        println!("note: {note}");
    }
}

fn cmd_live_show(args: &[String]) -> Result<(), Failure> {
    let mut json = false;
    let mut positionals: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => json |= arg == "--json",
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown live show option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let id = one_id(&positionals, "live show")?;
    check_live_id(id)?;
    let cancel = AtomicBool::new(false);
    let deck = decklight_catalog::live::show(id, &cancel).map_err(Failure::unavailable)?;
    if json {
        print_json(&deck)?;
        return Ok(());
    }
    println!("id: {}", deck.id);
    println!("name: {}", deck.name);
    println!("url: {}", deck.url);
    println!("fetched: {}", deck.fetched_at);
    if let Some(event) = &deck.event {
        println!(
            "event: {} ({})",
            event,
            deck.event_date.as_deref().unwrap_or("date unknown")
        );
    }
    if let Some(format) = deck.format {
        println!("format: {} (provider description)", format.as_str());
    }
    if let Some(placement) = &deck.placement {
        println!(
            "placement: {} (rank {})",
            placement,
            deck.placement_rank
                .map(|rank| rank.to_string())
                .unwrap_or_else(|| "unknown".into())
        );
    }
    if let Some(player) = &deck.player {
        println!("player: {player}");
    }
    let counts = deck.counts();
    for name in SECTIONS {
        let section = deck.sections.get(name).expect("known section");
        println!(
            "{name}: {} ({} cards, {} unique)",
            section.state.as_str(),
            counts
                .get(name)
                .map(|count| count.to_string())
                .unwrap_or_else(|| "unknown".into()),
            section.cards.len()
        );
        for (code, count) in &section.cards {
            println!("  {code} x{count}");
        }
    }
    println!("list_sha256: {}", deck.list_sha256);
    Ok(())
}

fn check_live_id(id: &str) -> Result<(), Failure> {
    let id = id.trim();
    let id = id.strip_prefix("live:").unwrap_or(id).trim();
    let digits = id
        .strip_prefix("ygoprodeck:")
        .or_else(|| id.strip_prefix("deck:"))
        .unwrap_or(id)
        .trim();
    if digits.is_empty()
        || digits.len() > 20
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || digits.trim_start_matches('0').is_empty()
    {
        return Err(Failure::usage(format!(
            "{id:?} is not a positive tournament list id; use ygoprodeck:<number> from a live search row"
        )));
    }
    Ok(())
}

fn one_id<'a>(positionals: &[&'a str], verb: &str) -> Result<&'a str, Failure> {
    match positionals {
        [id] => Ok(id),
        [] => Err(Failure::usage(format!("catalog {verb} needs a record ID"))),
        _ => Err(Failure::usage(format!(
            "catalog {verb} takes one record ID, got {}",
            positionals.len()
        ))),
    }
}

fn cmd_export(args: &[String]) -> Result<(), Failure> {
    let common = parse_common(args)?;
    let mut ydk_path: Option<PathBuf> = None;
    let mut manifest_path: Option<PathBuf> = None;
    let mut force = false;
    let mut positionals: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            "--ydk" => ydk_path = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--manifest" => manifest_path = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--force" => force = true,
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown export option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let id = one_id(&positionals, "export")?;

    let catalog = load(&common)?;
    let record = catalog.require(id)?;
    let ydk = catalog.ydk(record);
    let lossy = catalog.lossy_sections(record);

    let input = common.catalog.canonicalize().map_err(|e| {
        Failure::usage(format!("cannot resolve {}: {e}", common.catalog.display()))
    })?;
    let mut outputs = Vec::new();
    for path in [ydk_path.as_deref(), manifest_path.as_deref()].into_iter().flatten() {
        if path.exists() && !force {
            return Err(Failure::usage(format!(
                "{} already exists (pass --force to overwrite)",
                path.display()
            )));
        }
        let output = output_location(path)?;
        if output == input || outputs.contains(&output) {
            return Err(Failure::usage(format!(
                "{} must be separate from the input catalog and other export output",
                path.display()
            )));
        }
        outputs.push(output);
    }
    let verified = if let Some(path) = &ydk_path {
        write_file(path, ydk.as_bytes(), force)?;
        let read_back = fs::read_to_string(path).map_err(|e| {
            Failure::usage(format!("cannot re-read {}: {e}", path.display()))
        })?;
        catalog.verify_export(record, &read_back)?;
        true
    } else {
        catalog.verify_export(record, &ydk)?;
        true
    };
    for name in &lossy {
        eprintln!(
            "decklight: warning: {}: {name} is absent in the source; the .ydk writes an empty \
             section and the manifest keeps the absent state",
            record.id
        );
    }

    let manifest = catalog.export_manifest(record, &ydk, verified);
    if let Some(path) = &manifest_path {
        let json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| Failure::integrity(format!("cannot render manifest: {e}")))?;
        write_file(path, format!("{json}\n").as_bytes(), force)?;
    }
    if common.json || manifest_path.is_none() {
        print_json(&manifest)?;
    } else if ydk_path.is_some() {
        println!(
            "exported {} to {} ({} bytes, ydk_sha256 {}); manifest {}",
            record.id,
            ydk_path.as_ref().expect("checked").display(),
            ydk.len(),
            manifest.ydk_sha256,
            manifest_path.as_ref().expect("checked").display()
        );
    }
    Ok(())
}

fn cmd_check(args: &[String]) -> Result<(), Failure> {
    let common = parse_common(args)?;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown check option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "catalog check takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }
    let report = decklight_catalog::feed::check(&common.catalog)?;
    if common.json {
        print_json(&report)?;
    } else {
        println!(
            "checked {}: {} ({} records, content_sha256 {})",
            report.path,
            report.catalog_version,
            report.records,
            report.content_sha256
        );
        println!("schema: {}", report.schema);
        for source in &report.sources {
            println!(
                "source {}: {} ({} records, fetched {}, terms {})",
                source.id,
                source.kind,
                source.records,
                source.fetched.as_deref().unwrap_or("unknown"),
                source.terms_allow.as_deref().unwrap_or("none")
            );
        }
    }
    Ok(())
}

fn cmd_update(args: &[String]) -> Result<(), Failure> {
    let mut source = decklight_catalog::feed::SOURCE_YGOPRODECK_TCG.to_string();
    let mut since: Option<String> = None;
    let mut max_requests = 60usize;
    let mut cache = PathBuf::from("data/cache/catalog/ygoprodeck");
    let mut out = PathBuf::from("data/catalog/tournament.v2.full.json");
    let mut refresh = false;
    let mut offline = false;
    let mut add_lists: Vec<PathBuf> = Vec::new();
    let mut json = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => json |= arg == "--json",
            "--source" => source = take_value(args, &mut index, arg)?,
            "--since" => {
                let value = take_value(args, &mut index, arg)?;
                check_day("--since", &value)?;
                since = Some(value);
            }
            "--max-requests" => {
                let value = take_value(args, &mut index, arg)?;
                max_requests = value.parse().map_err(|_| {
                    Failure::usage(format!(
                        "--max-requests must be a positive integer, got {value:?}"
                    ))
                })?;
                if max_requests == 0 {
                    return Err(Failure::usage("--max-requests must be at least 1"));
                }
            }
            "--cache" => cache = PathBuf::from(take_value(args, &mut index, arg)?),
            "--out" => out = PathBuf::from(take_value(args, &mut index, arg)?),
            "--refresh" => refresh = true,
            "--offline" => offline = true,
            "--add-lists" => {
                add_lists.push(PathBuf::from(take_value(args, &mut index, arg)?))
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown update option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "catalog update takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }
    let report = decklight_catalog::feed::update(&decklight_catalog::feed::UpdateOptions {
        source,
        since,
        max_requests,
        cache,
        out,
        refresh,
        offline,
        add_lists,
    })?;
    if json {
        print_json(&report)?;
    } else {
        println!(
            "updated {} from {}: {} records ({} added, {} changed, {} unchanged, {} rejected)",
            report.out, report.source_id, report.records, report.added, report.changed,
            report.unchanged, report.rejected
        );
        println!(
            "requests {}, pages {}, rows {}, stopped {} (truncated {}, offline {}), content_sha256 {}",
            report.requests,
            report.pages,
            report.rows,
            report.stopped,
            report.truncated,
            report.offline,
            report.content_sha256
        );
    }
    Ok(())
}

fn cmd_prior(args: &[String]) -> Result<(), Failure> {
    let mut catalog_full: Option<PathBuf> = None;
    let mut from_lists: Vec<PathBuf> = Vec::new();
    let mut weights = PathBuf::from("config/catalog/prior-weights.json");
    let mut cards_db = PathBuf::from("third_party/BabelCDB");
    let mut scripts = PathBuf::from("third_party/CardScripts");
    let mut gauntlet: Option<PathBuf> = Some(PathBuf::from("decks/gauntlet"));
    let mut strings: Option<PathBuf> = Some(PathBuf::from("third_party/edopro-strings.conf"));
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => json |= arg == "--json",
            "--catalog-full" => {
                if catalog_full.is_some() {
                    return Err(Failure::usage("--catalog-full given more than once"));
                }
                catalog_full = Some(PathBuf::from(take_value(args, &mut index, arg)?));
            }
            "--from-lists" => from_lists.push(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--weights" => weights = PathBuf::from(take_value(args, &mut index, arg)?),
            "--cards-db" => cards_db = PathBuf::from(take_value(args, &mut index, arg)?),
            "--scripts" => scripts = PathBuf::from(take_value(args, &mut index, arg)?),
            "--gauntlet" => gauntlet = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--strings" => strings = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--out" => out = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown prior option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "catalog prior takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }
    let out = out.ok_or_else(|| Failure::usage("catalog prior needs --out DIR"))?;
    if catalog_full.is_some() && !from_lists.is_empty() {
        return Err(Failure::usage(
            "give either --catalog-full or --from-lists, not both",
        ));
    }
    let report = decklight_catalog::prior::build(&PriorOptions {
        catalog_full,
        from_lists,
        weights,
        cards_db,
        scripts,
        gauntlet,
        strings,
        out,
    })?;
    if json {
        print_json(&report)?;
    } else {
        decklight_catalog::prior::print(&report);
    }
    if !report.alarms.is_empty() {
        return Err(Failure::integrity(format!(
            "prior report tripped {} alarm(s): {}",
            report.alarms.len(),
            report.alarms.join("; ")
        )));
    }
    Ok(())
}

fn output_location(path: &Path) -> Result<PathBuf, Failure> {
    let invalid = |e: std::io::Error| Failure::usage(format!("cannot resolve {}: {e}", path.display()));
    if path.exists() {
        if !path.is_file() {
            return Err(Failure::usage(format!("{} is not a file", path.display())));
        }
        return path.canonicalize().map_err(invalid);
    }
    let name = path.file_name().ok_or_else(|| Failure::usage("export path needs a file name"))?;
    let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
    Ok(parent.canonicalize().map_err(invalid)?.join(name))
}

fn write_file(path: &Path, bytes: &[u8], force: bool) -> Result<(), Failure> {
    if path.exists() && !force {
        return Err(Failure::usage(format!(
            "{} already exists (pass --force to overwrite)",
            path.display()
        )));
    }
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    if !force {
        options.create_new(true);
    }
    let mut file = options
        .open(path)
        .map_err(|e| Failure::usage(format!("cannot write {}: {e}", path.display())))?;
    file.write_all(bytes)
        .map_err(|e| Failure::usage(format!("cannot write {}: {e}", path.display())))
}

// ---------------------------------------------------------------------------------------------
// deck draft

fn cmd_draft(args: &[String]) -> Result<(), Failure> {
    let common = parse_common(args)?;
    let mut base_spec: Option<String> = None;
    let mut changes_path: Option<PathBuf> = None;
    let mut expect: Option<String> = None;
    let mut ydk_path: Option<PathBuf> = None;
    let mut store_dir = PathBuf::from("decks/user");
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, arg)?;
            }
            "--base" => {
                if base_spec.is_some() {
                    return Err(Failure::usage("--base given more than once"));
                }
                base_spec = Some(take_value(args, &mut index, arg)?);
            }
            "--changes" => {
                if changes_path.is_some() {
                    return Err(Failure::usage("--changes given more than once"));
                }
                changes_path = Some(PathBuf::from(take_value(args, &mut index, arg)?));
            }
            "--expect-list-sha256" => {
                if expect.is_some() {
                    return Err(Failure::usage("--expect-list-sha256 given more than once"));
                }
                expect = Some(take_value(args, &mut index, arg)?);
            }
            "--ydk" => {
                if ydk_path.is_some() {
                    return Err(Failure::usage("--ydk given more than once"));
                }
                ydk_path = Some(PathBuf::from(take_value(args, &mut index, arg)?));
            }
            "--store" => {
                store_dir = PathBuf::from(take_value(args, &mut index, arg)?);
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown draft option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "deck draft takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }

    let spec = base_spec.ok_or_else(|| {
        Failure::usage("deck draft needs --base empty|catalog:<id>|ydk:<path>")
    })?;
    let changes_path = changes_path
        .ok_or_else(|| Failure::usage("deck draft needs --changes PATH"))?;
    if let Some(expect) = &expect {
        check_sha256("--expect-list-sha256", expect)?;
    }
    let changes_text = fs::read_to_string(&changes_path)
        .map_err(|e| Failure::usage(format!("cannot read {}: {e}", changes_path.display())))?;
    let changes_value: serde_json::Value = serde_json::from_str(&changes_text).map_err(|e| {
        Failure::usage(format!("{}: invalid JSON: {e}", changes_path.display()))
    })?;
    let changes = Change::parse_all(&changes_value)?;

    let (base, catalog_path) = resolve_base(&spec, &common, &store_dir)?;
    let mut result = decklight_catalog::draft(&base, &changes, expect.as_deref())?;

    if let Some(path) = &ydk_path {
        check_draft_output(path, &base, &changes_path, catalog_path.as_deref(), &store_dir)?;
        let text = result.ydk();
        write_file(path, text.as_bytes(), false)?;
        let lossy = match result.verify_draft_export(&text) {
            Ok(lossy) => lossy,
            Err(error) => {
                let _ = fs::remove_file(path);
                return Err(error.into());
            }
        };
        let written = fs::read(path).map_err(|e| {
            let _ = fs::remove_file(path);
            Failure::usage(format!("cannot re-read {}: {e}", path.display()))
        })?;
        if written != text.as_bytes() {
            let _ = fs::remove_file(path);
            return Err(Failure::integrity(format!(
                "{} does not hold the canonical draft after writing",
                path.display()
            )));
        }
        let ydk_sha256 = result.ydk_sha256();
        result.export = Some(DraftExport {
            path: path.display().to_string(),
            ydk_sha256,
            verified: true,
            lossy_sections: lossy,
        });
    }

    if common.json {
        print_json(&result)?;
    } else {
        print_draft(&result);
    }
    Ok(())
}

fn check_sha256(flag: &str, value: &str) -> Result<(), Failure> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Failure::usage(format!(
            "{flag} must be 64 hexadecimal characters, got {value:?}"
        )));
    }
    Ok(())
}

fn resolve_base(
    spec: &str,
    common: &Common,
    store_dir: &Path,
) -> Result<(BaseContent, Option<PathBuf>), Failure> {
    if spec == "empty" {
        return Ok((decklight_catalog::empty_base(), None));
    }
    if let Some(id) = spec.strip_prefix("catalog:") {
        if id.is_empty() {
            return Err(Failure::usage("--base catalog: needs a record id"));
        }
        let catalog = load(common)?;
        let base = catalog.base_content(id)?;
        return Ok((base, Some(common.catalog.clone())));
    }
    if let Some(key) = spec.strip_prefix("saved:") {
        if key.is_empty() {
            return Err(Failure::usage("--base saved: needs a saved deck id or unique name"));
        }
        let base = cli_decks::saved_base_for_draft(store_dir, key)?;
        return Ok((base, None));
    }
    if let Some(path) = spec.strip_prefix("ydk:") {
        if path.is_empty() {
            return Err(Failure::usage("--base ydk: needs a path"));
        }
        let base = decklight_catalog::ydk_base(Path::new(path))?;
        return Ok((base, None));
    }
    Err(Failure::usage(format!(
        "--base must be empty, catalog:<id>, saved:<id|name> or ydk:<path>, got {spec:?}"
    )))
}

fn is_saved_deck_path(path: &Path) -> bool {
    let parts: Vec<String> = path
        .components()
        .filter_map(|part| part.as_os_str().to_str().map(str::to_string))
        .collect();
    parts
        .windows(2)
        .any(|pair| pair[0] == "decks" && pair[1] == "user")
}

fn check_draft_output(
    path: &Path,
    base: &BaseContent,
    changes: &Path,
    catalog: Option<&Path>,
    store_dir: &Path,
) -> Result<(), Failure> {
    if is_saved_deck_path(path) {
        return Err(Failure::usage(format!(
            "{} is inside decks/user; draft export never writes the saved-deck store",
            path.display()
        )));
    }
    let output = output_location(path)?;
    if is_saved_deck_path(&output) {
        return Err(Failure::usage(format!(
            "{} resolves inside decks/user; draft export never writes the saved-deck store",
            path.display()
        )));
    }
    if let BaseIdentity::Ydk { path: base_path, .. } = &base.identity {
        let base_path = PathBuf::from(base_path);
        if let Ok(base_canonical) = base_path.canonicalize()
            && output == base_canonical
        {
            return Err(Failure::usage(format!(
                "{} must be separate from the base YDK",
                path.display()
            )));
        }
    }
    if let BaseIdentity::Saved { id, .. } = &base.identity
        && let Ok(store_canonical) = store_dir.canonicalize()
    {
        if output.starts_with(&store_canonical) {
            return Err(Failure::usage(format!(
                "{} is inside the saved-deck store {}; draft export never writes the store",
                path.display(),
                store_canonical.display()
            )));
        }
        if output == store_canonical.join(format!("{id}.ydk")) {
            return Err(Failure::usage(format!(
                "{} must be separate from the saved deck it drafts",
                path.display()
            )));
        }
    }
    let changes_canonical = changes.canonicalize().map_err(|e| {
        Failure::usage(format!("cannot resolve {}: {e}", changes.display()))
    })?;
    if output == changes_canonical {
        return Err(Failure::usage(format!(
            "{} must be separate from the changes file",
            path.display()
        )));
    }
    if let Some(catalog) = catalog {
        let catalog_canonical = catalog.canonicalize().map_err(|e| {
            Failure::usage(format!("cannot resolve {}: {e}", catalog.display()))
        })?;
        if output == catalog_canonical {
            return Err(Failure::usage(format!(
                "{} must be separate from the input catalog",
                path.display()
            )));
        }
    }
    if path.exists() {
        return Err(Failure::usage(format!(
            "{} already exists; draft export never overwrites in this slice",
            path.display()
        )));
    }
    Ok(())
}

fn print_draft(result: &DraftResult) {
    let base = match &result.base {
        BaseIdentity::Empty { .. } => "an empty list".to_string(),
        BaseIdentity::Catalog { id, .. } => format!("catalogue record {id}"),
        BaseIdentity::Live { id, name, url, .. } => {
            format!("live tournament list {name} ({id}, {url})")
        }
        BaseIdentity::Saved { id, name, .. } => format!("saved deck {name} ({id})"),
        BaseIdentity::Ydk { path, .. } => format!("local YDK {path}"),
    };
    println!("draft from {base}");
    println!("base list_sha256: {}", result.base_list_sha256);
    println!("list_sha256: {}", result.list_sha256);
    for name in SECTIONS {
        let section = result.sections.get(name).expect("known section");
        let count = result
            .counts
            .get(name)
            .map(|count| count.to_string())
            .unwrap_or_else(|| "unknown".into());
        println!("{name}: {} ({count} cards)", section.state.as_str());
    }
    if result.diff.cards.is_empty() && result.diff.sections.is_empty() {
        println!("diff: no changes");
    } else {
        println!("diff:");
        for entry in &result.diff.cards {
            println!(
                "  {} {} from {} to {}",
                entry.section, entry.code, entry.from, entry.to
            );
        }
        for entry in &result.diff.sections {
            println!(
                "  {} section {} -> {}",
                entry.section,
                entry.from.as_str(),
                entry.to.as_str()
            );
        }
    }
    println!(
        "validation: {} ({} problem{})",
        result.validation.ruleset,
        result.validation.problems.len(),
        if result.validation.problems.len() == 1 { "" } else { "s" }
    );
    for problem in &result.validation.problems {
        println!("  - {}: {}", problem.kind, problem.text);
    }
    println!(
        "coverage: banlist {}, aliases {}, names {}, card types {}, section types {}",
        result.validation.coverage.banlist,
        result.validation.coverage.aliases,
        result.validation.coverage.names,
        result.validation.coverage.card_types,
        result.validation.coverage.section_types
    );
    println!("This is structural validation, not current tournament legality.");
    if let Some(export) = &result.export {
        println!(
            "wrote {} (ydk_sha256 {}, verified)",
            export.path, export.ydk_sha256
        );
        for name in &export.lossy_sections {
            println!(
                "warning: {name} was absent in the base; the .ydk writes an empty section"
            );
        }
    }
}
