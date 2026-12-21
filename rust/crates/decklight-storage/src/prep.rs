//! Packaged asset upgrade: one entry point used by the Tauri app at startup and by isolated-root tests.
//!
//! The app embeds one archive per asset unit (`scripts/app/build_app_assets.py`). Before a stale unit is
//! unpacked, the paths it owns are renamed into `<root>/.trash/<relative path>` — one rename, never a recursive
//! delete in the startup path. User studies are the exception: they live outside every shipped unit in
//! `user/primers/studied`, so anything user-created in the live `data/primers/studied` tree or already displaced
//! into `.trash/data/primers*` is durably recovered before a primer replacement or a Trash purge. Only then is
//! `.trash` removed. If recovery fails, replacement does not start and the Trash stays with its location reported.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::policy;

/// The user's lasting study output; never part of a shipped unit and never touched by replacement.
pub const USER_PRIMERS: &str = "user/primers/studied";
/// The live tree a stale `primers` unit replaces.
pub const LIVE_PRIMERS: &str = "data/primers/studied";
/// Trees the old single archive owned (before per-unit unpacking), removed once when an existing install upgrades.
/// Everything else under the root is the user's (records, packs, card images, rooms, settings) and survives updates.
pub const LEGACY_TREES: [&str; 7] =
    ["web", "third_party", "data/cache/onnx", "data/cards/emb", "decks", "src", "data/primers"];
/// The old single archive's bundled deck trees. `decks/user` is the player's data and survives a migration.
pub const LEGACY_DECK_TREES: [&str; 3] = ["decks/pool", "decks/gauntlet", "decks/newcards"];

/// The startup stage a unit belongs to. `Shell` is the client (served first); `Library` is everything the engine,
/// the deck catalog and the lobby need; `Bot` is the product's belief data and the raw opponent's prior, unpacked by
/// the background loader after the client can connect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Shell,
    Library,
    Bot,
}

impl Phase {
    pub fn key(self) -> &'static str {
        match self {
            Phase::Shell => "shell",
            Phase::Library => "library",
            Phase::Bot => "bot",
        }
    }
}

/// One embedded archive and the paths it owns.
pub struct Unit<'a> {
    pub name: &'a str,
    pub id: &'a str,
    pub phase: Phase,
    /// Paths this unit owns, renamed into `.trash` before it is unpacked again.
    pub remove: &'a [&'a str],
    /// Paths that must exist once this unit is in place (checked after unpacking it, and for a skipped unit too).
    pub required: &'a [&'a str],
    pub archive: &'a [u8],
}

/// Which units one call works on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    All,
    Phase(Phase),
    /// Recover displaced primers and purge `.trash` only; no unit is checked or unpacked (the loader's final step).
    CleanupOnly,
}

/// One call of [`prepare`]: unpack the selected units, optionally migrate a legacy install, and optionally purge
/// `.trash` at the end.
#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub selection: Selection,
    pub migrated: bool,
    /// Written to `<root>/.assets_id` after the migration decision, before a caller reads it.
    pub assets_id: Option<&'a str>,
    /// Purge the rest of `.trash` after this call. The primer recovery runs first regardless.
    pub purge_trash: bool,
}

#[derive(Debug, Default)]
pub struct Report {
    pub unpacked: Vec<String>,
    pub skipped: usize,
    /// User primer files written or merged into [`USER_PRIMERS`].
    pub recovered: Vec<String>,
    /// Ambiguous or differing versions kept under `user/primers/studied/.conflicts/`.
    pub conflicts: Vec<String>,
    /// True when a displaced file was preserved without a shipped baseline to compare it with.
    pub ambiguous: bool,
    pub trash_purged: bool,
    /// A Trash purge failure; preparation itself succeeded and the Trash is kept.
    pub trash_error: Option<String>,
}

fn fail(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Other, reason.into())
}

/// Is this unit stale? `migrated` is the one-time upgrade from the old single archive (`.assets_id`, no `.assets/`
/// markers): every unit is stale once then.
pub fn is_stale(unit: &Unit<'_>, marker: impl Fn(&str) -> Option<String>, migrated: bool) -> bool {
    migrated || marker(unit.name).as_deref().map(str::trim) != Some(unit.id)
}

/// The first required path that is not there, for a fail-loud startup check.
pub fn first_missing<'a>(required: &'a [&'a str], exists: impl Fn(&str) -> bool) -> Option<&'a str> {
    required.iter().copied().find(|rel| !exists(rel))
}

/// Unpack the requested units, recovering user primers before any primer replacement and before a Trash purge.
/// `progress` is called with the same lines the app showed before (the gate's startup message or the loader's).
pub fn prepare(
    root: &Path,
    units: &[Unit<'_>],
    options: &Options<'_>,
    mut progress: impl FnMut(String),
) -> io::Result<Report> {
    let mut report = Report::default();
    let shipped = shipped_primers(units)?;
    match recover_primers(root, shipped.as_ref()) {
        Ok(recovery) => {
            report.recovered = recovery.recovered;
            report.conflicts = recovery.conflicts;
            report.ambiguous = recovery.ambiguous;
        }
        Err(e) => {
            return Err(fail(format!(
                "user primers could not be recovered into {}: {e}; {} is kept and asset replacement did not start",
                root.join(USER_PRIMERS).display(),
                root.join(".trash").display()
            )));
        }
    }

    let marker_dir = root.join(".assets");
    if options.selection != Selection::CleanupOnly {
        policy::create_dir(&marker_dir)?;
        if options.migrated {
            for tree in LEGACY_TREES {
                if tree == "decks" {
                    for sub in LEGACY_DECK_TREES {
                        move_to_trash(root, &root.join(sub))?;
                    }
                } else {
                    move_to_trash(root, &root.join(tree))?;
                }
            }
        }
        if let Some(id) = options.assets_id {
            fs::write(root.join(".assets_id"), id)?;
        }
    }

    let marker = |name: &str| fs::read_to_string(marker_dir.join(format!("{name}.id"))).ok();
    for unit in units {
        match options.selection {
            Selection::All => {}
            Selection::Phase(phase) if unit.phase == phase => {}
            Selection::Phase(_) | Selection::CleanupOnly => continue,
        }
        if !is_stale(unit, &marker, options.migrated) {
            report.skipped += 1;
            check_unit(root, unit)?;
            continue;
        }
        progress(format!("Unpacking {}…", unit.name));
        for rel in unit.remove {
            move_to_trash(root, &root.join(rel))?;
        }
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(unit.archive));
        let mut entries = 0usize;
        for entry in archive.entries().map_err(|e| fail(format!("{}: {e}", unit.name)))? {
            let mut entry = entry.map_err(|e| fail(format!("{}: {e}", unit.name)))?;
            if !entry.unpack_in(root).map_err(|e| fail(format!("{}: {e}", unit.name)))? {
                return Err(fail(format!("{}: archive entry outside the data dir: {:?}", unit.name, entry.path())));
            }
            entries += 1;
            if entries % 2000 == 0 {
                progress(format!("Unpacking {}… {entries} files", unit.name));
            }
        }
        fs::write(marker_dir.join(format!("{}.id", unit.name)), unit.id)?;
        report.unpacked.push(unit.name.to_owned());
        check_unit(root, unit)?;
    }

    if options.purge_trash {
        let trash = root.join(".trash");
        match fs::symlink_metadata(&trash) {
            Ok(_) => match fs::remove_dir_all(&trash) {
                Ok(()) => report.trash_purged = true,
                Err(e) => report.trash_error = Some(format!("{}: {e}", trash.display())),
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => report.trash_error = Some(format!("{}: {e}", trash.display())),
        }
    }
    Ok(report)
}

/// Check a unit's own required paths. Called after unpacking it and for a skipped unit too: a marker can exist while
/// the files are gone. Failing here is loud, never a half-working app.
fn check_unit(root: &Path, unit: &Unit<'_>) -> io::Result<()> {
    match first_missing(unit.required, |rel| root.join(rel).exists()) {
        None => Ok(()),
        Some(rel) => Err(fail(format!(
            "the {} data is missing {rel}; delete {} to have it unpacked again",
            unit.name,
            root.join(".assets").join(format!("{}.id", unit.name)).display()
        ))),
    }
}

/// Rename an old tree/file out of the way (one rename, instant) instead of deleting it in the startup path.
fn move_to_trash(root: &Path, path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(fail(format!("{}: {e}", path.display()))),
    }
    let trash = root.join(".trash");
    policy::create_dir(&trash)?;
    let rel = path.strip_prefix(root).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let mut destination = trash.join(rel);
    let mut n = 0usize;
    while fs::symlink_metadata(&destination).is_ok() {
        n += 1;
        let mut name = rel.as_os_str().to_os_string();
        name.push(format!(".{n}"));
        destination = trash.join(name);
    }
    if let Some(parent) = destination.parent() {
        policy::create_dir(parent)?;
    }
    fs::rename(path, &destination).map_err(|e| fail(format!("{} -> {}: {e}", path.display(), destination.display())))
}

struct Recovery {
    recovered: Vec<String>,
    conflicts: Vec<String>,
    ambiguous: bool,
}

/// Every file under the studied tree of the shipped `primers` unit: relative path (from the studied tree) and digest.
fn shipped_primers(units: &[Unit<'_>]) -> io::Result<Option<BTreeMap<String, [u8; 32]>>> {
    let Some(unit) = units.iter().find(|unit| unit.name == "primers") else { return Ok(None) };
    let prefix = format!("{LIVE_PRIMERS}/");
    let mut manifest = BTreeMap::new();
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(unit.archive));
    for entry in archive.entries().map_err(|e| fail(format!("primers archive: {e}")))? {
        let mut entry = entry.map_err(|e| fail(format!("primers archive: {e}")))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path().map_err(|e| fail(format!("primers archive: {e}")))?.to_path_buf();
        let Some(rel) = relative(&path) else { continue };
        let Some(key) = rel.strip_prefix(&prefix) else { continue };
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).map_err(|e| fail(format!("primers archive: {e}")))?;
        manifest.insert(key.to_owned(), Sha256::digest(&bytes).into());
    }
    Ok(Some(manifest))
}

/// A path made only of normal components, joined with `/`; `None` for anything else (absolute, `..`, empty).
fn relative(path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        let Component::Normal(part) = component else { return None };
        parts.push(part.to_str()?);
    }
    if parts.is_empty() { None } else { Some(parts.join("/")) }
}

/// Recover user-created primer files before any replacement or purge. `shipped` is the `primers` unit's manifest of
/// relative paths and digests; a file that differs or is absent there is the user's.
fn recover_primers(root: &Path, shipped: Option<&BTreeMap<String, [u8; 32]>>) -> io::Result<Recovery> {
    let mut recovery = Recovery { recovered: Vec::new(), conflicts: Vec::new(), ambiguous: false };
    let user_dir = root.join(USER_PRIMERS);

    let live = root.join(LIVE_PRIMERS);
    if live.is_dir() {
        recover_tree(root, &live, &user_dir, "live", shipped, &mut recovery)?;
    }

    // A stale unit's tree was renamed to `.trash/data/primers/studied`; the old single archive's whole tree to
    // `.trash/data/primers`; a collision appends `.N` to the destination, so `.trash/data/primers.1/studied` and
    // `.trash/data/primers/studied.1` are both possible. Inspect every such studied tree.
    let trash_data = root.join(".trash").join("data");
    let mut roots = BTreeSet::new();
    match fs::read_dir(&trash_data) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|e| fail(format!("{}: {e}", trash_data.display())))?;
                let name = entry.file_name();
                if !name.to_string_lossy().starts_with("primers") {
                    continue;
                }
                let path = entry.path();
                if !is_dir(&path)? {
                    continue;
                }
                studied_dirs(&path, &mut roots)?;
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(fail(format!("{}: {e}", trash_data.display()))),
    }
    // Shallowest first keeps a plain tree ahead of a suffixed collision of the same files.
    let mut roots: Vec<_> = roots.into_iter().collect();
    roots.sort_by_key(|path| path.components().count());
    for studied in roots {
        let tag = conflict_tag(root, &studied);
        recover_tree(root, &studied, &user_dir, &tag, shipped, &mut recovery)?;
    }
    Ok(recovery)
}

fn is_dir(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(meta.is_dir()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(fail(format!("{}: {e}", path.display()))),
    }
}

/// Directories named `studied` or `studied.<n>` anywhere under a displaced primer tree.
fn studied_dirs(dir: &Path, found: &mut BTreeSet<PathBuf>) -> io::Result<()> {
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if name == "studied" || name.starts_with("studied.") {
        found.insert(dir.to_owned());
    }
    for entry in fs::read_dir(dir).map_err(|e| fail(format!("{}: {e}", dir.display())))? {
        let entry = entry.map_err(|e| fail(format!("{}: {e}", dir.display())))?;
        let path = entry.path();
        if is_dir(&path)? {
            studied_dirs(&path, found)?;
        }
    }
    Ok(())
}

fn recover_tree(
    root: &Path,
    studied: &Path,
    user_dir: &Path,
    tag: &str,
    shipped: Option<&BTreeMap<String, [u8; 32]>>,
    recovery: &mut Recovery,
) -> io::Result<()> {
    let mut files = Vec::new();
    walk_files(studied, &mut files)?;
    files.sort();
    for file in files {
        let rel = file.strip_prefix(studied).map_err(|e| fail(format!("{}: {e}", file.display())))?;
        let Some(rel) = relative(rel) else { return Err(fail(format!("{}: unscoped path", file.display()))) };
        // Study scratch and atomic-write leftovers are transient, not user output.
        if rel == "scratch" || rel.starts_with("scratch/") || rel.ends_with(".tmp") {
            continue;
        }
        let bytes = fs::read(&file).map_err(|e| fail(format!("{}: {e}", file.display())))?;
        match shipped {
            Some(manifest) => match manifest.get(&rel) {
                Some(digest) if *digest == <[u8; 32]>::from(Sha256::digest(&bytes)) => continue,
                Some(_) => preserve(root, user_dir, &rel, &bytes, tag, recovery)?,
                None => preserve(root, user_dir, &rel, &bytes, tag, recovery)?,
            },
            None => {
                // No baseline (a caller that did not carry the primers unit): keep everything, report ambiguity.
                recovery.ambiguous = true;
                preserve(root, user_dir, &rel, &bytes, tag, recovery)?;
            }
        }
    }
    Ok(())
}

fn walk_files(dir: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<_> =
        fs::read_dir(dir).map_err(|e| fail(format!("{}: {e}", dir.display())))?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_dir() => walk_files(&path, files)?,
            Ok(meta) if meta.is_file() => files.push(path),
            Ok(_) => {} // symlinks and special files are not user study output
            Err(e) => return Err(fail(format!("{}: {e}", path.display()))),
        }
    }
    Ok(())
}

/// Write one recovered file into the user tree. A differing existing file is kept and the recovered version goes to
/// `.conflicts/<tag>/` (both survive); `primers.json` is merged entry by entry and its raw source kept on difference.
fn preserve(
    root: &Path,
    user_dir: &Path,
    rel: &str,
    bytes: &[u8],
    tag: &str,
    recovery: &mut Recovery,
) -> io::Result<()> {
    let destination = user_dir.join(rel);
    match fs::symlink_metadata(&destination) {
        Ok(meta) if meta.is_file() => {
            let existing = fs::read(&destination).map_err(|e| fail(format!("{}: {e}", destination.display())))?;
            if existing == bytes {
                return Ok(());
            }
            if rel == "primers.json" && merge_primers(&destination, &existing, bytes)? {
                recovery.recovered.push(format!("{rel} (merged)"));
            }
            let conflict = conflict_path(user_dir, tag, rel);
            write_atomic(&conflict, bytes)?;
            recovery
                .conflicts
                .push(conflict.strip_prefix(root).unwrap_or(&conflict).display().to_string());
        }
        Ok(_) => return Err(fail(format!("{} is not a regular file", destination.display()))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if let Some(parent) = destination.parent() {
                policy::create_dir(parent)?;
            }
            write_atomic(&destination, bytes)?;
            recovery.recovered.push(rel.to_owned());
        }
        Err(e) => return Err(fail(format!("{}: {e}", destination.display()))),
    }
    Ok(())
}

/// Union `source` into the user's own `primers.json`. Existing deck entries win, missing ones are added, and the
/// negation counters take the larger value so a repeated recovery of the same snapshot does not double-count.
fn merge_primers(destination: &Path, existing: &[u8], source: &[u8]) -> io::Result<bool> {
    let (Ok(mut user), Ok(flagged)) =
        (serde_json::from_slice::<serde_json::Value>(existing), serde_json::from_slice::<serde_json::Value>(source))
    else {
        return Ok(false);
    };
    let (Some(src_decks), Some(src_neg)) = (
        flagged.get("decks").and_then(serde_json::Value::as_object),
        flagged.get("negated_by").and_then(serde_json::Value::as_object),
    ) else {
        return Ok(false);
    };
    {
        let Some(user_decks) = user.get_mut("decks").and_then(serde_json::Value::as_object_mut) else {
            return Ok(false);
        };
        for (hash, entry) in src_decks {
            user_decks.entry(hash.clone()).or_insert_with(|| entry.clone());
        }
    }
    {
        let Some(user_neg) = user.get_mut("negated_by").and_then(serde_json::Value::as_object_mut) else {
            return Ok(false);
        };
        for (card, victims) in src_neg {
            let Some(victims) = victims.as_object() else { continue };
            let slot = user_neg.entry(card.clone()).or_insert_with(|| serde_json::json!({}));
            let Some(slot) = slot.as_object_mut() else { continue };
            for (victim, count) in victims {
                let counted = count.as_i64().unwrap_or_default();
                let previous = slot.get(victim).and_then(serde_json::Value::as_i64).unwrap_or_default();
                slot.insert(victim.clone(), serde_json::json!(previous.max(counted)));
            }
        }
    }
    let mut text = serde_json::to_vec(&user).map_err(io::Error::from)?;
    text.push(b'\n');
    write_atomic(destination, &text)?;
    Ok(true)
}

fn conflict_path(user_dir: &Path, tag: &str, rel: &str) -> PathBuf {
    let base = user_dir.join(".conflicts").join(tag).join(rel);
    if fs::symlink_metadata(&base).is_err() {
        return base;
    }
    let mut n = 1usize;
    loop {
        let mut name = base.as_os_str().to_os_string();
        name.push(format!(".{n}"));
        let candidate = PathBuf::from(name);
        if fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
        n += 1;
    }
}

fn conflict_tag(root: &Path, studied: &Path) -> String {
    let rel = studied.strip_prefix(root).unwrap_or(studied);
    let tag: String = rel
        .to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' })
        .collect();
    tag.trim_matches('-').to_owned()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| fail(format!("{} has no parent", path.display())))?;
    policy::create_dir(parent)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let temp = parent.join(format!("{name}.tmp-{}", std::process::id()));
    let result = (|| {
        let mut file = File::create(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)?;
        policy::sync_dir(parent)
    })();
    if result.is_err() && temp.exists() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    const SHIPPED_JSON: &[u8] = br#"{"decks":{},"negated_by":{}}"#;
    const SHIPPED_DECK: &[u8] = b"#main\n1234\n";

    fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let encoder = GzEncoder::new(&mut out, Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            for (path, data) in entries {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, path, *data).unwrap();
            }
            builder.into_inner().unwrap().finish().unwrap();
        }
        out
    }

    /// A `primers` unit carrying the shipped baseline files.
    fn unit(blob: &[u8]) -> [Unit<'_>; 1] {
        [Unit {
            name: "primers",
            id: "shipped-1",
            phase: Phase::Library,
            remove: &[LIVE_PRIMERS],
            required: &[LIVE_PRIMERS],
            archive: blob,
        }]
    }

    fn root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("decklight-prep-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn write(root: &Path, rel: &str, bytes: &[u8]) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn read(root: &Path, rel: &str) -> Vec<u8> {
        fs::read(root.join(rel)).unwrap()
    }

    fn options(purge: bool) -> Options<'static> {
        Options { selection: Selection::All, migrated: false, assets_id: Some("assets-1"), purge_trash: purge }
    }

    #[test]
    fn interrupted_rename_recovery_happens_before_replacement_and_purge() {
        let root = root("rename");
        write(&root, "data/primers/studied/primers.json", br#"{"decks":{"u1":{"study":{}}},"negated_by":{}}"#);
        write(&root, "data/primers/studied/decks/user-only.ydk", b"#main\n9999\n");
        write(&root, "data/primers/studied/decks/study-shipped.ydk", SHIPPED_DECK);
        // The on-disk state of a process stopped right after the rename: the live tree is only in Trash.
        fs::create_dir_all(root.join(".trash/data/primers")).unwrap();
        fs::rename(root.join(LIVE_PRIMERS), root.join(".trash/data/primers/studied")).unwrap();

        // The re-run recovers the user files from Trash, replaces the tree and only then purges.
        let blob = archive(&[
            ("data/primers/studied/primers.json", SHIPPED_JSON),
            ("data/primers/studied/decks/study-shipped.ydk", SHIPPED_DECK),
        ]);
        let report = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap();
        assert!(report.trash_purged);
        assert_eq!(read(&root, "user/primers/studied/decks/user-only.ydk"), b"#main\n9999\n");
        let user: serde_json::Value =
            serde_json::from_slice(&read(&root, "user/primers/studied/primers.json")).unwrap();
        assert!(user["decks"].get("u1").is_some());
        // Shipped content is replaced in the live tree, not duplicated into the user's.
        assert!(!root.join("user/primers/studied/decks/study-shipped.ydk").exists());
        assert_eq!(read(&root, "data/primers/studied/decks/study-shipped.ydk"), SHIPPED_DECK);
        assert!(!root.join(".trash").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_unpack_recovers_on_the_next_run_before_purging() {
        let root = root("unpack");
        write(&root, "data/primers/studied/decks/user-only.ydk", b"#main\n42\n");
        let blob = archive(&[
            ("data/primers/studied/primers.json", SHIPPED_JSON),
            ("data/primers/studied/decks/study-shipped.ydk", SHIPPED_DECK),
        ]);
        // Replacement completes, then the required-path check fails: the run stops before cleanup, as a kill would.
        let needed = [LIVE_PRIMERS, "data/primers/studied/needed.txt"];
        let broken = [Unit { required: &needed, ..unit(&blob)[0] }];
        let err = prepare(&root, &broken, &options(false), |_| {}).unwrap_err();
        assert!(err.to_string().contains("needed.txt"), "{err}");
        assert!(root.join(".trash/data/primers/studied/decks/user-only.ydk").is_file());
        // The run's first step recovered the live user file before the replacement moved the tree to Trash.
        assert_eq!(read(&root, "user/primers/studied/decks/user-only.ydk"), b"#main\n42\n");

        // The re-run is a no-op for the unit but recovers the displaced file, then purges.
        let report = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap();
        assert_eq!(report.skipped, 1);
        assert_eq!(read(&root, "user/primers/studied/decks/user-only.ydk"), b"#main\n42\n");
        assert!(!root.join(".trash").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn suffixed_trash_collisions_all_recover() {
        let root = root("suffixed");
        write(&root, ".trash/data/primers/studied/decks/plain.ydk", b"#main\n1\n");
        write(&root, ".trash/data/primers/studied.1/decks/suffixed.ydk", b"#main\n2\n");
        write(&root, ".trash/data/primers.1/studied/decks/legacy.ydk", b"#main\n3\n");
        write(&root, ".trash/data/primers/studied/primers.json", br#"{"decks":{},"negated_by":{}}"#);
        let blob = archive(&[("data/primers/studied/primers.json", SHIPPED_JSON)]);
        let report = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap();
        assert!(report.trash_purged, "{:?}", report.trash_error);
        for (rel, body) in [
            ("user/primers/studied/decks/plain.ydk", b"#main\n1\n".as_slice()),
            ("user/primers/studied/decks/suffixed.ydk", b"#main\n2\n"),
            ("user/primers/studied/decks/legacy.ydk", b"#main\n3\n"),
        ] {
            assert_eq!(read(&root, rel), body, "{rel}");
        }
        assert!(!root.join(".trash").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn live_tree_user_file_survives_replacement() {
        let root = root("live");
        write(&root, "data/primers/studied/decks/user-only.ydk", b"#main\n777\n");
        let blob = archive(&[
            ("data/primers/studied/primers.json", SHIPPED_JSON),
            ("data/primers/studied/decks/study-shipped.ydk", SHIPPED_DECK),
        ]);
        let report = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap();
        assert!(report.trash_purged);
        assert_eq!(read(&root, "user/primers/studied/decks/user-only.ydk"), b"#main\n777\n");
        assert!(root.join("data/primers/studied/decks/study-shipped.ydk").is_file());
        assert!(!root.join("data/primers/studied/decks/user-only.ydk").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failed_recovery_keeps_the_trash_and_does_not_replace() {
        let root = root("failure");
        write(&root, "data/primers/studied/decks/user-only.ydk", b"#main\n5\n");
        // A directory where the recovered file must go makes the write fail.
        fs::create_dir_all(root.join("user/primers/studied/decks/user-only.ydk")).unwrap();
        let blob = archive(&[("data/primers/studied/primers.json", SHIPPED_JSON)]);
        let err = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap_err();
        assert!(err.to_string().contains(".trash"), "{err}");
        assert_eq!(read(&root, "data/primers/studied/decks/user-only.ydk"), b"#main\n5\n");
        assert!(!root.join(".assets/primers.id").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn upgrade_removes_a_pack_pin_the_previous_card_data_unit_shipped() {
        let root = root("upgrade-pin");
        // A 4006 install held the update pin and a populated pack store; 4007 ships stock card data only.
        write(&root, "config/app/pack_source.json", br#"{"url":"https://example.invalid/pack.zip","manifest_sha256":"abc"}"#);
        write(&root, "data/cards/packs/active.json", br#"{"id":"cards-old","sha256":"def"}"#);
        write(&root, "config/app/prebuilt_decks.txt", b"old\n");
        write(&root, ".assets/card-data.id", b"old-id\n");
        let blob = archive(&[("config/app/prebuilt_decks.txt", b"blue-eyes\n")]);
        let card_data = [Unit {
            name: "card-data",
            id: "new-release-id",
            phase: Phase::Library,
            // The new unit owns the pin path for removal without shipping it or requiring it.
            remove: &["config/app/prebuilt_decks.txt", "config/app/pack_source.json"],
            required: &["config/app/prebuilt_decks.txt"],
            archive: &blob,
        }];
        let report = prepare(&root, &card_data, &options(true), |_| {}).unwrap();
        assert_eq!(report.unpacked, vec!["card-data".to_string()]);
        assert!(report.trash_purged);
        assert!(!root.join("config/app/pack_source.json").exists(), "the old update pin is removed");
        assert_eq!(read(&root, "config/app/prebuilt_decks.txt"), b"blue-eyes\n");
        assert_eq!(read(&root, "data/cards/packs/active.json"), br#"{"id":"cards-old","sha256":"def"}"#);
        assert_eq!(read(&root, ".assets/card-data.id"), b"new-release-id");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn differing_shared_files_keep_both_versions() {
        let root = root("conflict");
        write(&root, "user/primers/studied/primers.json", br#"{"decks":{"u1":{"study":{"games":2}}},"negated_by":{}}"#);
        write(&root, "data/primers/studied/primers.json", br#"{"decks":{"u1":{"study":{"games":9}},"u2":{"study":{}}},"negated_by":{}}"#);
        write(&root, "data/primers/studied/decks/same.ydk", b"#main\n8\n");
        write(&root, "user/primers/studied/decks/same.ydk", b"#main\n9\n");
        let blob = archive(&[("data/primers/studied/primers.json", SHIPPED_JSON)]);
        let report = prepare(&root, &unit(&blob), &options(true), |_| {}).unwrap();
        let user: serde_json::Value =
            serde_json::from_slice(&read(&root, "user/primers/studied/primers.json")).unwrap();
        assert_eq!(user["decks"]["u1"]["study"]["games"], 2, "the user's entry wins");
        assert!(user["decks"].get("u2").is_some(), "the recovered entry is merged in");
        assert_eq!(read(&root, "user/primers/studied/decks/same.ydk"), b"#main\n9\n");
        assert!(!report.conflicts.is_empty());
        let conflicts = fs::read_dir(root.join("user/primers/studied/.conflicts")).unwrap().count();
        assert!(conflicts > 0);
        fs::remove_dir_all(root).unwrap();
    }
}

