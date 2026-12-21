//! Versioned card packs (A5): a zip with a manifest, verified on load, activated atomically and rolled back
//! to the previous pack when the active one is bad.
//!
//! Layout of a pack:
//! `manifest.json`, `cards.cdb`, `script/*.lua`, `strings.conf`, `emb.npz`, `lua_desc.npz`, and (format `/2`,
//! required) the opponent-deck prior under `decks/prior/`. The directory is directly usable as an extra card dir
//! (`default_cdbs` / `index_scripts`); a `/2` pack's prior is what the product's belief worlds draw from.
//!
//! Format `/1` packs stay loadable: their prior is the unit embedded in the app, so an installed pack is never
//! invalidated by this change. A `/2` pack without a `decks` block is refused (no optional-silent path).

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const FORMAT: &str = "decklight.cardpack/2";
/// The previous format: no `decks` block; its prior is the app's embedded unit.
pub const FORMAT_V1: &str = "decklight.cardpack/1";
/// The prior directory a `/2` pack carries (`decks/prior/*.ydk`, `weights.json`, `SOURCES.json`,
/// `catalog.shipped.json`).
pub const DECKS_PRIOR: &str = "decks/prior";
pub const DECKS_CATALOG: &str = "catalog.shipped.json";
/// The pack member directory of the per-locale card-text tables (`locale/<tag>/texts.cdb`).
pub const LOCALES_DIR: &str = crate::locale::LOCALES_DIR;
pub const TEXTS_FILE: &str = crate::locale::TEXTS_FILE;
pub const MANIFEST: &str = "manifest.json";
pub const MAX_PACK_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_PACK_UNCOMPRESSED: u64 = 1024 * 1024 * 1024;
pub const MAX_PACK_ENTRIES: usize = 10_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeckBlock {
    /// Every file under `decks/prior/`, counted.
    pub files: usize,
    /// SHA-256 over `name\0sha256\n` of those files, sorted by name (the builder's `prior_block`).
    pub content_sha256: String,
    /// SHA-256 of `decks/prior/catalog.shipped.json` (the unit's shipped catalogue).
    pub catalog_sha256: String,
}

/// One per-locale card-text table (`locale/<tag>/texts.cdb`), as the builder's `locale_block` names it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocaleEntry {
    pub tag: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// The manifest `locales` block (plan `docs/plans/i18n.md` §6): every per-locale card-text table in the pack,
/// counted and hashed. Optional: a pack built without locale tables has none (`None`), and a `/1` pack never has
/// one. When present, every listed table is verified and opened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalesBlock {
    /// Number of tables (not card rows): `files.len()`.
    pub count: usize,
    /// SHA-256 over `tag\0sha256\n`, sorted by tag (the builder's `locale_block`).
    pub content_sha256: String,
    #[serde(default)]
    pub files: Vec<LocaleEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub id: String,
    #[serde(default)]
    pub created: String,
    #[serde(default)]
    pub base: serde_json::Value,
    #[serde(default)]
    pub counts: serde_json::Value,
    #[serde(default)]
    pub codes: Vec<u32>,
    #[serde(default)]
    pub files: Vec<FileEntry>,
    /// Required by format `/2`, ignored by `/1`.
    #[serde(default)]
    pub decks: Option<DeckBlock>,
    /// Optional: the per-locale card-text tables (`locale/<tag>/texts.cdb`).
    #[serde(default)]
    pub locales: Option<LocalesBlock>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Marker {
    pub id: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackStatus {
    pub state: String,
    pub id: Option<String>,
    pub sha256: Option<String>,
    pub created: Option<String>,
    pub cards: u64,
    pub scripts: u64,
    pub strings: u64,
    pub embeddings: u64,
    pub lua_desc: u64,
    pub previous_id: Option<String>,
    pub message: Option<String>,
    pub alerts: Vec<String>,
    pub restart_required: bool,
}

#[derive(Debug)]
pub struct Resolved {
    pub status: PackStatus,
    pub dir: Option<PathBuf>,
    pub manifest: Option<Manifest>,
}

impl Resolved {
    fn stock(alerts: Vec<String>) -> Resolved {
        Resolved {
            status: PackStatus {
                state: "stock".into(),
                alerts,
                ..PackStatus::default()
            },
            dir: None,
            manifest: None,
        }
    }
}

pub struct PackStore {
    root: PathBuf,
}

fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(sha256_bytes(&data))
}

fn safe_rel(path: &str) -> Result<PathBuf, String> {
    let p = Path::new(path);
    if p.is_absolute() || path.is_empty() {
        return Err(format!("unsafe path {path:?}"));
    }
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(part) => out.push(part),
            _ => return Err(format!("unsafe path {path:?}")),
        }
    }
    Ok(out)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && id != "."
        && id != ".."
        && id != "active.json"
        && id != "previous.json"
        && !id.starts_with(".staging-")
        && !id.starts_with("merged-")
}

fn table_cols(con: &rusqlite::Connection, table: &str) -> Result<BTreeSet<String>, String> {
    let mut st = con.prepare(&format!("PRAGMA table_info({table})")).map_err(|e| e.to_string())?;
    let rows = st.query_map([], |r| r.get::<_, String>(1)).map_err(|e| e.to_string())?;
    let mut out = BTreeSet::new();
    for row in rows {
        out.insert(row.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

fn parse_manifest(data: &[u8]) -> Result<Manifest, String> {
    let m: Manifest = serde_json::from_slice(data).map_err(|e| format!("manifest.json: {e}"))?;
    if m.format != FORMAT && m.format != FORMAT_V1 {
        return Err(format!("unsupported pack format {:?} (want {FORMAT} or {FORMAT_V1})", m.format));
    }
    if m.format == FORMAT && m.decks.is_none() {
        return Err(format!("pack {FORMAT} has no decks block (the opponent-deck prior is required)"));
    }
    if !valid_id(&m.id) {
        return Err(format!("invalid pack id {:?}", m.id));
    }
    let mut seen = BTreeSet::new();
    for f in &m.files {
        safe_rel(&f.path)?;
        if !seen.insert(f.path.clone()) {
            return Err(format!("duplicate file {:?}", f.path));
        }
        if f.sha256.len() != 64 || !f.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("bad sha256 for {:?}", f.path));
        }
    }
    if !seen.contains("cards.cdb") {
        return Err("pack has no cards.cdb".into());
    }
    let locale_prefix = format!("{LOCALES_DIR}/");
    let locale_paths: BTreeSet<&str> =
        seen.iter().filter(|p| p.starts_with(&locale_prefix)).map(String::as_str).collect();
    match &m.locales {
        None => {
            if !locale_paths.is_empty() {
                return Err(format!(
                    "pack ships {} file(s) under {LOCALES_DIR}/ but its manifest has no locales block",
                    locale_paths.len()
                ));
            }
        }
        Some(block) => {
            if block.count != block.files.len() {
                return Err(format!(
                    "locales block counts {} tables but lists {}",
                    block.count,
                    block.files.len()
                ));
            }
            if block.content_sha256.len() != 64
                || !block.content_sha256.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err("bad locales content_sha256".into());
            }
            let mut tags = BTreeSet::new();
            let mut listed_paths = BTreeSet::new();
            for e in &block.files {
                if !crate::locale::valid_tag(&e.tag) {
                    return Err(format!("invalid locale tag {:?}", e.tag));
                }
                if !tags.insert(e.tag.clone()) {
                    return Err(format!("duplicate locale tag {:?}", e.tag));
                }
                let want = format!("{LOCALES_DIR}/{}/{TEXTS_FILE}", e.tag);
                if e.path != want {
                    return Err(format!("locales block path {:?} != {want:?}", e.path));
                }
                safe_rel(&e.path)?;
                if e.sha256.len() != 64 || !e.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("bad sha256 for locale table {:?}", e.path));
                }
                let f = m
                    .files
                    .iter()
                    .find(|f| f.path == e.path)
                    .ok_or_else(|| format!("locales block lists {:?} but the pack's files do not", e.path))?;
                if f.size != e.size || !f.sha256.eq_ignore_ascii_case(&e.sha256) {
                    return Err(format!("locales block disagrees with the file entry for {:?}", e.path));
                }
                listed_paths.insert(e.path.as_str());
            }
            if listed_paths != locale_paths {
                return Err(format!(
                    "pack ships {} file(s) under {LOCALES_DIR}/ but the locales block lists {}",
                    locale_paths.len(),
                    listed_paths.len()
                ));
            }
        }
    }
    Ok(m)
}

fn walk_files(dir: &Path, base: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for ent in rd {
        let ent = ent.map_err(|e| format!("{}: {e}", dir.display()))?;
        let p = ent.path();
        let ft = ent.file_type().map_err(|e| format!("{}: {e}", p.display()))?;
        if ft.is_dir() {
            walk_files(&p, base, out)?;
        } else if ft.is_file() {
            let rel = p.strip_prefix(base).map_err(|e| e.to_string())?.to_path_buf();
            out.push(rel);
        }
    }
    Ok(())
}

/// The manifest entries under `decks/prior/`, in path order.
fn deck_entries(manifest: &Manifest) -> Vec<&FileEntry> {
    let mut out: Vec<&FileEntry> = manifest
        .files
        .iter()
        .filter(|f| f.path.starts_with(&format!("{DECKS_PRIOR}/")))
        .collect();
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// `DeckBlock.content_sha256`: SHA-256 over `name\0sha256\n` of every prior file, name relative to `decks/prior/`,
/// sorted by name (the builder's `prior_block`; one definition, two implementations).
fn deck_content_sha(entries: &[&FileEntry]) -> String {
    let mut h = Sha256::new();
    for f in entries {
        let name = f.path.strip_prefix(&format!("{DECKS_PRIOR}/")).unwrap_or(&f.path);
        h.update(name.as_bytes());
        h.update([0u8]);
        h.update(f.sha256.to_ascii_lowercase().as_bytes());
        h.update(b"\n");
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// A `/2` pack must carry a prior: the block exists, its file count and both hashes match the directory, and the
/// directory holds at least one `.ydk` and the shipped catalogue.
fn verify_decks(manifest: &Manifest) -> Result<(), String> {
    let block = manifest
        .decks
        .as_ref()
        .ok_or_else(|| format!("pack {FORMAT} has no decks block (the opponent-deck prior is required)"))?;
    let entries = deck_entries(manifest);
    if entries.len() != block.files {
        return Err(format!(
            "decks block lists {} files but the pack holds {} under {DECKS_PRIOR}/",
            block.files,
            entries.len()
        ));
    }
    if !entries.iter().any(|f| f.path.ends_with(".ydk")) {
        return Err(format!("{DECKS_PRIOR}/ holds no .ydk lists"));
    }
    let content = deck_content_sha(&entries);
    if !content.eq_ignore_ascii_case(&block.content_sha256) {
        return Err(format!(
            "{DECKS_PRIOR}/ content sha256 {content} != decks block {}",
            block.content_sha256
        ));
    }
    let catalog = format!("{DECKS_PRIOR}/{DECKS_CATALOG}");
    let cat = entries
        .iter()
        .find(|f| f.path == catalog)
        .ok_or_else(|| format!("{DECKS_PRIOR}/ has no {DECKS_CATALOG}"))?;
    if !cat.sha256.eq_ignore_ascii_case(&block.catalog_sha256) {
        return Err(format!("{catalog} sha256 {} != decks block {}", cat.sha256, block.catalog_sha256));
    }
    Ok(())
}

/// `LocalesBlock.content_sha256`: SHA-256 over `tag\0sha256\n`, sorted by tag (the builder's `locale_block`; one
/// definition, two implementations).
fn locale_content_sha(entries: &[&LocaleEntry]) -> String {
    let mut h = Sha256::new();
    for e in entries {
        h.update(e.tag.as_bytes());
        h.update([0u8]);
        h.update(e.sha256.to_ascii_lowercase().as_bytes());
        h.update(b"\n");
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// A pack's `locales` block: the content hash matches, and every table is a readable card-text table whose `meta`
/// agrees with its tag and row count. The files themselves were size- and sha256-checked by `verify_dir`.
fn verify_locales(dir: &Path, block: &LocalesBlock) -> Result<(), String> {
    let mut entries: Vec<&LocaleEntry> = block.files.iter().collect();
    entries.sort_by(|a, b| a.tag.cmp(&b.tag));
    let content = locale_content_sha(&entries);
    if !content.eq_ignore_ascii_case(&block.content_sha256) {
        return Err(format!(
            "{LOCALES_DIR}/ content sha256 {content} != locales block {}",
            block.content_sha256
        ));
    }
    for e in entries {
        let p = dir.join(&e.path);
        let con = rusqlite::Connection::open_with_flags(&p, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|err| format!("{}: {err}", p.display()))?;
        let cols = table_cols(&con, "texts")?;
        for col in ["id", "name", "desc", "pend_desc"] {
            if !cols.contains(col) {
                return Err(format!("{}: texts has no {col} column", p.display()));
            }
        }
        let rows: i64 =
            con.query_row("SELECT count(*) FROM texts", [], |r| r.get(0)).map_err(|err| format!("{}: {err}", p.display()))?;
        if rows == 0 {
            return Err(format!("{}: locale table has no rows", p.display()));
        }
        let meta = |key: &str| -> Result<Option<String>, String> {
            con.query_row("SELECT value FROM meta WHERE key=?", [key], |r| r.get(0)).map(Some).or_else(
                |err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    e => Err(format!("{}: meta {key}: {e}", p.display())),
                },
            )
        };
        match meta("lang")? {
            Some(lang) if lang == e.tag => {}
            Some(lang) => return Err(format!("{}: meta lang {lang:?} != tag {:?}", p.display(), e.tag)),
            None => return Err(format!("{}: locale table has no meta lang", p.display())),
        }
        match meta("count")? {
            Some(count) if count.parse::<i64>().ok() == Some(rows) => {}
            Some(count) => {
                return Err(format!("{}: meta count {count} != {rows} rows", p.display()));
            }
            None => return Err(format!("{}: locale table has no meta count", p.display())),
        }
    }
    Ok(())
}

fn verify_dir(dir: &Path, manifest: &Manifest) -> Result<String, String> {
    let manifest_bytes = fs::read(dir.join(MANIFEST)).map_err(|e| format!("{}: {e}", dir.join(MANIFEST).display()))?;
    let listed: BTreeSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    let mut actual = Vec::new();
    walk_files(dir, dir, &mut actual)?;
    for rel in &actual {
        let rel_s = rel.to_string_lossy().replace('\\', "/");
        if rel_s == MANIFEST {
            continue;
        }
        if !listed.contains(rel_s.as_str()) {
            return Err(format!("unlisted file {rel_s:?}"));
        }
    }
    for f in &manifest.files {
        let rel = safe_rel(&f.path)?;
        let p = dir.join(&rel);
        let md = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        if !md.is_file() {
            return Err(format!("{} is not a file", p.display()));
        }
        if md.len() != f.size {
            return Err(format!("{}: size {} != manifest {}", f.path, md.len(), f.size));
        }
        let got = sha256_file(&p)?;
        if !got.eq_ignore_ascii_case(&f.sha256) {
            return Err(format!("{}: sha256 {got} != manifest {}", f.path, f.sha256));
        }
    }
    let cdb = dir.join("cards.cdb");
    let con = rusqlite::Connection::open_with_flags(&cdb, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("{}: {e}", cdb.display()))?;
    let datas = table_cols(&con, "datas")?;
    for col in ["id", "alias", "setcode", "type", "atk", "def", "level", "race", "attribute"] {
        if !datas.contains(col) {
            return Err(format!("cards.cdb datas has no {col} column"));
        }
    }
    let texts = table_cols(&con, "texts")?;
    for col in std::iter::once("id".to_string())
        .chain(std::iter::once("name".to_string()))
        .chain(std::iter::once("desc".to_string()))
        .chain((1..=16).map(|i| format!("str{i}")))
    {
        if !texts.contains(&col) {
            return Err(format!("cards.cdb texts has no {col} column"));
        }
    }
    for code in &manifest.codes {
        let n: i64 = con
            .query_row("SELECT count(*) FROM datas WHERE id=?", [*code as i64], |r| r.get(0))
            .map_err(|e| format!("{}: {e}", cdb.display()))?;
        if n == 0 {
            return Err(format!("manifest code {code} missing from cards.cdb datas"));
        }
        let n: i64 = con
            .query_row("SELECT count(*) FROM texts WHERE id=?", [*code as i64], |r| r.get(0))
            .map_err(|e| format!("{}: {e}", cdb.display()))?;
        if n == 0 {
            return Err(format!("manifest code {code} missing from cards.cdb texts"));
        }
    }
    if manifest.format == FORMAT {
        verify_decks(manifest)?;
    }
    if let Some(block) = &manifest.locales {
        verify_locales(dir, block)?;
    }
    let emb = dir.join("emb.npz");
    if emb.is_file() {
        crate::emb::Emb::load(&emb)?;
    }
    Ok(sha256_bytes(&manifest_bytes))
}

fn marker_path(root: &Path, name: &str) -> PathBuf {
    root.join(name)
}

fn read_marker(root: &Path, name: &str) -> Option<Marker> {
    let data = fs::read(marker_path(root, name)).ok()?;
    serde_json::from_slice(&data).ok()
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&tmp, data).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn write_marker(root: &Path, name: &str, m: &Marker) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let data = serde_json::to_vec_pretty(m).map_err(|e| e.to_string())?;
    write_atomic(&marker_path(root, name), &data)
}

fn remove_marker(root: &Path, name: &str) {
    let _ = fs::remove_file(marker_path(root, name));
}

fn counts(manifest: &Manifest) -> (u64, u64, u64, u64, u64) {
    let get = |k: &str| manifest.counts.get(k).and_then(serde_json::Value::as_u64).unwrap_or(0);
    (
        get("cards"),
        get("scripts"),
        get("strings"),
        get("embeddings"),
        get("lua_desc"),
    )
}

fn status_from(root: &Path, marker: &Marker, manifest: &Manifest, state: &str, alerts: Vec<String>) -> PackStatus {
    let (cards, scripts, strings, embeddings, lua_desc) = counts(manifest);
    PackStatus {
        state: state.into(),
        id: Some(marker.id.clone()),
        sha256: Some(marker.sha256.clone()),
        created: Some(manifest.created.clone()).filter(|s| !s.is_empty()),
        cards,
        scripts,
        strings,
        embeddings,
        lua_desc,
        previous_id: read_marker(root, "previous.json").map(|m| m.id),
        message: None,
        alerts,
        restart_required: false,
    }
}

fn load_marker(root: &Path, marker: &Marker) -> Result<(PathBuf, Manifest, String), String> {
    if !valid_id(&marker.id) {
        return Err(format!("invalid pack id {:?}", marker.id));
    }
    let dir = root.join(&marker.id);
    if !dir.is_dir() {
        return Err(format!("{}: missing", dir.display()));
    }
    let data = fs::read(dir.join(MANIFEST)).map_err(|e| format!("{}: {e}", dir.join(MANIFEST).display()))?;
    let manifest = parse_manifest(&data)?;
    if manifest.id != marker.id {
        return Err(format!("manifest id {:?} != marker {:?}", manifest.id, marker.id));
    }
    let sha = verify_dir(&dir, &manifest)?;
    if !sha.eq_ignore_ascii_case(&marker.sha256) {
        return Err(format!("manifest sha256 {sha} != marker {}", marker.sha256));
    }
    Ok((dir, manifest, sha))
}

impl PackStore {
    pub fn new(root: impl Into<PathBuf>) -> PackStore {
        PackStore { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The active pack, verified. A bad active pack rolls back to `previous.json`; a bad previous pack leaves
    /// the store on stock and reports the alerts.
    pub fn resolve(&self) -> Resolved {
        let mut alerts = Vec::new();
        let active_path = marker_path(&self.root, "active.json");
        if active_path.exists() {
            match read_marker(&self.root, "active.json") {
                Some(active) => match load_marker(&self.root, &active) {
                    Ok((dir, manifest, _sha)) => {
                        let status = status_from(&self.root, &active, &manifest, "active", alerts);
                        return Resolved { status, dir: Some(dir), manifest: Some(manifest) };
                    }
                    Err(e) => alerts.push(format!("active pack {} rejected: {e}", active.id)),
                },
                None => alerts.push("active.json is unreadable".into()),
            }
            if let Some(previous) = read_marker(&self.root, "previous.json") {
                match load_marker(&self.root, &previous) {
                    Ok((dir, manifest, sha)) => {
                        let marker = Marker { id: previous.id.clone(), sha256: sha };
                        let _ = write_marker(&self.root, "active.json", &marker);
                        remove_marker(&self.root, "previous.json");
                        alerts.push(format!("rolled back to {}", previous.id));
                        let mut status = status_from(&self.root, &marker, &manifest, "rolled_back", alerts);
                        status.message = Some("The newest card pack was rejected; using the previous pack.".into());
                        return Resolved { status, dir: Some(dir), manifest: Some(manifest) };
                    }
                    Err(e) => alerts.push(format!("previous pack {} rejected: {e}", previous.id)),
                }
            }
            remove_marker(&self.root, "active.json");
            remove_marker(&self.root, "previous.json");
            alerts.push("no usable card pack; using the built-in cards".into());
        }
        Resolved::stock(alerts)
    }

    pub fn install_zip(&self, zip_path: &Path, expected_sha256: Option<&str>) -> Result<Resolved, String> {
        let md = fs::metadata(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
        if md.len() > MAX_PACK_BYTES {
            return Err(format!("pack is {} bytes (limit {MAX_PACK_BYTES})", md.len()));
        }
        let file = fs::File::open(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", zip_path.display()))?;
        if archive.len() > MAX_PACK_ENTRIES {
            return Err(format!("pack has {} entries (limit {MAX_PACK_ENTRIES})", archive.len()));
        }

        let manifest_data = {
            let mut m = archive.by_name(MANIFEST).map_err(|e| format!("{MANIFEST}: {e}"))?;
            let mut buf = Vec::new();
            m.read_to_end(&mut buf).map_err(|e| format!("{MANIFEST}: {e}"))?;
            buf
        };
        let manifest = parse_manifest(&manifest_data)?;

        fs::create_dir_all(&self.root).map_err(|e| format!("{}: {e}", self.root.display()))?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let staging = self.root.join(format!(".staging-{}-{nonce}", std::process::id()));
        if staging.exists() {
            fs::remove_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
        }
        fs::create_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;

        let extracted = (|| -> Result<(), String> {
            let mut total: u64 = 0;
            for i in 0..archive.len() {
                let mut entry = archive.by_index(i).map_err(|e| format!("zip entry {i}: {e}"))?;
                total = total.saturating_add(entry.size());
                if total > MAX_PACK_UNCOMPRESSED {
                    return Err(format!("pack expands past {MAX_PACK_UNCOMPRESSED} bytes"));
                }
                let Some(name) = entry.enclosed_name() else {
                    return Err(format!("zip entry {:?} escapes the pack", entry.name()));
                };
                let rel = name.to_path_buf();
                if rel.as_os_str().is_empty() {
                    continue;
                }
                let out = staging.join(&rel);
                if entry.is_dir() {
                    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
                    continue;
                }
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                let mut f = fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
                std::io::copy(&mut entry, &mut f).map_err(|e| format!("{}: {e}", out.display()))?;
                f.flush().map_err(|e| format!("{}: {e}", out.display()))?;
            }
            fs::write(staging.join(MANIFEST), &manifest_data)
                .map_err(|e| format!("{}: {e}", staging.join(MANIFEST).display()))?;
            Ok(())
        })();
        if let Err(e) = extracted {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }

        let sha = match verify_dir(&staging, &manifest) {
            Ok(s) => s,
            Err(e) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(format!("pack verification failed: {e}"));
            }
        };
        if let Some(want) = expected_sha256
            && !sha.eq_ignore_ascii_case(want)
        {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("pack sha256 {sha} != expected {want}"));
        }

        let final_dir = self.root.join(&manifest.id);
        if final_dir.exists() {
            let same = load_marker(
                &self.root,
                &Marker { id: manifest.id.clone(), sha256: sha.clone() },
            )
            .is_ok();
            if !same {
                let _ = fs::remove_dir_all(&staging);
                return Err(format!("pack id {} already exists with different content", manifest.id));
            }
            let _ = fs::remove_dir_all(&staging);
        } else {
            fs::rename(&staging, &final_dir).map_err(|e| format!("{}: {e}", final_dir.display()))?;
        }

        let marker = Marker { id: manifest.id.clone(), sha256: sha };
        if let Some(current) = read_marker(&self.root, "active.json")
            && current.id != marker.id
        {
            write_marker(&self.root, "previous.json", &current)?;
        }
        write_marker(&self.root, "active.json", &marker)?;

        let mut out = self.resolve();
        out.status.restart_required = true;
        out.status.message = Some("Card pack installed. Restart the server to use it.".into());
        Ok(out)
    }

    /// Swap the active and previous packs (used when a newly installed pack turns out bad at runtime).
    pub fn rollback(&self) -> Result<Resolved, String> {
        let active = read_marker(&self.root, "active.json").ok_or("no active pack")?;
        let previous = read_marker(&self.root, "previous.json").ok_or("no previous pack to roll back to")?;
        let (dir, manifest, sha) = load_marker(&self.root, &previous)?;
        let marker = Marker { id: previous.id.clone(), sha256: sha };
        write_marker(&self.root, "previous.json", &active)?;
        write_marker(&self.root, "active.json", &marker)?;
        let mut status = status_from(&self.root, &marker, &manifest, "active", Vec::new());
        status.previous_id = Some(active.id);
        status.restart_required = true;
        status.message = Some("Rolled back to the previous card pack. Restart the server to use it.".into());
        Ok(Resolved { status, dir: Some(dir), manifest: Some(manifest) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(data: &[u8]) -> String {
        sha256_bytes(data)
    }

    fn cdb_bytes() -> Vec<u8> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("dlpack-cdb-{}-{nonce}.cdb", std::process::id()));
        {
            let con = rusqlite::Connection::open(&p).unwrap();
            con.execute(
                "CREATE TABLE datas (id INT, alias INT, setcode INT, type INT, atk INT, def INT, level INT, race INT, attribute INT)",
                [],
            )
            .unwrap();
            con.execute("INSERT INTO datas VALUES (999999001, 0, 0, 33, 1000, 1000, 4, 1, 16)", []).unwrap();
            let cols = (1..=16).map(|i| format!("str{i} TEXT")).collect::<Vec<_>>().join(", ");
            con.execute(
                &format!("CREATE TABLE texts (id INT, name TEXT, desc TEXT, {cols})"),
                [],
            )
            .unwrap();
            con.execute(
                &format!(
                    "INSERT INTO texts VALUES ({})",
                    std::iter::repeat_n("?", 19).collect::<Vec<_>>().join(", ")
                ),
                rusqlite::params_from_iter(
                    std::iter::once("999999001".to_string())
                        .chain(std::iter::once("Pack Test".to_string()))
                        .chain(std::iter::once("Text.".to_string()))
                        .chain(std::iter::repeat_n(String::new(), 16)),
                ),
            )
            .unwrap();
        }
        let data = fs::read(&p).unwrap();
        let _ = fs::remove_file(&p);
        data
    }

    /// A per-locale card-text table as `scripts/app/build_card_text.py` writes it (`texts` + `meta`).
    fn locale_cdb_bytes(tag: &str, rows: &[(u32, &str, &str)]) -> Vec<u8> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("dllocale-cdb-{}-{nonce}.cdb", std::process::id()));
        {
            let con = rusqlite::Connection::open(&p).unwrap();
            con.execute(
                "CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT, pend_desc TEXT, monster_desc TEXT)",
                [],
            )
            .unwrap();
            con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)", []).unwrap();
            for (code, name, desc) in rows {
                con.execute("INSERT INTO texts VALUES (?,?,?,NULL,NULL)", rusqlite::params![code, name, desc])
                    .unwrap();
            }
            con.execute("INSERT INTO meta VALUES ('lang',?)", [tag]).unwrap();
            con.execute("INSERT INTO meta VALUES ('count',?)", [rows.len().to_string()]).unwrap();
        }
        let data = fs::read(&p).unwrap();
        let _ = fs::remove_file(&p);
        data
    }

    /// The `locales` block the builder's `locale_block` writes, from the pack's `files` entries.
    fn locales_block_for(entries: &[FileEntry]) -> Option<LocalesBlock> {
        let mut le: Vec<LocaleEntry> = entries
            .iter()
            .filter(|f| f.path.starts_with(&format!("{LOCALES_DIR}/")))
            .map(|f| LocaleEntry {
                tag: f.path.split('/').nth(1).unwrap_or_default().to_string(),
                path: f.path.clone(),
                size: f.size,
                sha256: f.sha256.clone(),
            })
            .collect();
        if le.is_empty() {
            return None;
        }
        le.sort_by(|a, b| a.tag.cmp(&b.tag));
        let refs: Vec<&LocaleEntry> = le.iter().collect();
        Some(LocalesBlock { count: le.len(), content_sha256: locale_content_sha(&refs), files: le })
    }

    fn write_pack_files(path: &Path, id: &str, format: &str, deck: &[(&str, &[u8])]) {
        let cards = cdb_bytes();
        let mut files: Vec<(String, Vec<u8>)> = vec![("cards.cdb".into(), cards)];
        for (name, data) in deck {
            // `decks/prior/*` goes under the prior (the other names are pack members as given).
            let name = if name.starts_with(&format!("{LOCALES_DIR}/")) {
                name.to_string()
            } else {
                format!("{DECKS_PRIOR}/{name}")
            };
            files.push((name, data.to_vec()));
        }
        let entries: Vec<FileEntry> = files
            .iter()
            .map(|(p, d)| FileEntry { path: p.clone(), size: d.len() as u64, sha256: sha(d) })
            .collect();
        let decks = if format == FORMAT {
            let mut de: Vec<&FileEntry> =
                entries.iter().filter(|f| f.path.starts_with(&format!("{DECKS_PRIOR}/"))).collect();
            de.sort_by(|a, b| a.path.cmp(&b.path));
            let catalog = de
                .iter()
                .find(|f| f.path == format!("{DECKS_PRIOR}/{DECKS_CATALOG}"))
                .expect("a /2 test pack needs a shipped catalogue")
                .sha256
                .clone();
            Some(DeckBlock { files: de.len(), content_sha256: deck_content_sha(&de), catalog_sha256: catalog })
        } else {
            None
        };
        let locales = locales_block_for(&entries);
        let manifest = Manifest {
            format: format.into(),
            id: id.into(),
            created: "2026-11-02T00:00:00Z".into(),
            base: serde_json::Value::Null,
            counts: serde_json::json!({"cards": 1, "scripts": 0}),
            codes: vec![999999001],
            files: entries,
            decks,
            locales,
        };
        let f = fs::File::create(path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        for (p, d) in files {
            z.start_file(p, opts).unwrap();
            z.write_all(&d).unwrap();
        }
        z.finish().unwrap();
    }

    /// A legacy `/1` pack: no `decks` block.
    fn write_pack(path: &Path, id: &str, _cards: &[u8], script: Option<(&str, &[u8])>) {
        let mut deck: Vec<(String, Vec<u8>)> = Vec::new();
        if let Some((name, data)) = script {
            deck.push((format!("script/{name}"), data.to_vec()));
        }
        let cards = cdb_bytes();
        let mut files: Vec<(String, Vec<u8>)> = vec![("cards.cdb".into(), cards)];
        files.extend(deck);
        let entries: Vec<FileEntry> = files
            .iter()
            .map(|(p, d)| FileEntry { path: p.clone(), size: d.len() as u64, sha256: sha(d) })
            .collect();
        let manifest = Manifest {
            format: FORMAT_V1.into(),
            id: id.into(),
            created: "2026-11-02T00:00:00Z".into(),
            base: serde_json::Value::Null,
            counts: serde_json::json!({"cards": 1, "scripts": script.is_some() as u64}),
            codes: vec![999999001],
            files: entries,
            decks: None,
            locales: None,
        };
        let f = fs::File::create(path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        for (p, d) in files {
            z.start_file(p, opts).unwrap();
            z.write_all(&d).unwrap();
        }
        z.finish().unwrap();
    }

    /// A `/2` pack with the required prior block.
    fn write_pack_v2(path: &Path, id: &str) {
        write_pack_files(
            path,
            id,
            FORMAT,
            &[
                (DECKS_CATALOG, b"{\"schema\": \"decklight.catalog/v2\"}\n"),
                ("weights.json", b"{\"a\": 1.0}\n"),
                ("a.ydk", b"#main\n89631139\n#extra\n"),
            ],
        );
    }


    #[test]
    fn installs_verifies_and_resolves() {
        let tmp = std::env::temp_dir().join(format!("dlpack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let zip = tmp.join("p.zip");
        write_pack(&zip, "pack-a", b"sqlite-bytes", Some(("c999999001.lua", b"return true")));
        let store = PackStore::new(tmp.join("packs"));
        let r = store.install_zip(&zip, None).unwrap();
        assert_eq!(r.status.state, "active");
        assert_eq!(r.status.id.as_deref(), Some("pack-a"));
        assert!(r.status.restart_required);
        let again = store.resolve();
        assert_eq!(again.status.state, "active");
        assert_eq!(again.manifest.unwrap().codes, vec![999999001]);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bad_hash_is_rejected_and_keeps_previous() {
        let tmp = std::env::temp_dir().join(format!("dlpack-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let store = PackStore::new(tmp.join("packs"));
        let good = tmp.join("good.zip");
        write_pack(&good, "pack-a", b"good", None);
        store.install_zip(&good, None).unwrap();

        let bad = tmp.join("bad.zip");
        let data = cdb_bytes();
        let manifest = Manifest {
            format: FORMAT_V1.into(),
            id: "pack-b".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files: vec![FileEntry { path: "cards.cdb".into(), size: data.len() as u64, sha256: sha(b"not-the-content") }],
            decks: None,
            locales: None,
        };
        let f = fs::File::create(&bad).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(&data).unwrap();
        z.finish().unwrap();
        let err = store.install_zip(&bad, None).unwrap_err();
        assert!(err.contains("verification failed"), "{err}");
        assert_eq!(store.resolve().status.id.as_deref(), Some("pack-a"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bad_active_pack_rolls_back_to_previous() {
        let tmp = std::env::temp_dir().join(format!("dlpack-rb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let store = PackStore::new(tmp.join("packs"));
        let a = tmp.join("a.zip");
        write_pack(&a, "pack-a", b"a", None);
        store.install_zip(&a, None).unwrap();
        let b = tmp.join("b.zip");
        write_pack(&b, "pack-b", b"b", None);
        store.install_zip(&b, None).unwrap();
        assert_eq!(store.resolve().status.id.as_deref(), Some("pack-b"));
        fs::write(store.root().join("pack-b/cards.cdb"), b"tampered").unwrap();
        let r = store.resolve();
        assert_eq!(r.status.state, "rolled_back");
        assert_eq!(r.status.id.as_deref(), Some("pack-a"));
        assert!(r.status.alerts.iter().any(|a| a.contains("rejected")));
        assert_eq!(store.resolve().status.id.as_deref(), Some("pack-a"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn a_cdb_without_texts_is_rejected() {
        let tmp = std::env::temp_dir().join(format!("dlpack-notx-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let cdb_path = tmp.join("cards.cdb");
        {
            let con = rusqlite::Connection::open(&cdb_path).unwrap();
            con.execute(
                "CREATE TABLE datas (id INT, alias INT, setcode INT, type INT, atk INT, def INT, level INT, race INT, attribute INT)",
                [],
            )
            .unwrap();
        }
        let data = fs::read(&cdb_path).unwrap();
        let manifest = Manifest {
            format: FORMAT_V1.into(),
            id: "pack-notx".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files: vec![FileEntry { path: "cards.cdb".into(), size: data.len() as u64, sha256: sha(&data) }],
            decks: None,
            locales: None,
        };
        let zip = tmp.join("p.zip");
        let f = fs::File::create(&zip).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(&data).unwrap();
        z.finish().unwrap();
        let err = PackStore::new(tmp.join("packs")).install_zip(&zip, None).unwrap_err();
        assert!(err.contains("texts"), "{err}");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unsafe_paths_and_wrong_format_are_rejected() {
        let tmp = std::env::temp_dir().join(format!("dlpack-fmt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let zip = tmp.join("x.zip");
        let mut manifest = Manifest {
            format: FORMAT_V1.into(),
            id: "pack-x".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files: vec![FileEntry { path: "../escape".into(), size: 1, sha256: sha(b"x") }],
            decks: None,
            locales: None,
        };
        let f = fs::File::create(&zip).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(b"x").unwrap();
        z.finish().unwrap();
        assert!(PackStore::new(tmp.join("packs")).install_zip(&zip, None).unwrap_err().contains("unsafe"));
        manifest.files[0].path = "cards.cdb".into();
        manifest.format = "other/9".into();
        let zip2 = tmp.join("y.zip");
        let f = fs::File::create(&zip2).unwrap();
        let mut z = zip::ZipWriter::new(f);
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(b"x").unwrap();
        z.finish().unwrap();
        assert!(PackStore::new(tmp.join("packs")).install_zip(&zip2, None).unwrap_err().contains("format"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v1_pack_without_decks_still_loads() {
        let tmp = std::env::temp_dir().join(format!("dlpack-v1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let zip = tmp.join("v1.zip");
        write_pack(&zip, "pack-v1", b"", None);
        let r = PackStore::new(tmp.join("packs")).install_zip(&zip, None).unwrap();
        assert_eq!(r.status.id.as_deref(), Some("pack-v1"));
        assert!(r.manifest.unwrap().decks.is_none());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v2_pack_with_a_prior_verifies_and_resolves() {
        let tmp = std::env::temp_dir().join(format!("dlpack-v2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let zip = tmp.join("v2.zip");
        write_pack_v2(&zip, "pack-v2");
        let store = PackStore::new(tmp.join("packs"));
        let r = store.install_zip(&zip, None).unwrap();
        assert_eq!(r.status.id.as_deref(), Some("pack-v2"));
        let decks = r.manifest.unwrap().decks.expect("a /2 pack carries its prior");
        assert_eq!(decks.files, 3);
        // The builder's `prior_block` computes the same value for this fixture (test_card_pack.py asserts it too).
        assert_eq!(decks.content_sha256, "8780ef8f0bc4eea70db921250a26b002839a7ce9ab723b52094ae78a936e61d7");
        assert_eq!(decks.catalog_sha256, "f1d7f4455188be057d12c70e486a67d55a6caa25d34bce8e73fc14a256053c5e");
        let dir = r.dir.unwrap();
        assert!(dir.join("decks/prior/a.ydk").is_file(), "the prior dir is mounted with the pack");
        assert!(store.resolve().manifest.unwrap().decks.is_some());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v2_pack_without_decks_is_refused() {
        let tmp = std::env::temp_dir().join(format!("dlpack-nodecks-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let data = cdb_bytes();
        let manifest = Manifest {
            format: FORMAT.into(),
            id: "pack-nodecks".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files: vec![FileEntry { path: "cards.cdb".into(), size: data.len() as u64, sha256: sha(&data) }],
            decks: None,
            locales: None,
        };
        let zip = tmp.join("p.zip");
        let f = fs::File::create(&zip).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(&data).unwrap();
        z.finish().unwrap();
        let err = PackStore::new(tmp.join("packs")).install_zip(&zip, None).unwrap_err();
        assert!(err.contains("decks"), "unclear refusal: {err}");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v2_pack_with_a_bad_prior_member_is_rejected_and_keeps_previous() {
        let tmp = std::env::temp_dir().join(format!("dlpack-baddeck-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let store = PackStore::new(tmp.join("packs"));
        let good = tmp.join("good.zip");
        write_pack_v2(&good, "pack-a");
        store.install_zip(&good, None).unwrap();

        let data = cdb_bytes();
        let prior: Vec<(&str, &[u8])> = vec![
            (DECKS_CATALOG, br#"{"schema":"decklight.catalog/v2"}"#),
            ("a.ydk", b"#main\n89631139\n"),
        ];
        let mut files: Vec<FileEntry> = vec![FileEntry {
            path: "cards.cdb".into(),
            size: data.len() as u64,
            sha256: sha(&data),
        }];
        for (name, bytes) in &prior {
            files.push(FileEntry {
                path: format!("{DECKS_PRIOR}/{name}"),
                size: bytes.len() as u64,
                sha256: sha(bytes),
            });
        }
        let mut de: Vec<&FileEntry> = files.iter().filter(|f| f.path.starts_with(DECKS_PRIOR)).collect();
        de.sort_by(|a, b| a.path.cmp(&b.path));
        let catalog = de
            .iter()
            .find(|f| f.path == format!("{DECKS_PRIOR}/{DECKS_CATALOG}"))
            .unwrap()
            .sha256
            .clone();
        let manifest = Manifest {
            format: FORMAT.into(),
            id: "pack-b".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files,
            // The files are intact; the block's aggregate hash claims different content.
            decks: Some(DeckBlock { files: 2, content_sha256: sha(b"not-the-content"), catalog_sha256: catalog }),
            locales: None,
        };
        let bad = tmp.join("bad.zip");
        let f = fs::File::create(&bad).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        z.start_file(MANIFEST, opts).unwrap();
        z.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        z.start_file("cards.cdb", opts).unwrap();
        z.write_all(&data).unwrap();
        for (name, bytes) in &prior {
            z.start_file(format!("{DECKS_PRIOR}/{name}"), opts).unwrap();
            z.write_all(bytes).unwrap();
        }
        z.finish().unwrap();
        let err = store.install_zip(&bad, None).unwrap_err();
        assert!(err.contains("content sha256"), "unclear refusal: {err}");
        assert_eq!(store.resolve().status.id.as_deref(), Some("pack-a"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v2_bad_prior_member_rolls_back_to_previous() {
        let tmp = std::env::temp_dir().join(format!("dlpack-v2rb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let store = PackStore::new(tmp.join("packs"));
        let a = tmp.join("a.zip");
        write_pack_v2(&a, "pack-a");
        store.install_zip(&a, None).unwrap();
        let b = tmp.join("b.zip");
        write_pack_v2(&b, "pack-b");
        store.install_zip(&b, None).unwrap();
        assert_eq!(store.resolve().status.id.as_deref(), Some("pack-b"));
        fs::write(store.root().join("pack-b/decks/prior/a.ydk"), b"#main\n00000000\n").unwrap();
        let r = store.resolve();
        assert_eq!(r.status.state, "rolled_back");
        assert_eq!(r.status.id.as_deref(), Some("pack-a"));
        assert!(r.status.alerts.iter().any(|a| a.contains("rejected")), "{:?}", r.status.alerts);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn a_locale_block_is_optional_and_a_stray_locale_file_is_refused() {
        let files = vec![FileEntry { path: "cards.cdb".into(), size: 1, sha256: sha(b"x") }];
        let manifest =
            Manifest { format: FORMAT_V1.into(), id: "p".into(), created: String::new(), base: serde_json::Value::Null,
                counts: serde_json::Value::Null, codes: Vec::new(), files, decks: None, locales: None };
        let m = parse_manifest(&serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(m.locales.is_none(), "a pack without locale tables has no block");

        // A table under `locale/` without the block: the builder always writes one, so this pack is refused.
        let mut stray = manifest.clone();
        let table = locale_cdb_bytes("pt-BR", &[(1, "Nome", "Texto")]);
        stray.files.push(FileEntry { path: "locale/pt-BR/texts.cdb".into(), size: table.len() as u64, sha256: sha(&table) });
        let err = parse_manifest(&serde_json::to_vec(&stray).unwrap()).unwrap_err();
        assert!(err.contains("no locales block"), "unclear refusal: {err}");

        // A block path that is not `locale/<tag>/texts.cdb` never reaches a table.
        let mut wrong = manifest.clone();
        let entry =
            LocaleEntry { tag: "pt-BR".into(), path: "locale/xx/texts.cdb".into(), size: table.len() as u64, sha256: sha(&table) };
        wrong.files.push(FileEntry { path: entry.path.clone(), size: entry.size, sha256: entry.sha256.clone() });
        wrong.locales = Some(LocalesBlock { count: 1, content_sha256: sha(b""), files: vec![entry] });
        let err = parse_manifest(&serde_json::to_vec(&wrong).unwrap()).unwrap_err();
        assert!(err.contains("locales block path"), "unclear refusal: {err}");
    }

    #[test]
    fn a_pack_ships_locale_tables_and_the_loader_reads_them() {
        let tmp = std::env::temp_dir().join(format!("dlpack-locale-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let table = locale_cdb_bytes("pt-BR", &[(999999001, "Nome do Pacote", "Texto do Pacote")]);
        let zip = tmp.join("p.zip");
        write_pack_files(
            &zip,
            "pack-l",
            FORMAT,
            &[
                (DECKS_CATALOG, b"{\"schema\": \"decklight.catalog/v2\"}\n"),
                ("weights.json", b"{\"a\": 1.0}\n"),
                ("a.ydk", b"#main\n89631139\n#extra\n"),
                ("locale/pt-BR/texts.cdb", table.as_slice()),
            ],
        );
        let store = PackStore::new(tmp.join("packs"));
        let r = store.install_zip(&zip, None).expect("a pack with a locale table installs");
        let manifest = r.manifest.clone().unwrap();
        let block = manifest.locales.expect("the builder writes the block");
        assert_eq!(block.count, 1);
        assert_eq!(block.files[0].tag, "pt-BR");
        assert_eq!(block.files[0].path, "locale/pt-BR/texts.cdb");

        let locales = crate::locale::CardLocales::discover(&[r.dir.unwrap().join(LOCALES_DIR)]);
        assert_eq!(locales.available(), vec!["pt-BR"]);
        let row = locales.row("pt-BR", 999999001).unwrap();
        assert_eq!(row.name.as_deref(), Some("Nome do Pacote"));
        assert_eq!(row.desc.as_deref(), Some("Texto do Pacote"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn a_tampered_locale_table_is_rejected() {
        let tmp = std::env::temp_dir().join(format!("dlpack-locale-tamper-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let dir = tmp.join("pack");
        fs::create_dir_all(dir.join("locale/pt-BR")).unwrap();
        let cards = cdb_bytes();
        let table = locale_cdb_bytes("pt-BR", &[(999999001, "Nome", "Texto")]);
        fs::write(dir.join("cards.cdb"), &cards).unwrap();
        fs::write(dir.join("locale/pt-BR/texts.cdb"), &table).unwrap();
        let entry = LocaleEntry {
            tag: "pt-BR".into(),
            path: "locale/pt-BR/texts.cdb".into(),
            size: table.len() as u64,
            sha256: sha(&table),
        };
        let files = vec![
            FileEntry { path: "cards.cdb".into(), size: cards.len() as u64, sha256: sha(&cards) },
            FileEntry { path: entry.path.clone(), size: entry.size, sha256: entry.sha256.clone() },
        ];
        let block = LocalesBlock {
            count: 1,
            content_sha256: locale_content_sha(&[&entry]),
            files: vec![entry.clone()],
        };
        let manifest = Manifest {
            format: FORMAT_V1.into(),
            id: "pack-t".into(),
            created: String::new(),
            base: serde_json::Value::Null,
            counts: serde_json::Value::Null,
            codes: Vec::new(),
            files: files.clone(),
            decks: None,
            locales: Some(block.clone()),
        };
        fs::write(dir.join(MANIFEST), serde_json::to_vec(&manifest).unwrap()).unwrap();
        verify_dir(&dir, &manifest).expect("the intact pack verifies");

        // A table whose bytes moved is caught by its file entry.
        fs::write(dir.join("locale/pt-BR/texts.cdb"), locale_cdb_bytes("pt-BR", &[(1, "Outro", "Outro")])).unwrap();
        let err = verify_dir(&dir, &manifest).unwrap_err();
        assert!(err.contains("sha256") || err.contains("size"), "unclear refusal: {err}");
        fs::write(dir.join("locale/pt-BR/texts.cdb"), &table).unwrap();

        // A block whose aggregate hash claims other content is refused even with intact files.
        let mut bad = manifest.clone();
        bad.locales = Some(LocalesBlock { content_sha256: sha(b"not-the-content"), ..block });
        let err = verify_dir(&dir, &bad).unwrap_err();
        assert!(err.contains("locales block"), "unclear refusal: {err}");

        // The table's own meta has to agree with its tag and row count.
        let wrong_count = locale_cdb_bytes("pt-BR", &[(999999001, "Nome", "Texto")]);
        {
            let p = tmp.join("other.cdb");
            fs::write(&p, &wrong_count).unwrap();
            let con = rusqlite::Connection::open(&p).unwrap();
            con.execute("UPDATE meta SET value='2' WHERE key='count'", []).unwrap();
        }
        let mangled = fs::read(tmp.join("other.cdb")).unwrap();
        fs::write(dir.join("locale/pt-BR/texts.cdb"), &mangled).unwrap();
        let mut m2 = manifest.clone();
        let mut e2 = entry.clone();
        e2.size = mangled.len() as u64;
        e2.sha256 = sha(&mangled);
        m2.files[1] = FileEntry { path: e2.path.clone(), size: e2.size, sha256: e2.sha256.clone() };
        m2.locales = Some(LocalesBlock { count: 1, content_sha256: locale_content_sha(&[&e2]), files: vec![e2] });
        let err = verify_dir(&dir, &m2).unwrap_err();
        assert!(err.contains("meta count"), "unclear refusal: {err}");
        let _ = fs::remove_dir_all(&tmp);
    }
}
