//! Owned asset files are reviewed in a streamed, digest-bound manifest.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use decklight_storage::policy::{FilePin, ManifestEntry, create_dir, durable_unlink, regular};
use serde_json::{Value, json};

use crate::ask::Fail;
use crate::server::App;

pub struct Assets {
    _lock: Option<File>,
    art: bool,
    models: bool,
    scratch: PathBuf,
    activity: Mutex<usize>,
}

pub struct Lease(Arc<Assets>);

impl Drop for Lease {
    fn drop(&mut self) { *self.0.activity.lock().unwrap() -= 1; }
}

impl Assets {
    pub fn open(root: &Path, pics: &Path) -> Arc<Self> {
        let expected = root.join("data/cache/pics");
        let canonical = |path: &Path| -> Option<PathBuf> {
            if let Ok(path) = path.canonicalize() { return Some(path); }
            let parent = path.parent()?;
            let name = path.file_name()?;
            if let Ok(parent) = parent.canonicalize() { return Some(parent.join(name)); }
            let grandparent = parent.parent()?;
            Some(grandparent.canonicalize().ok()?.join(parent.file_name()?).join(name))
        };
        let art = pics == expected || canonical(pics).zip(canonical(&expected)).is_some_and(|(a, b)| a == b);
        let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_owned());
        let models = match fs::symlink_metadata(canonical_root.join("models")) {
            Ok(meta) => meta.is_dir(),
            Err(e) => e.kind() == io::ErrorKind::NotFound,
        };
        let art = art && canonical(&expected).is_none_or(|path| path.starts_with(&canonical_root));
        let lock_path = canonical_root.join(".asset-storage.lock");
        let lock = (|| {
            regular(&lock_path)?;
            let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(lock_path)?;
            lock.try_lock().map_err(io::Error::from)?;
            Ok::<_, io::Error>(lock)
        })().map_err(|e| eprintln!("ALERT storage: art/model fetches are off: {e}")).ok();
        if !art { eprintln!("storage: art fetches are off for an externally managed art directory"); }
        let scratch = canonical_root.join(".storage-previews");
        if lock.is_some() {
            let cleanup = (|| {
                if let Ok(meta) = fs::symlink_metadata(&scratch) && !meta.is_dir() {
                    return Err(io::Error::other("asset scratch is not an owned directory"));
                }
                create_dir(&scratch)?;
                for file in fs::read_dir(&scratch)? {
                    let path = file?.path();
                    if path.extension().is_some_and(|ext| ext == "manifest") && regular(&path)?.is_some() {
                        durable_unlink(&path)?;
                    }
                }
                Ok::<_, io::Error>(())
            })();
            if let Err(e) = cleanup { eprintln!("ALERT storage: asset scratch: {e}"); }
        }
        Arc::new(Self { _lock: lock, art, models, scratch, activity: Mutex::new(0) })
    }

    pub fn owns_art(&self) -> bool { self.art }
    pub fn owns_models(&self) -> bool { self.models }
    pub fn model_writes(&self) -> bool { self.models && self._lock.is_some() }
    pub fn writes_art(&self) -> bool { self.art && self._lock.is_some() }
    pub fn status(&self) -> Value {
        json!({"art": self.art, "models": self.models, "locked": self._lock.is_some()})
    }

    fn require(&self, available: bool) -> Result<(), Fail> {
        if !available { return Err(crate::i18n::storage_text("server.storage.external").into()); }
        if self._lock.is_none() {
            return Err(crate::i18n::storage_text("server.storage.asset_locked").into());
        }
        Ok(())
    }

    pub(crate) fn lease(self: &Arc<Self>, art: bool) -> Result<Lease, Fail> {
        self.require(if art { self.art } else { self.models })?;
        self.read_lease()
    }

    pub(crate) fn read_lease(self: &Arc<Self>) -> Result<Lease, Fail> {
        let mut n = self.activity.try_lock().map_err(|_| busy())?;
        *n += 1;
        Ok(Lease(Arc::clone(self)))
    }
}

fn busy() -> Fail { crate::i18n::storage_text("server.storage.busy").into() }

pub(crate) struct Manifest {
    path: PathBuf,
    root: PathBuf,
    pin: FilePin,
    art: bool,
    selection: Selection,
    pub count: usize,
    pub bytes: u64,
}

impl Manifest {
    pub fn retained_bytes(&self) -> usize { self.pin.bytes as usize + 512 }
}

impl Drop for Manifest {
    fn drop(&mut self) {
        if let Err(e) = durable_unlink(&self.path) && e.kind() != io::ErrorKind::NotFound {
            eprintln!("ALERT storage: removing asset manifest {}: {e}", self.path.display());
        }
    }
}

fn walk(root: &Path, art: bool, model: Option<&str>, handle: &mut impl FnMut(&Path) -> Result<(), Fail>) -> Result<(), Fail> {
    fn visit(dir: &Path, handle: &mut impl FnMut(&Path) -> Result<(), Fail>) -> Result<(), Fail> {
        let read = match fs::symlink_metadata(dir) {
            Ok(meta) if meta.is_dir() => fs::read_dir(dir),
            Ok(_) => return Err(format!("{} is not an owned directory", dir.display()).into()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.to_string().into()),
        };
        for entry in read.map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let ty = entry.file_type().map_err(|e| e.to_string())?;
            if ty.is_dir() { visit(&entry.path(), handle)?; }
            else if ty.is_file() { handle(&entry.path())?; }
        }
        Ok(())
    }

    match fs::symlink_metadata(root) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(format!("{} is not an owned directory", root.display()).into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string().into()),
    }
    if art {
        for size in ["small", "full"] {
            visit(&root.join(size), &mut |path| {
                if path.extension().is_some_and(|ext| ext == "jpg") { handle(path)?; }
                Ok(())
            })?;
        }
    } else {
        for id in crate::ask::ondevice::MODELS.iter().map(|model| model.id).chain(std::iter::once(crate::describe::MODEL_ID)) {
            if model.is_none_or(|wanted| wanted == id) { visit(&root.join(id), handle)?; }
        }
    }
    Ok(())
}

struct Selection {
    model: Option<String>,
    ids: BTreeSet<String>,
    before: Option<i64>,
}

impl Selection {
    fn parse(args: &Value, allowance: usize) -> Result<Self, Fail> {
        let mut ids = BTreeSet::new();
        let mut bytes = 0usize;
        if let Some(value) = args.get("ids") {
            for value in value.as_array().ok_or("Expected an array of asset IDs.")? {
                let id = value.as_str().ok_or("Expected an asset ID.")?;
                if id.is_empty() || !Path::new(id).components().all(|part| matches!(part, std::path::Component::Normal(_))) {
                    return Err("Invalid asset ID.".into());
                }
                bytes = bytes.saturating_add(id.len() + 64);
                if bytes > allowance { return Err(crate::i18n::storage_text("server.storage.select_assets").into()); }
                ids.insert(id.to_owned());
            }
        }
        let before = if args["before"].is_null() { None }
            else { Some(crate::storage::cutoff(&args["before"]).ok_or("Invalid cleanup date.")?) };
        Ok(Self { model: args["model"].as_str().map(str::to_owned), ids, before })
    }

    fn matches(&self, relative: &Path, meta: &fs::Metadata) -> bool {
        (self.ids.is_empty() || relative.to_str().is_some_and(|id| self.ids.contains(id)))
            && self.before.is_none_or(|cutoff| modified(meta).is_some_and(|date| date < cutoff))
    }
}

fn modified(meta: &fs::Metadata) -> Option<i64> {
    Some(chrono::DateTime::<chrono::Utc>::from(meta.modified().ok()?).timestamp_millis())
}

fn asset_root(app: &App, art: bool) -> PathBuf {
    if art { app.pics_dir.clone() } else { app.root.join("models") }
}

pub(crate) fn items(app: &App, art: bool, args: &Value, offset: usize, limit: usize) -> Result<Value, Fail> {
    if !(if art { app.assets.art } else { app.assets.models }) {
        return Ok(json!({"items": [], "total": 0, "managed_outside": true,
            "notice": Fail::from(crate::i18n::storage_text("server.storage.external")).json()}));
    }
    let root = asset_root(app, art);
    let selection = Selection::parse(args, 64 * 1024)?;
    let (mut total, mut rows) = (0usize, Vec::new());
    walk(&root, art, selection.model.as_deref(), &mut |path| {
        let relative = path.strip_prefix(&root).map_err(|e| e.to_string())?;
        let Some(meta) = regular(path).map_err(|e| e.to_string())? else { return Ok(()); };
        if selection.matches(relative, &meta) {
            if total >= offset && rows.len() < limit {
                rows.push(json!({"id": relative, "bytes": meta.len(), "when": modified(&meta), "protected": app.assets._lock.is_none()}));
            }
            total += 1;
        }
        Ok(())
    })?;
    Ok(json!({"items": rows, "total": total}))
}

pub(crate) fn preview(app: &App, art: bool, args: &Value, allowance: usize) -> Result<Manifest, Fail> {
    app.assets.require(if art { app.assets.art } else { app.assets.models })?;
    let root = asset_root(app, art);
    let selection = Selection::parse(args, allowance)?;
    if !fs::symlink_metadata(&app.assets.scratch).is_ok_and(|meta| meta.is_dir()) {
        return Err("Asset review directory is unavailable.".into());
    }
    let path = app.assets.scratch.join(format!("{}.manifest", crate::record::random_hex(16)));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| e.to_string())?;
    let mut manifest = Manifest { path, root, pin: FilePin { bytes: 0, sha256: String::new() }, art, selection, count: 0, bytes: 0 };
    let mut retained = 512usize;
    walk(&manifest.root, art, manifest.selection.model.as_deref(), &mut |path| {
        let relative = path.strip_prefix(&manifest.root).map_err(|e| e.to_string())?;
        let Some(meta) = regular(path).map_err(|e| e.to_string())? else { return Ok(()); };
        if !manifest.selection.matches(relative, &meta) { return Ok(()); }
        let pin = FilePin::read(path).map_err(|e| e.to_string())?.ok_or("Asset changed while reviewing.")?;
        let relative = relative.to_owned();
        let bytes = pin.bytes;
        let line = serde_json::to_vec(&ManifestEntry { relative, pin }).map_err(|e| e.to_string())?;
        retained += line.len() + 1;
        if retained > allowance {
            return Err(crate::i18n::storage_text("server.storage.select_assets").into());
        }
        file.write_all(&line).and_then(|_| file.write_all(b"\n")).map_err(|e| e.to_string())?;
        manifest.count += 1;
        manifest.bytes += bytes;
        Ok(())
    })?;
    file.sync_all().map_err(|e| e.to_string())?;
    manifest.pin = FilePin::read(&manifest.path).map_err(|e| e.to_string())?.ok_or("Asset review file disappeared.")?;
    Ok(manifest)
}

fn read(manifest: &Manifest) -> Result<impl Iterator<Item = Result<ManifestEntry, Fail>>, Fail> {
    if FilePin::read(&manifest.path).map_err(|e| e.to_string())? != Some(manifest.pin.clone()) {
        return Err("Asset review file changed.".into());
    }
    let file = File::open(&manifest.path).map_err(|e| e.to_string())?;
    Ok(BufReader::new(file).lines().map(|line| {
        let line = line.map_err(|e| e.to_string())?;
        serde_json::from_str(&line).map_err(|e| e.to_string().into())
    }))
}

pub(crate) fn page(manifest: &Manifest, offset: usize, limit: usize) -> Result<Value, Fail> {
    let rows = read(manifest)?.skip(offset).take(limit).map(|entry| entry.map(|item|
        json!({"id": item.relative, "bytes": item.pin.bytes}))).collect::<Result<Vec<_>, _>>()?;
    Ok(json!({"items": rows, "total": manifest.count}))
}

pub(crate) fn confirm(app: &App, manifest: &Manifest) -> Result<Value, Fail> {
    app.assets.require(if manifest.art { app.assets.art } else { app.assets.models })?;
    let activity = app.assets.activity.try_lock().map_err(|_| busy())?;
    if *activity > 0 || (manifest.art && app.art.sync_enabled()) || (!manifest.art &&
        (app.device_models.running().is_some() || app.ondevice.loaded() || app.describe.state.is_downloading() || app.describe.loaded()))
    {
        return Err(busy());
    }
    let mut count = 0usize;
    walk(&manifest.root, manifest.art, manifest.selection.model.as_deref(), &mut |path| {
        let relative = path.strip_prefix(&manifest.root).map_err(|e| e.to_string())?;
        let Some(meta) = regular(path).map_err(|e| e.to_string())? else { return Ok(()); };
        if manifest.selection.matches(relative, &meta) { count += 1; }
        Ok(())
    })?;
    let (mut removed, mut reclaimed, mut matched_paths, mut errors) = (0usize, 0u64, 0usize, 0usize);
    let mut first_error = None;
    for entry in read(manifest)? {
        let entry = entry?;
        let result = (|| {
            let path = entry.path(&manifest.root)?;
            let Some(meta) = regular(&path)? else { return Ok(None); };
            if !manifest.selection.matches(&entry.relative, &meta) { return Ok(None); }
            let Some(current) = FilePin::read(&path)? else { return Ok(None); };
            if current != entry.pin { return Ok(None); }
            matched_paths += 1;
            durable_unlink(&path)?;
            Ok::<_, io::Error>(Some(current.bytes))
        })();
        match result {
            Ok(Some(bytes)) => { reclaimed += bytes; removed += 1; }
            Ok(None) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => { errors += 1; first_error.get_or_insert_with(|| e.to_string()); }
        }
    }
    if manifest.art { app.art.refresh_disk(); }
    else { app.describe.state.refresh_bytes(); }
    let mut remaining = 0u64;
    walk(&manifest.root, manifest.art, manifest.selection.model.as_deref(), &mut |path| {
        if let Some(meta) = regular(path).map_err(|e| e.to_string())? { remaining += meta.len(); }
        Ok(())
    })?;
    let kept = count.saturating_sub(matched_paths);
    Ok(json!({"removed_count": removed, "reclaimed_bytes": reclaimed, "remaining_bytes": remaining,
        "kept_changed_or_new": kept, "error_count": errors, "error": first_error,
        "notice": Fail::from(kept_message(kept)).json()
    }))
}


pub(crate) fn kept_message(n: usize) -> decklight_view::English {
    decklight_view::English::new(format!("{n} files changed or arrived since the preview and were kept"),
        decklight_view::Text::new("server.storage.assets_kept").int("n", n as i64))
}
