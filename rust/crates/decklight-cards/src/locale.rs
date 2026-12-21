//! Per-locale card text (plan `docs/plans/i18n.md` §6): `locale/<tag>/texts.cdb`, one SQLite table per language,
//! built by `scripts/app/build_card_text.py` (rows: `id`, `name`, `desc`, `pend_desc`, `monster_desc`; empty or
//! missing fields fall back to English at the caller).
//!
//! Roots are searched in order and the first root holding `<tag>/texts.cdb` wins per tag: the installed card pack's
//! `locale/`, then the shipped card-data unit's (`data/cache/app/locale` in a checkout and under the app root on a
//! phone, both the same relative path). A table is opened read-only on the first lookup of its tag, one handle per
//! tag for the life of the process: a table that cannot be opened is reported once and then answers "no text".

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{Connection, OpenFlags};

/// Pack member and shipped-unit directory: `locale/<tag>/texts.cdb` (mirror of `build_card_pack.LOCALES_DIR`).
pub const LOCALES_DIR: &str = "locale";
pub const TEXTS_FILE: &str = "texts.cdb";

/// One card's translated fields. `None` per field = untranslated (the reader shows the English text).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LocaleRow {
    pub name: Option<String>,
    pub desc: Option<String>,
    pub pend_desc: Option<String>,
    pub monster_desc: Option<String>,
}

/// A BCP-47-ish tag usable as a directory name (`pt-BR`, `fr`, `zh-Hant`).
pub fn valid_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 35
        && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The base language of a tag (`pt-BR` -> `pt`).
pub fn base_language(tag: &str) -> &str {
    tag.split(['-', '_']).next().unwrap_or(tag)
}

pub struct CardLocales {
    roots: Vec<PathBuf>,
    /// tag -> `texts.cdb`, first root wins.
    tables: BTreeMap<String, PathBuf>,
    /// One handle per tag, opened on the first lookup (`None` = unreadable, reported once).
    open: Mutex<BTreeMap<String, Option<Connection>>>,
}

impl std::fmt::Debug for CardLocales {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CardLocales").field("roots", &self.roots).field("tags", &self.tags()).finish()
    }
}

impl CardLocales {
    /// Discover `locale/<tag>/texts.cdb` under each root, in order (the active pack's tables win over the unit's).
    /// A missing or unreadable root is not an error: it just has no locales.
    pub fn discover(roots: &[PathBuf]) -> CardLocales {
        let mut tables: BTreeMap<String, PathBuf> = BTreeMap::new();
        for root in roots {
            let Ok(rd) = std::fs::read_dir(root) else { continue };
            for ent in rd.flatten() {
                let dir = ent.path();
                let Some(tag) = dir.file_name().and_then(|n| n.to_str()) else { continue };
                if !valid_tag(tag) || tables.contains_key(tag) {
                    continue;
                }
                let table = dir.join(TEXTS_FILE);
                if table.is_file() {
                    tables.insert(tag.to_string(), table);
                }
            }
        }
        CardLocales { roots: roots.to_vec(), tables, open: Mutex::new(BTreeMap::new()) }
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// The tags whose tables were found at startup, sorted.
    pub fn tags(&self) -> Vec<String> {
        self.tables.keys().cloned().collect()
    }

    /// The tags whose table actually opens: what the lobby advertises (a broken table is English, not offered).
    pub fn available(&self) -> Vec<String> {
        self.tags().into_iter().filter(|t| self.with(t, |_| ()).is_some()).collect()
    }

    /// The tag to answer a request in: the exact tag, else the loaded tag of the same base language when there is
    /// exactly one (`pt` -> `pt-BR`), else `None` (English).
    pub fn resolve(&self, requested: &str) -> Option<String> {
        let want = requested.trim().replace('_', "-");
        if want.is_empty() {
            return None;
        }
        if let Some(tag) = self.tables.keys().find(|t| t.eq_ignore_ascii_case(&want)) {
            return Some(tag.clone());
        }
        let base = base_language(&want);
        let mut same_base = self
            .tables
            .keys()
            .filter(|t| base_language(t).eq_ignore_ascii_case(base))
            .peekable();
        match (same_base.next(), same_base.peek()) {
            (Some(only), None) => Some(only.clone()),
            _ => None,
        }
    }

    /// Run `f` with the table handle for `tag`, opened read-only on first use. An unreadable table is reported
    /// once and then answers "no text".
    fn with<F, R>(&self, tag: &str, f: F) -> Option<R>
    where
        F: FnOnce(&Connection) -> R,
    {
        let path = self.tables.get(tag)?.clone();
        let mut open = self.open.lock().unwrap();
        let slot = open.entry(tag.to_string()).or_insert_with(|| open_table(&path));
        slot.as_ref().map(f)
    }

    /// One card's translated fields in `tag`'s table; `None` when the table has no row (nothing to show).
    pub fn row(&self, tag: &str, code: u32) -> Option<LocaleRow> {
        self.with(tag, |con| {
            let mut st = con
                .prepare_cached("SELECT name, desc, pend_desc, monster_desc FROM texts WHERE id=?")
                .ok()?;
            let row = st
                .query_row([code as i64], |r| {
                    Ok(LocaleRow {
                        name: r.get::<_, Option<String>>(0)?,
                        desc: r.get::<_, Option<String>>(1)?,
                        pend_desc: r.get::<_, Option<String>>(2)?,
                        monster_desc: r.get::<_, Option<String>>(3)?,
                    })
                })
                .ok()?;
            Some(LocaleRow {
                name: non_empty(row.name),
                desc: non_empty(row.desc),
                pend_desc: non_empty(row.pend_desc),
                monster_desc: non_empty(row.monster_desc),
            })
        })?
    }
}

/// An empty string is "not translated", the same rule as the builder's NULL.
fn non_empty(s: Option<String>) -> Option<String> {
    s.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Open one locale table read-only. SQLite opens a non-database file lazily, so a schema probe decides: a table
/// that cannot answer the card-text query is reported once and answers "no text" for its tag.
fn open_table(path: &Path) -> Option<Connection> {
    let report = |e: &dyn std::fmt::Display| {
        eprintln!("ALERT cards: locale table {} unreadable ({e}); its cards stay English", path.display());
    };
    match Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY) {
        Ok(con) => match con.prepare("SELECT name, desc, pend_desc, monster_desc FROM texts LIMIT 0").err() {
            None => Some(con),
            Some(e) => {
                report(&e);
                None
            }
        },
        Err(e) => {
            report(&e);
            None
        }
    }
}

/// The Pendulum Effect part of a combined English card text (`cards.cdb` holds
/// `[ Pendulum Effect ] … -------- [ Monster Effect ] …` for a Pendulum card; `Texts::effect_text` collapses the
/// newlines, so this works on the collapsed text as well as on the raw rows): everything between the pendulum
/// marker and the divider (or the next `[ … ]` header). `None` when the text has no pendulum part.
pub fn pendulum_effect(desc: &str) -> Option<String> {
    // ASCII-only lowering keeps byte offsets identical, so the found index slices `desc` and `low` alike.
    let low = desc.to_ascii_lowercase();
    let start = ["[ pendulum effect ]", "[pendulum effect]"]
        .iter()
        .find_map(|m| low.find(m).map(|i| i + m.len()))?;
    let rest = &desc[start..];
    let low_rest = &low[start..];
    let mut end = rest.len();
    if let Some(i) = low_rest.find("---") {
        end = end.min(i);
    }
    for marker in ["[ monster effect ]", "[monster effect]"] {
        if let Some(i) = low_rest.find(marker) {
            end = end.min(i);
        }
    }
    let text = rest[..end].trim();
    if text.is_empty() { None } else { Some(text.to_string()) }
}

/// The monster part of a combined Pendulum text: what follows `[ Monster Effect ]` (or `[ Flavor Text ]`), or `None`
/// when the text has no such header (a non-Pendulum card).
pub fn monster_effect(desc: &str) -> Option<String> {
    let low = desc.to_ascii_lowercase();
    let start = ["[ monster effect ]", "[monster effect]", "[ flavor text ]", "[flavor text]"]
        .iter()
        .find_map(|m| low.find(m).map(|i| i + m.len()))?;
    let text = desc[start..].trim();
    if text.is_empty() { None } else { Some(text.to_string()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(path: &std::path::Path, rows: &[(u32, Option<&str>, Option<&str>, Option<&str>)]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let con = Connection::open(path).unwrap();
        con.execute(
            "CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT, pend_desc TEXT, monster_desc TEXT)",
            [],
        )
        .unwrap();
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)", []).unwrap();
        for (id, name, desc, pend) in rows {
            con.execute("INSERT INTO texts VALUES (?,?,?,?,NULL)", rusqlite::params![id, name, desc, pend]).unwrap();
        }
        con.execute("INSERT INTO meta VALUES ('lang','pt-BR')", []).unwrap();
    }

    #[test]
    fn discovers_first_root_wins_and_resolves_base_language() {
        let tmp = std::env::temp_dir().join(format!("dllocale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let pack = tmp.join("pack");
        let unit = tmp.join("unit");
        table(&pack.join("locale/pt-BR/texts.cdb"), &[(1, Some("Nome"), Some("Texto"), None)]);
        // The unit's pt-BR is shadowed by the pack's; the unit's fr is the only one.
        table(&unit.join("locale/pt-BR/texts.cdb"), &[(1, Some("Outro"), None, None)]);
        table(&unit.join("locale/fr/texts.cdb"), &[(1, Some("Nom"), None, None)]);
        let l = CardLocales::discover(&[pack.join("locale"), unit.join("locale")]);
        assert_eq!(l.tags(), vec!["fr", "pt-BR"]);
        assert_eq!(l.row("pt-BR", 1).unwrap().name.as_deref(), Some("Nome"));
        assert_eq!(l.row("pt-BR", 2), None, "no row for the code");
        assert_eq!(l.resolve("pt-BR").as_deref(), Some("pt-BR"));
        assert_eq!(l.resolve("pt").as_deref(), Some("pt-BR"), "base language of the requested tag");
        assert_eq!(l.resolve("fr-CA").as_deref(), Some("fr"));
        assert_eq!(l.resolve("de"), None);
        assert_eq!(l.resolve("en"), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn empty_fields_are_untranslated_and_a_broken_table_is_reported_not_used() {
        let tmp = std::env::temp_dir().join(format!("dllocale-empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        table(&tmp.join("locale/pt-BR/texts.cdb"), &[(1, Some("  "), Some("Texto"), None)]);
        std::fs::create_dir_all(tmp.join("locale/xx")).unwrap();
        std::fs::write(tmp.join("locale/xx/texts.cdb"), b"not a database").unwrap();
        let l = CardLocales::discover(&[tmp.join("locale")]);
        let row = l.row("pt-BR", 1).unwrap();
        assert_eq!(row.name, None);
        assert_eq!(row.desc.as_deref(), Some("Texto"));
        assert_eq!(l.available(), vec!["pt-BR"], "a table that does not open is not offered");
        assert_eq!(l.row("xx", 1), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pendulum_effect_splits_the_combined_english_text() {
        // Raw rows carry newlines and `\r`; `Texts::effect_text` collapses them to single spaces.
        let raw = "[ Pendulum Effect ]\r\nAdd 1 card.\r\nYou can only use this once per turn.\r\n\
                   ----------------------------------------\r\n[ Monster Effect ]\r\nWhen summoned: draw 1.\r\n\r\n\
                   * The above text is unofficial.";
        assert_eq!(
            pendulum_effect(raw).as_deref(),
            Some("Add 1 card.\r\nYou can only use this once per turn.")
        );
        let collapsed = "[ Pendulum Effect ] Add 1 card. You can only use this once per turn. \
                         ---------------------------------------- [ Monster Effect ] When summoned: draw 1.";
        assert_eq!(
            pendulum_effect(collapsed).as_deref(),
            Some("Add 1 card. You can only use this once per turn.")
        );
        // A monster effect with no pendulum part.
        assert_eq!(pendulum_effect("When summoned: draw 1."), None);
        // A pendulum part with no divider ends at the next header.
        assert_eq!(pendulum_effect("[ Pendulum Effect ]\nX.\n[ Monster Effect ]\nY.").as_deref(), Some("X."));
        // An empty pendulum part is "no text", not an empty marker.
        assert_eq!(pendulum_effect("[ Pendulum Effect ]\n--------\n[ Monster Effect ]\nY."), None);
    }
}
