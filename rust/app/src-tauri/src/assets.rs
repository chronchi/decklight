//! Pure helpers for the embedded per-unit asset archives.
//!
//! `build.rs` writes the `UNITS` table (one archive per unit, ids from `scripts/app/build_app_assets.py`); `lib.rs`
//! unpacks only the stale units and serves the client statically meanwhile. This module stays dependency-free so its
//! unit tests run on the laptop with `rustc --test` (the app crate itself only builds for Android).

/// When a unit is unpacked. `Shell` is the client (served first); `Library` is everything the engine, the deck
/// catalog and the lobby need; `Bot` is the product's belief data and the raw opponent's prior, unpacked by the
/// background loader after the client can connect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Shell,
    Library,
    Bot,
}

impl Phase {
    /// The phase name as written in `assets.json` (and printed in the loader's progress).
    pub fn parse(s: &str) -> Option<Phase> {
        match s {
            "shell" => Some(Phase::Shell),
            "library" => Some(Phase::Library),
            "bot" => Some(Phase::Bot),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Phase::Shell => "shell",
            Phase::Library => "library",
            Phase::Bot => "bot",
        }
    }
}

pub struct Unit {
    pub name: &'static str,
    pub id: &'static str,
    pub phase: Phase,
    /// Paths this unit owns, removed before it is unpacked again (a tree, or the files of the FILES unit).
    pub remove: &'static [&'static str],
    /// Paths that must exist once this unit is in place (checked after unpacking it, and for a skipped unit too).
    pub required: &'static [&'static str],
    pub archive: &'static [u8],
}

/// Is this unit stale? `migrated` is the one-time upgrade from the old single archive (`.assets_id`, no `.assets/`
/// markers): every unit is stale once then.
pub fn is_stale(unit: &Unit, marker: impl Fn(&str) -> Option<String>, migrated: bool) -> bool {
    migrated || marker(unit.name).as_deref().map(str::trim) != Some(unit.id)
}

/// Units whose on-disk marker is missing or holds another id.
pub fn stale_units<'a>(
    units: &'a [Unit],
    marker: impl Fn(&str) -> Option<String>,
    migrated: bool,
) -> Vec<&'a Unit> {
    units.iter().filter(|u| is_stale(u, &marker, migrated)).collect()
}

/// Every unit of one phase, in `assets.json` order.
pub fn in_phase<'a>(units: &'a [Unit], phase: Phase) -> Vec<&'a Unit> {
    units.iter().filter(|u| u.phase == phase).collect()
}

/// The first required path that is not there, for a fail-loud startup check. `exists` is the caller's filesystem
/// lookup so this stays testable without a temp dir.
pub fn first_missing<'a>(required: &'a [&'a str], exists: impl Fn(&str) -> bool) -> Option<&'a str> {
    required.iter().copied().find(|rel| !exists(rel))
}

/// A request path relative to the web root that cannot escape it (the client-only static server).
pub fn safe_rel(rel: &str) -> bool {
    !rel.is_empty() && !rel.split('/').any(|p| p.is_empty() || p == "." || p == "..")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(name: &'static str, id: &'static str) -> Unit {
        Unit { name, id, phase: Phase::Library, remove: &[], required: &[], archive: &[] }
    }

    fn marked(name: &'static str, id: &'static str, phase: Phase, required: &'static [&'static str]) -> Unit {
        Unit { name, id, phase, remove: &[], required, archive: &[] }
    }

    fn markers(items: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        let items: Vec<_> = items.iter().map(|(n, id)| (*n, id.to_string())).collect();
        move |name| items.iter().find(|(n, _)| *n == name).map(|(_, id)| id.clone())
    }

    #[test]
    fn matching_units_are_skipped() {
        let units = [unit("web", "aaa"), unit("onnx", "bbb")];
        let stale = stale_units(&units, markers(&[("web", "aaa"), ("onnx", "bbb")]), false);
        assert!(stale.is_empty());
    }

    #[test]
    fn changed_or_missing_markers_are_stale() {
        let units = [unit("web", "aaa"), unit("onnx", "bbb"), unit("decks-pool", "ccc")];
        let stale = stale_units(&units, markers(&[("web", "old"), ("onnx", "bbb")]), false);
        let names: Vec<_> = stale.iter().map(|u| u.name).collect();
        assert_eq!(names, ["web", "decks-pool"]);
    }

    #[test]
    fn migration_makes_every_unit_stale() {
        let units = [unit("web", "aaa"), unit("onnx", "bbb")];
        let stale = stale_units(&units, markers(&[("web", "aaa"), ("onnx", "bbb")]), true);
        assert_eq!(stale.len(), 2);
    }

    #[test]
    fn marker_values_are_trimmed() {
        let units = [unit("web", "aaa")];
        assert!(stale_units(&units, markers(&[("web", "aaa\n")]), false).is_empty());
    }

    #[test]
    fn phases_partition_every_unit_in_order() {
        let units = [
            marked("web", "1", Phase::Shell, &[]),
            marked("card-data", "2", Phase::Library, &[]),
            marked("belief", "3", Phase::Bot, &[]),
            marked("onnx", "4", Phase::Library, &[]),
        ];
        let names = |p| in_phase(&units, p).iter().map(|u| u.name).collect::<Vec<_>>();
        assert_eq!(names(Phase::Shell), ["web"]);
        assert_eq!(names(Phase::Library), ["card-data", "onnx"]);
        assert_eq!(names(Phase::Bot), ["belief"]);
        assert_eq!(
            in_phase(&units, Phase::Shell).len()
                + in_phase(&units, Phase::Library).len()
                + in_phase(&units, Phase::Bot).len(),
            units.len()
        );
    }

    #[test]
    fn phase_names_round_trip_and_unknown_ones_are_rejected() {
        for p in [Phase::Shell, Phase::Library, Phase::Bot] {
            assert_eq!(Phase::parse(p.key()), Some(p));
        }
        assert_eq!(Phase::parse("Bot"), None);
        assert_eq!(Phase::parse(""), None);
    }

    #[test]
    fn a_unit_with_no_required_paths_is_complete() {
        assert_eq!(first_missing(&[], |_| false), None);
    }

    #[test]
    fn the_first_required_path_that_is_gone_is_reported() {
        let need = ["third_party/CardScripts.pack", "third_party/CardScripts"];
        // A skipped unit whose marker exists but whose tree was deleted: the second path is gone.
        let missing = first_missing(&need, |rel| rel.ends_with(".pack"));
        assert_eq!(missing, Some("third_party/CardScripts"));
        assert_eq!(first_missing(&need, |_| true), None);
    }

    #[test]
    fn static_paths_cannot_escape_the_root() {
        assert!(safe_rel("index.html"));
        assert!(safe_rel("render/board.js"));
        assert!(safe_rel("assets/boot-mark.svg"));
        for bad in ["", "/", "..", "../secret", "web/../../x", "./x", "a//b"] {
            assert!(!safe_rel(bad), "{bad:?} must be rejected");
        }
    }
}
