//! Pure helpers for the embedded per-unit asset archives.
//!
//! The upgrade itself (migration, stale-unit replacement, primer recovery, Trash cleanup) is
//! `decklight_storage::prep::prepare`, shared with the isolated-root tests on vast; `build.rs` writes the `UNITS`
//! table for it. This module only keeps the client-only static server's path rule.

/// A request path relative to the web root that cannot escape it (the client-only static server).
pub fn safe_rel(rel: &str) -> bool {
    !rel.is_empty() && !rel.split('/').any(|p| p.is_empty() || p == "." || p == "..")
}

#[cfg(test)]
mod tests {
    use super::*;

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
