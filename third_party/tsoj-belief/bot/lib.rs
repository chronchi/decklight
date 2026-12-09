//! tsoj's bot crate, trimmed to the belief reconstruction (wsp: adopt its duel).
//!
//! Only [`belief`], [`rduel`] and [`paths`] are compiled: the strategies, searches, learned models
//! and bot binaries are not copied, and they use a newer ygo-core API than our pin. The sources are
//! his (github.com/tsoj/yugioh_ai crates/bot at c3551dc7), unmodified apart from this file,
//! `belief/mod.rs`, `belief/completion.rs` and the response trace in `belief/replay/{mod,step}.rs`
//! (see the comments there). Attribution: tsoj/yugioh_ai, AGPL-3.0-or-later.
pub mod belief;
pub mod paths;
pub mod rduel;
