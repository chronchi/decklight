//! The belief replay (ygoai/belief): a player's reconstruction of the hidden information from
//! its observation stream, ported module by module.
//!
//! * [`script_index`]: what card scripts are about, read statically
//! * [`tracker`]: card identities through the stream, as vars and pools
//!
//! Trimmed copy: `bot`, `check` and `guesses` (the bot strategies) are not copied; see the crate's
//! `lib.rs`. `flow` is compiled: the tracker's hypothesis solver is the integer-flow model, backed by
//! the vendored HiGHS crate.

pub mod completion;
pub mod flow;
pub mod infer;
pub mod read_guided;
pub mod replay;
pub mod script_index;
pub mod sync;
pub mod tracker;
