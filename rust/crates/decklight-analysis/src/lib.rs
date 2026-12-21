//! Game analysis v1 (`docs/design/analysis-v1.md`): the v2 record model, its §5 invariants and the
//! decision table (§2), shared by `decklight analyze`, the app's Ask tools and the corpus jobs.
//!
//! The Python reference is `src/decklight/analysis/{records2,table}.py`; `tests/parity.rs` proves the
//! rebuilt tables equal the ones Python stored for every fixture.

pub mod cli;
pub mod complete;
pub mod metrics;
pub mod record;
pub mod scoring;
pub mod table;
pub mod tools;
pub mod validate;
pub mod view;

pub use complete::{complete_v2, completing_sink, ctx_of, ctx_of_tool, unknown_codes};
pub use record::{FORMAT, Opt, Pick, Record, Row, StepId, Valid};
pub use table::{
    Ctx, find_root, match_path_public, opt_rows, row, same, table_from_full, table_from_seat, table_of, window,
};
pub use validate::{invariant_errors, problems, schema_errors, validate};
