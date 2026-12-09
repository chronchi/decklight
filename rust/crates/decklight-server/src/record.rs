//! Match record v2 (`docs/design/analysis-v1.md` §1): the shared writer lives in `decklight-record` so the
//! EDOPro LAN host writes the same base document; the server finishes each record with its decision table
//! (`decklight_analysis::complete_v2`) before saving. Re-exported here so `crate::record::*` callers are unchanged.

pub use decklight_record::*;
