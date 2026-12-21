//! decklight web server (A2c): the unchanged `web/` client plays a full game over the Python protocol, plus match
//! record v1 and the SQLite history index.

pub mod artsync;
pub mod bgjob;
pub mod ask;
pub mod cards_search;
pub mod decks;
pub mod describe;
pub mod describe_enc;
pub mod i18n;
pub mod images;
pub mod journal;
pub mod online;
pub mod product;
pub mod raw;
pub mod record;
pub mod room;
pub mod server;
pub mod startup;
pub mod storage;
pub mod storage_assets;
pub mod userdecks;

pub use server::{App, Config, build_app, build_library, build_state, run, run_staged, run_stages};
pub use startup::{Startup, Stage};

pub use server::build_app_staged;
