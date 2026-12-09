//! Deterministic building blocks of the product search, bit-identical to the Python oracle
//! (`src/decklight/search/{play,window,determinize,honest}.py`, `src/decklight/eval/loopguard.py`).

pub mod deck_prior;
pub mod belief_world;
pub mod determinize;
pub mod honest;
pub mod loopguard;
pub mod parallel;
pub mod pyrandom;
pub mod s1;
pub mod select;
pub mod play;
pub mod stream_reality;
pub mod window;
