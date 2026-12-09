// OCG_DuelClone: one function more than the OCG C API (`third_party/ygopro-core/ocgapi.h`).
// Implemented by the Rust shim (`rust/ocgshim`); the C++ core has no such symbol,
// so this header is only used in the Rust build (`-DYGOENV_RUST=1`).
#pragma once

#include "ocgapi.h"

#ifdef __cplusplus
extern "C" {
#endif

// payload3: the clone's logHandler payload (the original's would log into the original duel).
OCG_Duel OCG_DuelClone(OCG_Duel duel, void* payload3);

// Honest-search root hooks (ygo-zero: src/decklight/search/determinize.py root_reshuffle): per-world deck order
// and duel RNG. Return 1 on success, 0 on an invalid handle.
int OCG_DuelShuffleDeck(OCG_Duel duel, uint8_t p, uint64_t seed, uint8_t keep_top);
int OCG_DuelReseed(OCG_Duel duel, uint64_t seed);

#ifdef __cplusplus
}
#endif
