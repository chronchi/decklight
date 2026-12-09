// C++ port of the Python reference env (src/decklight/engine/{duel,query,actions,obs,env}.py).
// The contract test (tests/engine/test_cpp_env.py) requires identical observations, step for step.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ocgapi.h"
#include "ocgapi_constants.h"

namespace ygo {

using Bytes = std::vector<uint8_t>;

constexpr uint32_t CARD_MARINE_DOLPHIN = 78734254;
constexpr uint32_t CARD_TWINKLE_MOSS = 13857930;

// ---------------------------------------------------------------- engine / duel

struct CardData {
  uint32_t code = 0, alias = 0;
  std::vector<uint16_t> setcodes;  // 0-terminated for the core
  uint32_t type = 0, level = 0, attribute = 0;
  uint64_t race = 0;
  int32_t attack = 0, defense = 0;
  uint32_t lscale = 0, rscale = 0, link_marker = 0;
};

// A script stored inside a packed file (CardScripts.pack): read [offset, offset + len) from `path`.
struct ScriptRange {
  std::string path;
  uint64_t offset = 0;
  uint32_t len = 0;
};

class Engine {
 public:
  std::unordered_map<uint32_t, CardData> cards;
  std::vector<uint32_t> sorted_codes;  // for the ANNOUNCE_CARD fallback
  std::unordered_map<std::string, std::string> script_paths;
  std::unordered_map<std::string, ScriptRange> script_ranges;  // packed scripts, next to script_paths
  bool precompile = true;  // cache scripts as Lua bytecode

  void add_card(CardData cd);
  void finalize();  // call once after all add_card
  // Script source, loaded lazily and cached; nullptr if unknown. Thread-safe.
  const std::string* script(const std::string& name);

 private:
  std::shared_mutex mu_;
  std::unordered_map<std::string, std::unique_ptr<std::string>> cache_;
};

struct Placement {  // puzzle start, see duel.py Placement
  uint8_t team;
  uint32_t code, location, sequence, position;
};

struct DuelConfig {
  std::vector<uint32_t> main0, extra0, main1, extra1;
  uint64_t seed = 0;
  uint64_t flags = DUEL_MODE_MR5 | DUEL_TCG_SEGOC_NONPUBLIC;
  uint32_t lp = 8000, hand = 5, draw = 1;
  std::vector<Placement> setup;
  // Replays made elsewhere store the core's 4 x u64 seed state, not our u64 seed (ADR 0010). When
  // seed_state_set is true it replaces seed_words(seed).
  bool seed_state_set = false;
  uint64_t seed_state[4] = {0, 0, 0, 0};
  // The order the teams' cards are added to the core; it changes the duel (card ids). Multirole
  // adds room team 0 first, which is core team 1 when room team 1 goes first (ADR 0010).
  uint8_t team_order[2] = {0, 1};
  // EDOPro/Multirole add every main-deck card at sequence 0 (deck order = list order, card ids in list
  // order); we pass the list index, so core field::add_card puts the second card at the bottom (sequence 1).
  // Replays made by EDOPro servers need their way (NOTEBOOK 2026-11-01 "A2b-2").
  bool edopro_add = false;
  // Creation order for belief-replay worlds (tsoj's `setup_duel` default): (team, LOCATION_*, code) in the
  // order the cards are created (sequence 0 each), then main0/main1 and extra0/extra1 are applied as the
  // pile orders. Card ids (= effect ids, so the order of simultaneous triggers) follow creation order.
  // Needs the Rust core (OCG_ExtSetLocationOrder); the C++ core throws.
  std::vector<std::array<uint32_t, 3>> creation;
  // Pile orders by unique card id (bottom first) when known; they preserve the reconstruction's copy
  // identities (duplicate codes) so the response stream's indices resolve to the same cards.
  // Index: team * 2 + (0 = main deck, 1 = Extra Deck).
  std::array<std::vector<uint32_t>, 4> order_ids;
  // The observed coin/dice/shuffle/random-select outcomes of the world (belief replay): queued
  // before the duel starts so our replay of the same response stream comes out the same.
  struct ForcedShuffle {
    uint32_t player = 0, location = 0;
    std::vector<uint32_t> codes;
  };
  std::vector<ForcedShuffle> forced_shuffles;
  std::vector<std::vector<uint32_t>> forced_set_shuffles;
  std::vector<int32_t> forced_coins, forced_dice;
  std::vector<std::array<uint32_t, 4>> forced_random_selects;
};

struct CardState {
  uint32_t controller = 0, location = 0, sequence = 0;
  uint32_t code = 0, position = 0, type = 0, level = 0, rank = 0, attribute = 0;
  uint64_t race = 0;
  int32_t attack = 0, defense = 0, base_attack = 0, base_defense = 0;
  uint32_t owner = 0, status = 0, cardid = 0;
  bool is_public = false;
  uint32_t lscale = 0, rscale = 0, link = 0, link_marker = 0;
  std::vector<uint32_t> overlay;
  uint32_t overlay_index = 0;
};

struct ChainLink {
  uint32_t code, controller, location, sequence, position;
  uint32_t trig_controller, trig_location, trig_sequence;
  uint64_t description;
};

// One card anywhere on the board, for honest-search determinization: its identity (code),
// its creation id (cardid, deterministic given the creation order) and whether the opponent
// knows a HAND card's identity. Queried with CODE | POSITION | CARDID | IS_PUBLIC only.
struct DebugCard {
  uint32_t controller = 0, location = 0, sequence = 0;
  uint32_t position = 0, code = 0, cardid = 0;
  bool is_public = false;
  uint8_t known = 0;  // hand_slot_: 1 = the other player can point at this HAND card (knows its identity)
};

// The viewer's bookkeeping an adopted world starts from (Env::viewer_book / Env::adopt): exactly the
// fields Env::adopt and the adopting Duel take from the source, serialized so a world can be adopted
// from another core's env (the real duel on the C++ core, the world on the Rust core: the two
// modules' types cannot share objects, shared-engine plan step 2 C). Defined below (it uses the
// history-row layout) but the adopting Duel ctor only needs the declaration.
struct ViewerBook;

class Duel {
 public:
  Duel(Engine& engine, const DuelConfig& config);
  // Belief adopt (wsp): own a core duel built by the in-process reconstruction (`OCG_ExtBeliefAdopt`)
  // and take the message-derived state from the viewer's `book` (the viewer's real env: what the
  // viewer saw is identical in every consistent world). Pending message via `set_pending`.
  Duel(Engine& engine, const DuelConfig& config, OCG_Duel adopted, const ViewerBook& book);
  void set_pending(const Bytes& msg);
  ~Duel();
  Duel(const Duel&) = delete;
  Duel& operator=(const Duel&) = delete;
  // A full, independent copy at the current decision (Rust build only: needs
  // OCG_DuelClone; throws std::runtime_error on the C++ core).
  std::unique_ptr<Duel> clone_duel() const;

  // Run until a response is needed (returns the raw select message) or the duel ends (nullptr).
  const Bytes* advance();
  void respond(const Bytes& response);

    std::vector<std::optional<CardState>> query_location(uint8_t controller, uint32_t location);
    Bytes query_field() const;
    std::vector<DebugCard> cards_debug();  // every card of both players (DECK/HAND/MZONE/SZONE/GRAVE/REMOVED/EXTRA)
    // Honest-search root reshuffle (search/determinize.py root_reshuffle): permute the cards still in player `p`'s
    // deck with our own splitmix64 Fisher-Yates (same multiset, so the public state is unchanged; no core RNG, no
    // message), fix up `sequence` and clear a pending core shuffle. `keep_top` leaves the top card (back()) in place.
    void shuffle_main(uint8_t p, uint64_t seed, bool keep_top = false);
    // Replace the duel's RNG state: future coin/dice/effect shuffles then differ per world (the C core has no API).
    void reseed_rng(uint64_t seed);
    Bytes query_location_raw(uint8_t controller, uint32_t location, uint32_t flags) const;
    const Bytes* pending_msg() const { return has_pending_ ? &pending_ : nullptr; }

    Engine& engine;
    DuelConfig config;
    bool record_trace = false;  // opt-in raw message trace; training paths leave it off
    std::vector<Bytes> trace;   // every raw message in order, exactly like Python Duel.trace
   std::vector<Bytes> responses;
   std::vector<std::string> errors;
   bool ended = false;
   int winner = -1, win_reason = 0;
   int turn = 0, turn_player = 0, first_player = -1, phase = 0;
   // Public history events of both players, in order (src/decklight/engine/events.py public_events; NOTEBOOK
   // 2026-11-10 14:30): option row (10) + actor, turn, phase, public, the history_log layout.
   std::vector<std::array<int32_t, 14>> events;
   int chain_len = 0;  // open chain links as a client counts them (CHAINING / CHAIN_SOLVED / CHAIN_END)
   uint64_t select_hint = 0;  // HINT_SELECTMSG sent just before the pending select message (0 = none)
   // Card-knowledge memory (docs/design/obs_spec.md v2 annex): per hand seq, whether the other player
   // knows the card's identity (+ the true codes, for the shuffle realignment). Lockstep with
   // HandMemory in src/decklight/engine/knowledge.py.
   std::vector<uint8_t> hand_known_[2];
   std::vector<uint8_t> hand_slot_[2];   // the other player can point at this card (no shuffle since)
   std::vector<uint32_t> hand_codes_[2];
   std::map<uint32_t, int> hand_maybe_[2];  // floating codes after an unseen exit from the hand
   std::vector<uint32_t> hand_floating(int p) const;  // known, slot unknown; sorted
   std::vector<uint32_t> hand_maybe(int p) const;     // sorted, with multiplicity
   int knowledge_resyncs_ = 0;
   int knowledge_resyncs() const { return knowledge_resyncs_; }

  private:
   OCG_Duel handle_ = nullptr;
   struct NoInit {};  // clone_duel: build without creating a core duel
   Duel(Engine& engine, const DuelConfig& config, NoInit);
   uint64_t hint_ = 0;
   Bytes pending_;
   bool has_pending_ = false;
   void add_cards(uint8_t team, uint32_t location, const std::vector<uint32_t>& codes);
   void emit_events(const uint8_t* m, uint32_t size);  // public_events of one message into `events`
   std::vector<std::array<uint32_t, 3>> attack_fix_;   // (event index, con, seq): attacker codes, after the batch
   void track_message(const uint8_t* m, uint32_t size);  // fold one raw message into hand_known_
   void unmaybe(uint8_t p, uint32_t code);
   void guard_knowledge();  // resync guard: lengths vs queried hand sizes at every decision
  bool load_script(const std::string& name);
  static int read_script(void* payload, OCG_Duel duel, const char* name);
  static void read_card(void* payload, uint32_t code, OCG_CardData* data);
  static void log(void* payload, const char* str, int type);
};

// ---------------------------------------------------------------- decisions

enum Kind : int32_t {
  SUMMON = 1, SPSUMMON, REPOS, MSET, SSET, ACTIVATE, ATTACK, TO_BATTLE, TO_MAIN2, TO_END, PASS, YES, NO,
  OPTION, SELECT, UNSELECT, FINISH, CANCEL, PLACE, POSITION, NUMBER, ATTRIBUTE, RACE, DECLARE, SORT,
  COUNTER, RPS,
};

struct CardRef {
  uint32_t code = 0, controller = 0, location = 0, sequence = 0, position = 0;
  bool operator==(const CardRef&) const = default;
};

struct Option {
  Kind kind;
  bool has_card = false;
  CardRef card;
  uint32_t code = 0;
  uint64_t desc = 0;
  int64_t arg = 0;
};

class Decision {
 public:
  explicit Decision(int msg_type, int player) : msg_type(msg_type), player(player) {}
  virtual ~Decision() = default;
  virtual std::vector<Option> options() = 0;
  virtual std::unique_ptr<Decision> clone() const = 0;
  // Returns true and fills `response` once the selection is complete.
  bool choose(int index, Bytes& response);

  int msg_type, player;
  int step = 0;
  std::vector<CardRef> selected;

 protected:
  virtual bool apply(const Option& opt, int index, Bytes& response) = 0;
};

using CodePool = std::function<std::set<uint32_t>()>;
std::unique_ptr<Decision> make_decision(const Bytes& msg, Engine& engine, const CodePool& pool);
bool is_declarable(const CardData& cd, const std::vector<uint64_t>& opcodes);

// E5b profiling: per-replay accumulators, dumped to stderr when YGOENV_PROFILE=1.
// Off by default; each timed region is a single branch on a cached flag.
struct Prof {
  uint64_t advance_us = 0, decide_us = 0, options_us = 0;
  uint64_t qloc_us = 0, qfield_us = 0, board_rest_us = 0;
  uint64_t history_us = 0, keymatch_us = 0, fill_us = 0, respond_us = 0;
  uint64_t steps = 0, boards = 0, autos = 0, keys = 0, fills = 0, declares = 0;
  uint64_t lqueries = 0;  // E5b: query_location calls made by the light replay path
  void clear() { *this = Prof{}; }
  void dump(const char* what) const;
};
bool prof_on();
uint64_t now_us();

// ---------------------------------------------------------------- observation

constexpr int OBS_VERSION = 1;
constexpr int MAX_CARDS = 160, CARD_COLS = 21;
constexpr int MAX_CHAIN = 16, CHAIN_COLS = 5;
constexpr int MAX_OPTIONS = 64, ACTION_COLS = 10;
constexpr int HISTORY = 32, HISTORY_COLS = 13;
constexpr int HISTORY_MAX = 512;  // long salient window (obs v2); v1 HISTORY stays the reference
constexpr int HLOG_COLS = 14;     // history_log: stored option row (10) + actor, turn, phase, public
constexpr int GLOBAL_COLS = 24;

// Option kinds with no information for future decisions (obs.SALIENT_SKIP in Python).
inline bool is_salient(Kind k) { return k != PASS && k != PLACE; }

// One observation; the bindings expose these as numpy views.
struct Obs {
  std::array<int32_t, MAX_CARDS * CARD_COLS> cards{};
  std::array<uint8_t, MAX_CARDS> card_mask{};
  std::array<uint8_t, MAX_CARDS> card_known{};  // obs v2: 1 = remembered opp hidden card, 2 = own known to opp
  std::array<int32_t, MAX_CARDS> known_code{};  // obs v2: remembered passcode for card_known == 1 rows
  std::array<int32_t, MAX_CARDS> priv_code{};  // privileged critic (RL v2 part B): true code of every
                                               // row hidden from the viewer (!visible, code column 0), else 0
  std::array<int32_t, GLOBAL_COLS> global{};
  std::array<int32_t, MAX_CHAIN * CHAIN_COLS> chain{};
  std::array<uint8_t, MAX_CHAIN> chain_mask{};
  std::array<int32_t, MAX_OPTIONS * ACTION_COLS> actions{};
  std::array<uint8_t, MAX_OPTIONS> action_mask{};
  std::array<int32_t, HISTORY * HISTORY_COLS> history{};
  std::array<uint8_t, HISTORY> history_mask{};
  std::array<int32_t, HISTORY_MAX * HISTORY_COLS> hist_long{};
  std::array<uint8_t, HISTORY_MAX> hist_long_mask{};
  // What a client records (own decisions + the opponent's public events): the observable history window.
  std::array<int32_t, HISTORY * HISTORY_COLS> obs_history{};
  std::array<uint8_t, HISTORY> obs_history_mask{};
  void clear() { *this = Obs{}; }
};

struct Row {
  CardState card;
  bool visible;
};

struct HistoryEntry {
  std::array<int32_t, ACTION_COLS> row;
  int actor, turn, phase;
  bool is_public;
};

class Board {
 public:
  Board(Duel& duel, int me, Prof* prof = nullptr);
  int row_of(const CardRef* ref) const;
  uint32_t option_code(const Option& opt) const;
  std::set<uint32_t> visible_codes() const;
  std::array<int32_t, ACTION_COLS> option_row(const Option& opt, int msg_type, int step) const;
  void fill(Obs& obs, const Duel& duel, int msg_type, const std::vector<CardRef>& selected) const;
  static bool is_public(const CardState& c);

  int me;
  std::vector<Row> rows;
  int truncated = 0;

 private:
  std::unordered_map<uint64_t, int> index_;
  std::unordered_map<uint64_t, int> counts_;
  uint32_t lp_[2];
  std::vector<ChainLink> chain_;
};

HistoryEntry history_entry(const Board& board, const Option& opt, int msg_type, int step, int turn, int phase);
// One recorded entry as seen by `me` (shared by the v1 and the long salient window).
void write_history_row(int32_t* o, const HistoryEntry& e, int me, int turn);

// The viewer's bookkeeping an adopted world starts from (Env::viewer_book / Env::adopt): exactly the
// fields Env::adopt and the adopting Duel take from the source.
struct ViewerBook {
  // Duel: what the observation encoder and the knowledge memory derive from the viewer's message stream.
  int32_t turn = 0, turn_player = 0, first_player = -1, phase = 0, chain_len = 0, knowledge_resyncs = 0;
  std::vector<std::array<int32_t, HLOG_COLS>> events;
  std::array<std::vector<uint8_t>, 2> hand_known, hand_slot;
  std::array<std::vector<uint32_t>, 2> hand_codes;
  std::array<std::map<uint32_t, int>, 2> hand_maybe;
  // Env: the recorded windows and the prompt ordinal.
  std::vector<HistoryEntry> history, ohist;
  std::vector<uint8_t> ohist_event;  // per ohist entry: 1 = public event, 0 = decision
  uint64_t events_seen = 0;
  int64_t dec_seq = 0;
};

// Versioned, self-describing binary of a ViewerBook: magic + version + every container's length,
// fixed-width little-endian ints. `decode` throws a clear std::runtime_error on a wrong magic, an
// unknown version, a truncated or an over-long input.
Bytes encode_viewer_book(const ViewerBook& book);
ViewerBook decode_viewer_book(const Bytes& bytes);

// ---------------------------------------------------------------- env

class Env {
 public:
  Env(Engine& engine, DuelConfig config, bool auto_single = true);
  // Both return false once the duel is over (obs untouched then).
  bool reset(Obs& obs);
  bool step(int index, Obs& obs);

   // Replay a whole choice prefix with a single call (speed plan E5): reset, step every
   // choice, and fill `obs` only for the final pending decision. Every other side effect
   // (history entries, knowledge, `choices`, `decisions`, `truncated`) is identical to
   // calling `reset` + `step` per choice. Returns false if the duel ended (like `step`;
   // `obs` is untouched then). Throws `std::out_of_range` on an out-of-range index, exactly
   // like `step` (the Python callers count that as `replay_error`).
   bool replay(const std::vector<int>& choices, Obs& obs);
   // Belief-replay world: reset, then apply each core response (hex) exactly; single-option
  // decisions the reconstruction answered are matched against their trace entry. Throws when a
  // response is not offered at the current decision (the world's state or creation order differs).
  bool replay_raw(const std::vector<std::string>& responses_hex, Obs& obs);
  // Belief adopt (wsp): make `source`'s duel state (history windows, card knowledge, turn/phase/
  // events) the bookkeeping of a NEW env whose core is the reconstruction's own duel (`handle`
  // from the in-process `belief_adopt`, pending prompt `pending_hex`). The adopted duel is at the
  // viewer's next decision; `obs` is its observation (false when the duel has no decision).
  //
  // `viewer` is the searcher's seat whose observation `source` is. Rows and identities copied from
  // `source` that the viewer never saw (a decision by the other seat that was not public, a hand
  // card's code the viewer never learned) are BLANKED: the world may fill the other seat's
  // observation (rollouts), and its simulated opponent must not read the real opponent's private
  // actions or cards. Rows and identities created in the world afterwards are untouched. The
  // pending message must belong to `viewer` (the reconstruction stops at its prompt).
  static std::unique_ptr<Env> adopt(Engine& engine, DuelConfig config, const Env& source, int viewer,
                                    uint64_t handle, const std::string& pending_hex, bool auto_single, Obs& obs);
  // The same, from the source env's serialized `viewer_book()`: the source env then lives in another
  // core's extension module (the real duel on the C++ core, the world on the Rust core), where its
  // types cannot be passed here. One implementation: the Env overload encodes and calls this. The
  // C++-core build throws (the reconstruction's duel is a Rust `OCG_Duel`).
  static std::unique_ptr<Env> adopt(Engine& engine, DuelConfig config, const Bytes& book, int viewer,
                                    uint64_t handle, const std::string& pending_hex, bool auto_single, Obs& obs);
  // Everything an adopted world takes from `source` (the fields above), versioned and serialized.
  // Throws when the env has no duel (a book is only meaningful once one is running).
  Bytes viewer_book() const;
  // The seat `source` was observed from for an adopted world (-1 for a normal env).
  int adopted_viewer() const { return viewer_; }
  // Semantic replay (Determinizer.sample's inner loop): reset, then for each (key, rank)
   // find the legal option whose option_row columns [0,2,3,4,5,6,7,8] equal key, taking the
   // rank-th copy or the last copy when fewer exist (exactly `find_by_key_rank`), step it
   // and record the resolved index. Stops at the first failure. Returns (num resolved,
   // reason): reason is "no_key" (no legal option has the key), "replay_error" (the duel
   // ended before all keys were consumed, or a step threw, e.g. out-of-range), or "" when
   // every key resolved. When every key resolved, `obs` holds the final pending decision,
   // or is untouched with `ok=false` if the duel ended exactly at the end (the caller then
   // runs its obs-equality check, which treats None as a mismatch, as the Python loop does).
   // `resolved` holds the indices resolved before the stop (all of them on success).
   struct ReplayKeysResult {
     bool ok = false;  // false = duel ended (obs untouched); true = obs holds the final decision
     std::vector<int> resolved;
     std::string reason;  // "" on success, else "no_key" | "replay_error"
   };
   ReplayKeysResult replay_keys(const std::vector<std::array<int32_t, 8>>& keys,
                                const std::vector<int>& ranks, Obs& obs);

    bool done() const { return duel_->ended; }
    int winner() const { return duel_->winner; }
    // The seat to act. Throws when there is no pending decision (the duel is over or not started):
    // it used to read the null decision and segfault (shared-engine step 2 C).
    int player() const;
    int num_options() const { return static_cast<int>(opts_.size()); }
    const Duel& duel() const { return *duel_; }
    void set_record_trace(bool on) {
      record_trace_ = on;
      if (duel_) duel_->record_trace = on;
    }
    // Root reshuffle + core-RNG reseed of both decks (search/determinize.py root_reshuffle). Applied at a pending
    // decision, after the root obs check; it changes no observation and no option (deck cards are not obs rows and a
    // response resolves against core.select_cards pointers), only the future draw order and random stream. Throws
    // when there is no duel or no decision: a silent no-op would give a world the true draw order.
    void shuffle_decks(uint64_t seed);
    void reseed(uint64_t seed);
    bool has_duel() const { return static_cast<bool>(duel_); }
    bool has_decision() const { return static_cast<bool>(dec_); }
    int msg_type() const { return dec_ ? dec_->msg_type : -1; }
    int dec_player() const { return dec_ ? dec_->player : -1; }
    int dec_step() const { return dec_ ? dec_->step : -1; }
    // Monotonic id of the pending decision object (increments for every new core message; a
    // multi-step selection keeps its id), like DuelSession.current_prompt_id.
    int64_t dec_seq() const { return dec_seq_; }
    const std::vector<CardRef>& selected() const {
      static const std::vector<CardRef> kEmpty;
      return dec_ ? dec_->selected : kEmpty;
    }
    const std::vector<Option>& options() const { return opts_; }
    const Bytes* pending_msg() const {
      if (!duel_) return nullptr;
      return duel_->pending_msg();
    }
    const std::vector<int>& get_choices() const { return choices; }
    int knowledge_resyncs() const { return duel_->knowledge_resyncs(); }
    std::vector<uint32_t> hand_floating(int p) const { return duel_->hand_floating(p); }
    std::vector<uint32_t> hand_maybe(int p) const { return duel_->hand_maybe(p); }
    int history_len() const { return static_cast<int>(history_.size()); }
    std::vector<DebugCard> cards() { return duel_->cards_debug(); }
   // A full, independent copy at the current decision (Rust build only; the C++
   // build throws std::runtime_error("clone needs the Rust core")). VecEnv is untouched.
   std::unique_ptr<Env> clone() const;
   // A copy of the pending Decision with independent pick state (nullptr when none). The engine,
   // card DB and message stay shared and untouched, so cloning is cheap.
   std::unique_ptr<Decision> clone_decision() const { return dec_ ? dec_->clone() : nullptr; }
   // All recorded entries in absolute form: stored row (10) + actor, turn, phase, public.
   std::vector<std::array<int32_t, HLOG_COLS>> history_log() const;
   // The observation from `viewer`'s side at the current position (A4 hints and review: the value
   // net must never see the other seat's hand). Pending decision: its options; game over: none.
   void fill_obs_as(Obs& obs, int viewer);

  std::vector<int> choices;
  int decisions = 0, truncated = 0;
  // Core prompts answered so far (one per core response, not per step: a multi-pick selection
  // is several steps). The belief-replay bridge names a decision's cut by this ordinal.
  int core_responses() const { return duel_ ? static_cast<int>(duel_->responses.size()) : 0; }
  // Every core response submitted so far, as hex (the belief-replay bridge's `items` dump
  // replays the prefix with these bytes; our step choices are not 1:1 with core responses).
  std::vector<std::string> core_responses_hex() const;

 private:
  Engine& engine_;
  DuelConfig config_;
  bool auto_single_;
  std::unique_ptr<Duel> duel_;
  std::unique_ptr<Decision> dec_;
  int64_t dec_seq_ = 0;
  std::unique_ptr<Board> board_;
  std::vector<Option> opts_;
  std::vector<HistoryEntry> history_;
  std::vector<HistoryEntry> ohist_;    // decisions + the duel's public events, in order (obs_history)
  std::vector<uint8_t> ohist_event_;   // per ohist_ entry: 1 = public event, 0 = decision
  size_t events_seen_ = 0;             // duel_->events consumed into ohist_
  int viewer_ = -1;                    // adopted worlds: the searcher's seat (foreign private rows blanked)
  void pull_events();
  void clear_ohist() { ohist_.clear(); ohist_event_.clear(); events_seen_ = 0; }
  Prof prof_;
  bool record_trace_ = false;
    bool prof_on_ = false;
   // E5b light replay path: when true, intermediate replay steps skip the full Board and
   // record history entries from per-option card queries (exactly equivalent; see env.cpp).
   // Set only inside replay()/replay_keys() via LightScope (RAII: always cleared on exit),
   // so the step()/reset() path is untouched.
   bool light_ = false;

   friend struct LightScope;

   void next_decision();
   bool adopt_pending();  // build dec_/opts_ from the adopted duel's pending message (no advance)
   std::set<uint32_t> known_codes(int p);
   void take(int index, bool record);
   bool settle(Obs& obs);
   // E5b light path: per-step cache of single-location queries, keyed by
   // (controller, location). Cleared at every decision (board state changes).
   using LocCache = std::vector<std::pair<uint64_t, std::vector<std::optional<CardState>>>>;
   const std::vector<std::optional<CardState>>& light_loc(uint32_t con, uint32_t loc, LocCache& cache);
   // {code column, entry publicity for a non-revealing kind}: the exact equivalent of
   // (Board::option_code, history_entry.is_public) for one option, querying at most the
   // option card's own location. Revealing kinds are always public (caller applies that).
   std::pair<uint32_t, bool> light_opt(const Option& opt, LocCache& cache);
   HistoryEntry light_history(const Option& opt, int msg_type, int step, int turn, int phase,
                              LocCache& cache);
   // Settle without building the output obs (replay fast path): runs the auto-single loop,
   // records truncation, and leaves opts_/board_ ready for the next take. Identical state
   // effects to settle(); only the Obs fill is skipped.
   bool settle_fast();
   void fill_obs(Obs& obs);

 public:
  // The current pending decision's observation (false when the duel ended). The belief-world test
  // compares a world's root keys with the true game's.
  bool current_obs(Obs& obs);

 private:
   void fill_history(Obs& obs, int me) const;
};

}  // namespace ygo

// ---------------------------------------------------------------- batched env

namespace ygo {

struct Deck {
  std::vector<uint32_t> main, extra;
};

// A finished game, enough to replay it (Env with the same config + choices).
struct Episode {
  int deck0, deck1;
  uint64_t seed;
  int64_t index = -1;  // position in the schedule (scheduled mode), else -1
  int winner, turns;
  std::vector<int> choices;
  int dags = 0;  // 1 = this episode started from a DAGS prefix (mid-game start)
};

// A mid-game start (RL v2 DAGS): final (shuffled) deck orders + duel seed/hand/draw/lp/setup
// plus the prefix of option indices to replay inside start_episode. The episode begins at the
// first live decision after the prefix; the prefix decisions are never returned by recv.
struct DagsStart {
  std::vector<uint32_t> main0, extra0, main1, extra1;
  uint64_t seed = 0;
  std::vector<int> prefix;
  uint32_t hand = 5, draw = 1, lp = 8000;
  std::vector<Placement> setup;
};

// N envs stepped in parallel by a persistent thread pool. Finished envs restart at once with a fresh
// (deck0, deck1, seed) drawn from a per-env splitmix64 stream, so the whole run is reproducible from `seed`.
class VecEnv {
 public:
  VecEnv(Engine& engine, std::vector<Deck> decks, int num_envs, int num_threads, uint64_t seed, bool auto_single);
  ~VecEnv();
  void reset();
  void step(const int32_t* actions);  // actions[num_envs]
  // Async mode (envpool send/recv): envs step independently; a slow env never blocks the others.
  void async_reset();  // queue an episode start for every env (like reset(), but returns at once)
  void send(const int32_t* ids, const int32_t* actions, int n);  // queue env ids[k] with actions[k]
  std::vector<int32_t> recv(int min_ready, int max_ready);
  std::vector<Episode> pop_finished();
  // Scheduled mode (evaluation): play exactly these (deck0, deck1, seed) games, in order, then go idle.
  // Idle envs have player = -1 and an empty action mask, and ignore their action. Call before reset().
  void set_schedule(std::vector<Episode> games);
  int64_t remaining() const;  // scheduled games not finished yet
  // DAGS (RL v2): with probability `p` start non-scheduled episodes mid-game from one of `starts`
  // (uniform pick). `p = 0` (the default) consumes no extra random numbers: behaviour is
  // bit-identical to no starts. Bad prefixes (duel ends / choice out of range during the replay)
  // fall back to a normal start and count as `dags_bad`. Call before reset().
  void set_starts(std::vector<DagsStart> starts, double p, uint64_t seed);
  // Pass-rate curriculum: draw DAGS starts proportionally to `weights` (len == len(starts),
  // each >= 0, sum > 0) instead of uniformly. No call = uniform = bit-identical to before.
  void set_start_weights(std::vector<double> weights);
  // Grouped starts (GRPO): each new non-scheduled episode consumes the next index of `start_indices`
  // (indices into the `starts` list, which may also hold synthetic fresh starts: empty prefix with
  // already-shuffled mains) and records a unique group id in `group[i]` = plan base + cursor /
  // `group_size`. Mutex-protected: worker threads consume one entry each. A new plan gets fresh ids
  // (monotonic counter), so a group id never collides with an older plan's. When the plan is
  // exhausted the episode starts normally with group = -1. No call = no grouping = bit-identical.
  void set_start_plan(std::vector<int32_t> start_indices, int group_size);
  int64_t dags_used() const { return dags_used_.load(); }
  int64_t dags_bad() const { return dags_bad_.load(); }
  // Cut an episode after n decisions (0 = never): it finishes with winner TRUNCATED_WINNER (RL rollouts).
  void set_max_decisions(int n);
  // Train-pool restriction (overfitting rule): ordinary (non-scheduled, non-DAGS,
  // non-ga) episodes draw deck0/deck1 from [0, n) only. No call = all decks =
  // bit-identical to before. Gauntlet decks stay in the list only as the ga slice.
  void set_pool_count(int n);
  // Gauntlet pool (deck-aware RL league): with probability `p` a non-scheduled,
  // non-DAGS episode draws both decks uniformly from decks[start, start+count)
  // (the gauntlet slice of the deck list) instead of the whole list, and flags
  // ga[i] = 1 for it. `p = 0` (the default) consumes no extra random numbers:
  // behaviour is bit-identical to no gauntlet pool. Call before reset().
  // Mixed mode (`mixed=true`, overfitting rule): one seat gets a train deck from
  // [0, pool_count) (or the whole list when no pool count was set) and the other
  // a gauntlet deck from the slice; which seat holds the gauntlet deck is random
  // (per-env RNG) and flagged ga[i] = 1 (seat 0) or 2 (seat 1). Old mode keeps
  // ga = 1. `mixed=false` (default) is bit-identical to before.
  void set_ga_share(double p, int start, int count, bool mixed = false);
  static constexpr int TRUNCATED_WINNER = 3;

  const int num_envs;
  std::vector<Obs> obs;          // obs[i]: the decision now pending in env i
  std::vector<int32_t> player;   // who acts in obs[i]
  std::vector<int32_t> winner;   // after step: winner of the episode that just ended in env i, else -1
  std::vector<uint8_t> done;     // after step: env i finished an episode (obs[i] is the next one's start)
  std::vector<int64_t> game;     // schedule index of the game now in env i (-1: idle or unscheduled)
  std::vector<uint8_t> dags;       // dags[i]: the episode now in env i started from a prefix
  std::vector<uint8_t> dags_last;  // dags_last[i]: the episode that just ended in env i did (valid with done[i])
  std::vector<uint8_t> ga;         // ga[i]: the episode now in env i is gauntlet-vs-gauntlet
  std::vector<int32_t> deck0;      // deck indices of the episode now in env i (-1: DAGS prefix or idle)
  std::vector<int32_t> deck1;
  std::vector<uint64_t> deal_seed;  // duel seed of the episode now in env i (0: idle; DAGS: the start's seed)
  std::vector<int32_t> start;      // start[i]: index into the starts list of the DAGS episode
                                   // now in env i (-1: not a DAGS episode)
  std::vector<int32_t> group;      // group[i]: grouped-start id of the episode now in env i (-1: ungrouped)

 private:
  Engine& engine_;
  std::vector<Deck> decks_;
  bool auto_single_;
  std::vector<std::unique_ptr<Env>> envs_;
  std::vector<uint64_t> rng_;
  std::vector<Episode> current_, finished_;
  std::vector<Episode> schedule_;
  bool scheduled_ = false;
  size_t next_game_ = 0;
  int64_t unfinished_ = 0;
  std::vector<uint64_t> dags_rng_;
  std::vector<DagsStart> starts_;
  double dags_p_ = 0.0;
  std::vector<double> start_cum_;  // cumulative start weights (empty = uniform, bit-identical)
  double start_total_ = 0.0;
  // Grouped starts (set_start_plan): shared cursor over plan_indices_ (mutex-protected) and a
  // monotonic group counter so every plan push gets fresh ids.
  std::vector<int32_t> plan_indices_;
  size_t plan_cursor_ = 0;
  int plan_group_size_ = 1;
  int64_t plan_base_ = 0;
  bool plan_active_ = false;
  int64_t group_next_ = 0;
  mutable std::mutex plan_mu_;
  double ga_p_ = 0.0;
  int ga_start_ = 0, ga_count_ = 0;
  bool ga_mixed_ = false;
  int pool_count_ = 0;  // 0 = unset = all decks (bit-identical to before)
  std::atomic<int64_t> dags_used_{0}, dags_bad_{0};
  std::vector<uint8_t> idle_;
  std::vector<std::exception_ptr> errors_;
  const int32_t* actions_ = nullptr;
  bool resetting_ = false;
  int max_decisions_ = 0;

  // pool
  std::vector<std::thread> workers_;
  mutable std::mutex mu_;
  std::condition_variable cv_work_, cv_done_, cv_ready_;
  uint64_t generation_ = 0;
  int pending_ = 0;
  std::atomic<int> next_{0};
  bool stop_ = false;
  // async mode: per-env HELD (caller owns obs[i]) / QUEUED / RUNNING / READY, FIFO queues
  enum class Slot : uint8_t { HELD, QUEUED, RUNNING, READY };
  std::vector<Slot> slot_;
  std::deque<int> queue_;  // QUEUED ids waiting for a worker
  std::deque<int> ready_;  // READY ids in completion order, not yet returned by recv
  std::vector<int32_t> pending_action_;  // per-env action copy for queued work
  std::vector<char> pending_reset_;      // per-env reset flag for queued work
  void run_all();
  void worker();
  void work(int i, int32_t action, bool reset_flag);
  void start_episode(int i);
  bool try_dags(int i, Episode& ep);  // true = a prefix start was installed (dags[i] = 1)
  bool try_plan_start(int i, Episode& ep);  // true = the next planned start was installed (group[i] >= 0)
  bool install_start(int i, size_t idx, Episode& ep);  // builds/replays starts_[idx]; false = bad start
  void require_all_held() const;
};

}  // namespace ygo
