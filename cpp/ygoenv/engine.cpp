// Engine (card data + scripts) and Duel: port of src/decklight/engine/{resources,duel,query}.py.
#include <algorithm>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>

#include "lauxlib.h"
#include "lua.h"
#include "ygoenv.h"

#ifdef YGOENV_RUST
// ocgshim (rust/ocgshim): apply a pile order by code after a card-creation-order setup.
extern "C" int OCG_ExtSetLocationOrder(void* duel, uint8_t p, uint32_t loc, const uint32_t* codes, size_t n);
extern "C" int OCG_ExtSetLocationOrderById(void* duel, uint8_t p, uint32_t loc, const uint32_t* ids, size_t n);
extern "C" int OCG_ExtPushForcedShuffle(void* duel, uint8_t p, uint32_t loc, const uint32_t* codes, size_t n);
extern "C" int OCG_ExtPushForcedSetCardShuffle(void* duel, const uint32_t* codes, size_t n);
extern "C" int OCG_ExtPushForcedInts(void* duel, uint32_t kind, const int32_t* values, size_t n);
extern "C" int OCG_ExtPushForcedRandomSelect(void* duel, const uint32_t* locs, size_t n);
#endif
#ifdef YGOENV_RUST
#include "ocg_clone.h"
#else
#include "duel.h"
#include "field.h"
#endif

#ifndef QUERY_CARDID
#define QUERY_CARDID 0x4000000
#endif

namespace ygo {

// Precompile a script with the core's own Lua build (same liblua.a, so the bytecode format matches) and keep
// debug info, so errors still name the file and line. The core loads it with luaL_loadbuffer (mode "bt").
// Parsing ~700 KB of system/proc scripts was most of the cost of creating a duel (NOTEBOOK 2026-10-01).
static std::string compile_lua(const std::string& src, const std::string& name) {
  lua_State* L = luaL_newstate();
  std::string out;
  if (luaL_loadbuffer(L, src.data(), src.size(), name.c_str()) == LUA_OK) {
    lua_dump(
        L, [](lua_State*, const void* p, size_t n, void* ud) {
          static_cast<std::string*>(ud)->append(static_cast<const char*>(p), n);
          return 0;
        },
        &out, 0);
  }
  lua_close(L);
  return out.empty() ? src : out;  // on a syntax error keep the source: the core reports it as usual
}

void Engine::add_card(CardData cd) {
  if (cd.setcodes.empty() || cd.setcodes.back() != 0) cd.setcodes.push_back(0);
  cards[cd.code] = std::move(cd);
}

void Engine::finalize() {
  sorted_codes.clear();
  for (auto& [code, _] : cards) sorted_codes.push_back(code);
  std::sort(sorted_codes.begin(), sorted_codes.end());
}

const std::string* Engine::script(const std::string& name) {
  {
    std::shared_lock lock(mu_);
    auto it = cache_.find(name);
    if (it != cache_.end()) return it->second.get();
  }
  std::string code;
  auto path = script_paths.find(name);
  if (path != script_paths.end()) {
    std::ifstream f(path->second, std::ios::binary);
    if (!f) return nullptr;
    std::ostringstream ss;
    ss << f.rdbuf();
    code = precompile ? compile_lua(ss.str(), name) : ss.str();
  } else {
    auto range = script_ranges.find(name);
    if (range == script_ranges.end()) return nullptr;
    std::ifstream f(range->second.path, std::ios::binary);
    if (!f) return nullptr;
    f.seekg(static_cast<std::streamoff>(range->second.offset), std::ios::beg);
    if (!f) return nullptr;
    std::string data(range->second.len, '\0');
    if (!data.empty()) {
      f.read(data.data(), static_cast<std::streamsize>(data.size()));
      if (static_cast<size_t>(f.gcount()) != data.size()) return nullptr;
    }
    code = precompile ? compile_lua(data, name) : std::move(data);
  }
  std::unique_lock lock(mu_);
  auto& slot = cache_[name];
  if (!slot) slot = std::make_unique<std::string>(std::move(code));
  return slot.get();
}

static std::array<uint64_t, 4> seed_words(uint64_t x) {
  std::array<uint64_t, 4> out;
  for (auto& w : out) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    w = z ^ (z >> 31);
  }
  return out;
}

// splitmix64 stream for our own deck permutation (mirrors vecenv.cpp's shuffled_main, so Python can reproduce it).
static uint64_t splitmix(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

void Duel::shuffle_main(uint8_t p, uint64_t seed, bool keep_top) {
#ifdef YGOENV_RUST
  if (OCG_DuelShuffleDeck(handle_, p, seed, keep_top ? 1 : 0) == 0)
    throw std::runtime_error("OCG_DuelShuffleDeck failed");
#else
  auto* pduel = static_cast<::duel*>(handle_);
  if (!pduel || !pduel->game_field) throw std::runtime_error("shuffle_decks: no core duel");
  auto& deck = pduel->game_field->player[p].list_main;  // back() is the top of the deck
  size_t n = deck.size() - (keep_top && !deck.empty() ? 1 : 0);
  uint64_t st = seed;
  for (size_t k = n; k > 1; --k) {
    size_t j = static_cast<size_t>(splitmix(st) % k);
    std::swap(deck[k - 1], deck[j]);
  }
  // current.sequence must be the new list_main index (remove_card / get_field_card index by it), and a pending
  // lazy core shuffle would re-shuffle with the shared seed.
  pduel->game_field->reset_sequence(p, LOCATION_DECK);
  pduel->game_field->core.shuffle_deck_check[p] = false;
#endif
}

void Duel::reseed_rng(uint64_t seed) {
#ifdef YGOENV_RUST
  if (OCG_DuelReseed(handle_, seed) == 0) throw std::runtime_error("OCG_DuelReseed failed");
#else
  auto* pduel = static_cast<::duel*>(handle_);
  if (!pduel) throw std::runtime_error("reseed: no core duel");
  pduel->reseed_random(seed_words(seed));
#endif
}

void Duel::read_card(void* payload, uint32_t code, OCG_CardData* d) {
  auto& cards = static_cast<Engine*>(payload)->cards;
  auto it = cards.find(code);
  if (it == cards.end()) return;
  const CardData& cd = it->second;
  d->code = cd.code;
  d->alias = cd.alias;
  d->setcodes = const_cast<uint16_t*>(cd.setcodes.data());
  d->type = cd.type;
  d->level = cd.level;
  d->attribute = cd.attribute;
  d->race = cd.race;
  d->attack = cd.attack;
  d->defense = cd.defense;
  d->lscale = cd.lscale;
  d->rscale = cd.rscale;
  d->link_marker = cd.link_marker;
}

int Duel::read_script(void* payload, OCG_Duel duel, const char* name) {
  auto* self = static_cast<Duel*>(payload);
  const std::string* src = self->engine.script(name);
  if (!src) return 0;
  return OCG_LoadScript(duel, src->data(), static_cast<uint32_t>(src->size()), name) == 1;
}

void Duel::log(void* payload, const char* str, int type) {
  if (type == OCG_LOG_TYPE_ERROR) static_cast<Duel*>(payload)->errors.emplace_back(str);
}

bool Duel::load_script(const std::string& name) {
  const std::string* src = engine.script(name);
  return src && OCG_LoadScript(handle_, src->data(), static_cast<uint32_t>(src->size()), name.c_str()) == 1;
}

Duel::Duel(Engine& engine, const DuelConfig& config) : engine(engine), config(config) {
  OCG_DuelOptions opts{};
  if (config.seed_state_set) {
    std::copy(std::begin(config.seed_state), std::end(config.seed_state), opts.seed);
  } else {
    auto seed = seed_words(config.seed);
    std::copy(seed.begin(), seed.end(), opts.seed);
  }
  opts.flags = config.flags;
  for (auto* team : {&opts.team1, &opts.team2}) {
    team->startingLP = config.lp;
    team->startingDrawCount = config.hand;
    team->drawCountPerTurn = config.draw;
  }
  opts.cardReader = &Duel::read_card;
  opts.payload1 = &engine;
  opts.scriptReader = &Duel::read_script;
  opts.payload2 = this;
  opts.logHandler = &Duel::log;
  opts.payload3 = this;
  opts.cardReaderDone = [](void*, OCG_CardData*) {};
  opts.enableUnsafeLibraries = 0;
  int status = OCG_CreateDuel(&handle_, &opts);
  if (status != OCG_DUEL_CREATION_SUCCESS) throw std::runtime_error("OCG_CreateDuel failed: " + std::to_string(status));
  for (const char* name : {"constant.lua", "utility.lua"})
    if (!load_script(name)) throw std::runtime_error(std::string("cannot load ") + name);
  if (!config.creation.empty()) {
#ifdef YGOENV_RUST
    // The creation order fixes card ids, hence the order of simultaneous triggers (tsoj's setup_duel).
    for (const auto& c : config.creation) {
      OCG_NewCardInfo info{};
      info.team = info.con = static_cast<uint8_t>(c[0]);
      info.duelist = 0;
      info.code = c[2];
      info.loc = c[1];
      info.seq = 0;
      info.pos = POS_FACEDOWN_DEFENSE;
      OCG_DuelNewCard(handle_, &info);
    }
    for (uint8_t team = 0; team < 2; ++team) {
      const auto& m = team == 0 ? config.main0 : config.main1;
      const auto& x = team == 0 ? config.extra0 : config.extra1;
      const auto& mi = config.order_ids[team * 2];
      const auto& xi = config.order_ids[team * 2 + 1];
      bool okm = !mi.empty() ? OCG_ExtSetLocationOrderById(handle_, team, LOCATION_DECK, mi.data(), mi.size()) != 0
                             : (m.empty() || OCG_ExtSetLocationOrder(handle_, team, LOCATION_DECK, m.data(), m.size()) != 0);
      bool okx = !xi.empty() ? OCG_ExtSetLocationOrderById(handle_, team, LOCATION_EXTRA, xi.data(), xi.size()) != 0
                             : (x.empty() || OCG_ExtSetLocationOrder(handle_, team, LOCATION_EXTRA, x.data(), x.size()) != 0);
      if (!okm) throw std::runtime_error("creation: cannot set the main deck order");
      if (!okx) throw std::runtime_error("creation: cannot set the Extra Deck order");
    }
#else
    throw std::runtime_error("creation order needs the Rust core (YGO_CORE=rust)");
#endif
  } else {
    for (int i = 0; i < 2; ++i) {
      uint8_t team = config.team_order[i] & 1;
      add_cards(team, LOCATION_DECK, team == 0 ? config.main0 : config.main1);
      add_cards(team, LOCATION_EXTRA, team == 0 ? config.extra0 : config.extra1);
    }
  }
  for (const auto& pl : config.setup) {
    uint32_t pos;
    switch (pl.location) {
      case LOCATION_HAND: pos = POS_FACEDOWN; break;
      case LOCATION_MZONE: pos = POS_FACEUP_ATTACK; break;
      case LOCATION_SZONE: pos = POS_FACEDOWN; break;
      case LOCATION_GRAVE: case LOCATION_REMOVED: pos = POS_FACEUP; break;
      default: throw std::invalid_argument("cannot place a card in location " + std::to_string(pl.location));
    }
    if (pl.position) pos = pl.position;
    OCG_NewCardInfo info{pl.team, 0, pl.code, pl.team, pl.location, pl.sequence, pos};
    OCG_DuelNewCard(handle_, &info);
    // Puzzle-setup hands announce no messages: seed the knowledge lists (unknown to the opponent).
    if (pl.location == LOCATION_HAND) {
      hand_known_[pl.team].push_back(0);
      hand_slot_[pl.team].push_back(0);
      hand_codes_[pl.team].push_back(pl.code);
    }
  }
#ifdef YGOENV_RUST
  for (const auto& sh : config.forced_shuffles) {
    if (!sh.codes.empty()) OCG_ExtPushForcedShuffle(handle_, static_cast<uint8_t>(sh.player), sh.location, sh.codes.data(), sh.codes.size());
  }
  for (const auto& codes : config.forced_set_shuffles) {
    if (!codes.empty()) OCG_ExtPushForcedSetCardShuffle(handle_, codes.data(), codes.size());
  }
  if (!config.forced_coins.empty()) OCG_ExtPushForcedInts(handle_, 0, config.forced_coins.data(), config.forced_coins.size());
  if (!config.forced_dice.empty()) OCG_ExtPushForcedInts(handle_, 1, config.forced_dice.data(), config.forced_dice.size());
  if (!config.forced_random_selects.empty()) {
    std::vector<uint32_t> flat;
    for (const auto& r : config.forced_random_selects) flat.insert(flat.end(), r.begin(), r.end());
    OCG_ExtPushForcedRandomSelect(handle_, flat.data(), flat.size());
  }
#endif
  OCG_StartDuel(handle_);
}

Duel::~Duel() {
  if (handle_) OCG_DestroyDuel(handle_);
}

Duel::Duel(Engine& engine, const DuelConfig& config, NoInit) : engine(engine), config(config) {}

Duel::Duel(Engine& engine, const DuelConfig& config, OCG_Duel adopted, const ViewerBook& book)
    : engine(engine), config(config), handle_(adopted) {
  // The core is the reconstruction's own (already at the viewer's decision). Everything our
  // observation encoder and knowledge memory derive from the message stream is what the viewer's
  // real env saw, identical in every consistent world: take it from its book.
  turn = book.turn;
  turn_player = book.turn_player;
  first_player = book.first_player;
  phase = book.phase;
  events = book.events;
  chain_len = book.chain_len;
  for (int p = 0; p < 2; ++p) {
    hand_known_[p] = book.hand_known[p];
    hand_slot_[p] = book.hand_slot[p];
    hand_codes_[p] = book.hand_codes[p];
    hand_maybe_[p] = book.hand_maybe[p];
  }
  knowledge_resyncs_ = book.knowledge_resyncs;
  // responses/errors/select_hint: the world's own stream (unknown) / not read by the obs.
}

void Duel::set_pending(const Bytes& msg) {
  pending_ = msg;
  has_pending_ = !msg.empty();
}

std::unique_ptr<Duel> Duel::clone_duel() const {
#ifdef YGOENV_RUST
  auto out = std::unique_ptr<Duel>(new Duel(engine, config, NoInit{}));
  out->handle_ = OCG_DuelClone(handle_, out.get());  // log() payload = the new Duel
  if (!out->handle_) throw std::runtime_error("OCG_DuelClone failed");
  out->responses = responses;
  out->errors = errors;
  out->ended = ended;
  out->winner = winner;
  out->win_reason = win_reason;
  out->turn = turn;
  out->turn_player = turn_player;
  out->first_player = first_player;
  out->phase = phase;
  out->select_hint = select_hint;
  out->record_trace = record_trace;
  out->trace = trace;
  out->events = events;
  out->chain_len = chain_len;
  for (int p = 0; p < 2; ++p) {
    out->hand_known_[p] = hand_known_[p];
    out->hand_slot_[p] = hand_slot_[p];
    out->hand_codes_[p] = hand_codes_[p];
    out->hand_maybe_[p] = hand_maybe_[p];
  }
  out->knowledge_resyncs_ = knowledge_resyncs_;
  out->hint_ = hint_;
  out->pending_ = pending_;
  out->has_pending_ = has_pending_;
  return out;
#else
  throw std::runtime_error("clone needs the Rust core");
#endif
}

void Duel::add_cards(uint8_t team, uint32_t location, const std::vector<uint32_t>& codes) {
  OCG_NewCardInfo info{};
  info.team = info.con = team;
  info.duelist = 0;
  info.loc = location;
  info.pos = POS_FACEDOWN_DEFENSE;
  for (uint32_t seq = 0; seq < codes.size(); ++seq) {
    info.code = codes[seq];
    info.seq = (config.edopro_add && location == LOCATION_DECK) ? 0 : seq;
    OCG_DuelNewCard(handle_, &info);
  }
}

static bool is_select(uint8_t t) {
  switch (t) {
    case MSG_SELECT_BATTLECMD: case MSG_SELECT_IDLECMD: case MSG_SELECT_EFFECTYN: case MSG_SELECT_YESNO:
    case MSG_SELECT_OPTION: case MSG_SELECT_CARD: case MSG_SELECT_CHAIN: case MSG_SELECT_PLACE:
    case MSG_SELECT_POSITION: case MSG_SELECT_TRIBUTE: case MSG_SORT_CHAIN: case MSG_SELECT_COUNTER:
    case MSG_SELECT_SUM: case MSG_SELECT_DISFIELD: case MSG_SORT_CARD: case MSG_SELECT_UNSELECT_CARD:
    case MSG_ROCK_PAPER_SCISSORS: case MSG_ANNOUNCE_RACE: case MSG_ANNOUNCE_ATTRIB: case MSG_ANNOUNCE_CARD:
    case MSG_ANNOUNCE_NUMBER:
      return true;
    default:
      return false;
  }
}

const Bytes* Duel::advance() {
  // A few card interactions make the core spin without ever asking for input; fail instead of hanging the worker.
  uint64_t spins = 0;
  while (!has_pending_ && !ended) {
    if (++spins > 2000000) throw std::runtime_error("core made no progress (no selection after 2M process calls)");
    int status = OCG_DuelProcess(handle_);
    uint32_t length = 0;
    auto* buf = static_cast<const uint8_t*>(OCG_DuelGetMessage(handle_, &length));
    uint32_t pos = 0;
    while (buf && pos + 4 <= length) {
      uint32_t size;
      std::memcpy(&size, buf + pos, 4);
      pos += 4;
      if (pos + size > length) throw std::runtime_error("truncated message buffer");
      const uint8_t* m = buf + pos;
      pos += size;
      if (!size) continue;
      if (record_trace) trace.emplace_back(m, m + size);
      uint8_t t = m[0];
      track_message(m, size);  // card-knowledge memory sees every message, CONTINUE and AWAITING
      if (t == MSG_RETRY) throw std::runtime_error("core rejected response at step " + std::to_string(responses.size()));
      if (t == MSG_NEW_TURN) {
        ++turn;
        turn_player = m[1] & 1;
        if (first_player < 0) first_player = turn_player;
      } else if (t == MSG_NEW_PHASE) {
        uint16_t ph;
        std::memcpy(&ph, m + 1, 2);
        phase = ph;
      } else if (t == MSG_WIN) {
        winner = m[1];
        win_reason = m[2];
        ended = true;
        break;
      } else if (t == MSG_HINT && size >= 11 && m[1] == HINT_SELECTMSG) {
        std::memcpy(&hint_, m + 3, 8);
      } else if (is_select(t)) {
        select_hint = hint_;
        hint_ = 0;
        pending_.assign(m, m + size);
        has_pending_ = true;
      }
      if (t == MSG_CHAINING) ++chain_len;
      else if (t == MSG_CHAIN_SOLVED) chain_len = chain_len > 0 ? chain_len - 1 : 0;
      else if (t == MSG_CHAIN_END) chain_len = 0;
      emit_events(m, size);
    }
    for (const auto& f : attack_fix_) {  // attacker codes, queried after the batch like Python's Duel
      auto cards = query_location(static_cast<uint8_t>(f[1]), LOCATION_MZONE);
      if (f[2] < cards.size() && cards[f[2]]) events[f[0]][2] = static_cast<int32_t>(cards[f[2]]->code);
    }
    attack_fix_.clear();
    if (status == OCG_DUEL_STATUS_END) ended = true;
    else if (status == OCG_DUEL_STATUS_AWAITING && !has_pending_ && !ended)
      throw std::runtime_error("core is awaiting a response but sent no select message");
  }
  if (has_pending_) guard_knowledge();  // resync guard at every decision
  return has_pending_ ? &pending_ : nullptr;
}

void Duel::respond(const Bytes& response) {
  if (!has_pending_) throw std::runtime_error("no pending selection");
  OCG_DuelSetResponse(handle_, response.data(), static_cast<uint32_t>(response.size()));
  responses.push_back(response);
  has_pending_ = false;
}

// ---------------------------------------------------------------- card knowledge

namespace {

uint32_t rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

// Was a card leaving (from_loc, from_pos) public to a player other than its holder?
// Mirrors Board::is_public: face-up field, GY, face-up banished / face-up Extra Deck, and
// overlay materials (always public) count.
bool source_public(uint32_t from_loc, uint32_t from_pos) {
  if (from_loc & LOCATION_OVERLAY) return true;
  if (from_loc == LOCATION_GRAVE) return true;
  if (from_loc == LOCATION_REMOVED || from_loc == LOCATION_EXTRA) return (from_pos & POS_FACEUP) != 0;
  if (from_loc == LOCATION_MZONE || from_loc == LOCATION_SZONE) return (from_pos & POS_FACEUP) != 0;
  return false;
}

}  // namespace

void Duel::unmaybe(uint8_t p, uint32_t code) {
  auto it = hand_maybe_[p].find(code);
  if (it != hand_maybe_[p].end() && --it->second <= 0) hand_maybe_[p].erase(it);
}

// Index of a floating copy of `code` in p's hand (known, slot unknown), skipping `skip`; -1 if none.
static int floating_index(const std::vector<uint8_t>& known, const std::vector<uint8_t>& slot,
                          const std::vector<uint32_t>& codes, uint32_t code, size_t skip) {
  for (size_t i = 0; i < codes.size(); ++i)
    if (i != skip && codes[i] == code && known[i] && !slot[i]) return static_cast<int>(i);
  return -1;
}

std::vector<uint32_t> Duel::hand_floating(int p) const {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < hand_codes_[p].size(); ++i)
    if (hand_known_[p][i] && !hand_slot_[p][i]) out.push_back(hand_codes_[p][i]);
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<uint32_t> Duel::hand_maybe(int p) const {
  std::vector<uint32_t> out;
  for (auto& [c, n] : hand_maybe_[p])
    for (int k = 0; k < n; ++k) out.push_back(c);
  return out;  // std::map: ascending codes
}

// Client-faithful (knowledge.py docstring): slot = the other player can point at the card (cleared by a
// shuffle); known = it knows p holds a copy of this code; maybe = floating codes after an unseen exit.
void Duel::track_message(const uint8_t* m, uint32_t size) {
  uint8_t t = m[0];
  if (t == MSG_MOVE) {
    // code u32 + from loc_info + to loc_info + reason u32 (always 29 bytes; from.seq is the
    // pre-removal index, to.seq the post-insertion index; hand adds append).
    if (size != 29) return;
    uint32_t code = rd32(m + 1);
    uint8_t fc = m[5], fl = m[6];
    uint32_t fs = rd32(m + 7), fp = rd32(m + 11);
    uint8_t tc = m[15], tl = m[16];
    uint32_t ts = rd32(m + 17), tp = rd32(m + 21);
    bool from_hand = fl == LOCATION_HAND && fc < 2;
    bool to_hand = tl == LOCATION_HAND && tc < 2;
    bool dest_public = (to_hand && from_hand && tc != fc) || (!to_hand && source_public(tl, tp));
    if (!from_hand && fc < 2 && (fl == LOCATION_MZONE || fl == LOCATION_SZONE) && !(fp & POS_FACEUP) && dest_public)
      unmaybe(fc, code);  // a face-down card revealed
    if (!from_hand && !to_hand) return;
    uint8_t old = 0, old_slot = 0;
    if (from_hand && fs < hand_known_[fc].size()) {
      auto& kn = hand_known_[fc];
      auto& sl = hand_slot_[fc];
      auto& hc = hand_codes_[fc];
      old = kn[fs];
      old_slot = sl[fs];
      kn.erase(kn.begin() + fs);
      sl.erase(sl.begin() + fs);
      hc.erase(hc.begin() + fs);
      if (!old_slot) {
        if (dest_public) {
          if (!old) {
            int j = floating_index(kn, sl, hc, code, SIZE_MAX);
            if (j >= 0) kn[j] = 0;
            else unmaybe(fc, code);
          }
        } else {  // unseen exit: each floating code may have been this card, but at most one copy left
          std::set<uint32_t> cand;
          for (size_t i = 0; i < hc.size(); ++i)
            if (kn[i] && !sl[i]) cand.insert(hc[i]);
          if (old) cand.insert(code);  // the leaving card's own code, never added twice (review F8)
          for (uint32_t c : cand) ++hand_maybe_[fc][c];
          for (size_t i = 0; i < hc.size(); ++i)
            if (kn[i] && !sl[i]) kn[i] = 0;
        }
      }
    }
    if (to_hand) {
      uint8_t known, slot;
      if (from_hand && fc == tc) {
        known = old;  // same-player reorder (defensive; move_card refuses these)
        slot = old_slot;
      } else if (from_hand) {
        known = slot = 1;  // a card changing hands: the previous holder knows what they gave
      } else {
        known = slot = ((tp & POS_FACEUP) || source_public(fl, fp)) ? 1 : 0;
      }
      uint32_t at = std::min<uint32_t>(ts, hand_known_[tc].size());
      hand_known_[tc].insert(hand_known_[tc].begin() + at, known);
      hand_slot_[tc].insert(hand_slot_[tc].begin() + at, slot);
      hand_codes_[tc].insert(hand_codes_[tc].begin() + at, code);
    }
  } else if (t == MSG_DRAW) {
    // player u8 + drawn u32 + drawn x (code u32, position u32), in hand-append order.
    if (size < 6) return;
    uint8_t player = m[1];
    uint32_t drawn = rd32(m + 2);
    if (player > 1 || size != 6 + 8 * drawn) return;
    for (uint32_t i = 0; i < drawn; ++i) {
      uint8_t up = (rd32(m + 6 + 8 * i + 4) & POS_FACEUP) ? 1 : 0;
      hand_codes_[player].push_back(rd32(m + 6 + 8 * i));
      hand_known_[player].push_back(up);
      hand_slot_[player].push_back(up);
    }
  } else if (t == MSG_CONFIRM_CARDS) {
    // viewer u8 + count u32 + count x (code u32, controller u8, location u8, sequence u32).
    if (size < 6) return;
    uint8_t viewer = m[1];
    uint32_t count = rd32(m + 2);
    if (viewer > 1 || size != 6 + 10 * count) return;
    for (uint32_t i = 0; i < count; ++i) {
      const uint8_t* e = m + 6 + 10 * i;
      uint8_t con = e[4], loc = e[5];
      uint32_t seq = rd32(e + 6);
      if (loc == LOCATION_HAND && con < 2 && viewer != con && seq < hand_known_[con].size()) {
        auto& kn = hand_known_[con];
        auto& sl = hand_slot_[con];
        if (!sl[seq] && !kn[seq]) {  // a floating copy elsewhere may be this card: drop one, else a maybe copy
          int j = floating_index(kn, sl, hand_codes_[con], hand_codes_[con][seq], seq);
          if (j >= 0) kn[j] = 0;
          else unmaybe(con, hand_codes_[con][seq]);
        }
        kn[seq] = 1;
        sl[seq] = 1;
      }
    }
  } else if (t == MSG_POS_CHANGE) {
    // code u32, controller u8, location u8, sequence u8, previous position u8, new position u8 (10 bytes; the core's
    // only reveal of a Set card). A face-down -> face-up card shows its exact code on the field, so it cannot still
    // be a maybe code in the hand (review F3).
    if (size < 10) return;
    uint32_t code = rd32(m + 1);
    uint8_t con = m[5], prev = m[8], cur = m[9];
    if (con < 2 && (prev & POS_FACEDOWN) && (cur & POS_FACEUP)) unmaybe(con, code);
  } else if (t == MSG_SHUFFLE_HAND) {
    // player u8 + count u32 + count x code u32 in the new hand order (the patched/Rust core adds
    // the 0x80000000 face-up bit to codes and count x u8 old indices: 6 + 5 * count bytes; the
    // realignment below ignores both, as knowledge.py does). Identical copies are
    // interchangeable: per code, keep the number of known instances, assign to first positions.
    // The other player loses every slot (the client zeroes the codes).
    if (size < 6) return;
    uint8_t player = m[1];
    uint32_t count = rd32(m + 2);
    if (player > 1 || (size != 6 + 4 * count && size != 6 + 5 * count)) return;
    std::vector<uint32_t> codes(count);
    for (uint32_t i = 0; i < count; ++i) codes[i] = rd32(m + 6 + 4 * i) & 0x7FFFFFFFu;
    auto& known = hand_known_[player];
    auto& hc = hand_codes_[player];
    hand_slot_[player].assign(codes.size(), 0);
    if (codes.size() != known.size() || hc.size() != known.size()) {
      known.assign(codes.size(), 0);
      hc = codes;
      hand_maybe_[player].clear();
      ++knowledge_resyncs_;
      return;
    }
    std::unordered_map<uint32_t, uint32_t> keep;
    for (size_t i = 0; i < known.size(); ++i)
      if (known[i]) ++keep[hc[i]];
    for (size_t i = 0; i < codes.size(); ++i) {
      auto it = keep.find(codes[i]);
      known[i] = (it != keep.end() && it->second > 0) ? 1 : 0;
      if (known[i]) --it->second;
    }
    hc = codes;
  }
}

void Duel::guard_knowledge() {
  for (uint8_t p = 0; p < 2; ++p) {
    size_t n = query_location(p, LOCATION_HAND).size();
    if (hand_known_[p].size() != n) {
      hand_known_[p].assign(n, 0);
      hand_slot_[p].assign(n, 0);
      hand_codes_[p].assign(n, 0);
      hand_maybe_[p].clear();
      ++knowledge_resyncs_;
    }
  }
}

// ---------------------------------------------------------------- queries

constexpr uint32_t CARD_FLAGS = QUERY_CODE | QUERY_POSITION | QUERY_TYPE | QUERY_LEVEL | QUERY_RANK |
                                QUERY_ATTRIBUTE | QUERY_RACE | QUERY_ATTACK | QUERY_DEFENSE | QUERY_BASE_ATTACK |
                                QUERY_BASE_DEFENSE | QUERY_OVERLAY_CARD | QUERY_OWNER | QUERY_STATUS |
                                QUERY_IS_PUBLIC | QUERY_LSCALE | QUERY_RSCALE | QUERY_LINK;

template <typename T>
static T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

static size_t parse_card(const uint8_t* buf, size_t pos, CardState& c) {
  while (true) {
    auto size = rd<uint16_t>(buf + pos);
    auto flag = rd<uint32_t>(buf + pos + 2);
    const uint8_t* body = buf + pos + 6;
    pos += 2 + size;
    switch (flag) {
      case QUERY_END: return pos;
      case QUERY_RACE: c.race = rd<uint64_t>(body); break;
      case QUERY_OWNER: c.owner = body[0]; break;
      case QUERY_IS_PUBLIC: c.is_public = body[0] != 0; break;
      case QUERY_LINK: c.link = rd<uint32_t>(body); c.link_marker = rd<uint32_t>(body + 4); break;
      case QUERY_OVERLAY_CARD: {
        auto n = rd<uint32_t>(body);
        c.overlay.resize(n);
        for (uint32_t i = 0; i < n; ++i) c.overlay[i] = rd<uint32_t>(body + 4 + 4 * i);
        break;
      }
      case QUERY_CODE: c.code = rd<uint32_t>(body); break;
      case QUERY_CARDID: c.cardid = rd<uint32_t>(body); break;
      case QUERY_POSITION: c.position = rd<uint32_t>(body); break;
      case QUERY_TYPE: c.type = rd<uint32_t>(body); break;
      case QUERY_LEVEL: c.level = rd<uint32_t>(body); break;
      case QUERY_RANK: c.rank = rd<uint32_t>(body); break;
      case QUERY_ATTRIBUTE: c.attribute = rd<uint32_t>(body); break;
      case QUERY_ATTACK: c.attack = rd<int32_t>(body); break;
      case QUERY_DEFENSE: c.defense = rd<int32_t>(body); break;
      case QUERY_BASE_ATTACK: c.base_attack = rd<int32_t>(body); break;
      case QUERY_BASE_DEFENSE: c.base_defense = rd<int32_t>(body); break;
      case QUERY_STATUS: c.status = rd<uint32_t>(body); break;
      case QUERY_LSCALE: c.lscale = rd<uint32_t>(body); break;
      case QUERY_RSCALE: c.rscale = rd<uint32_t>(body); break;
      default: break;
    }
  }
}

Bytes Duel::query_location_raw(uint8_t controller, uint32_t location, uint32_t flags) const {
  OCG_QueryInfo info{flags, controller, location, 0, 0};
  uint32_t length = 0;
  auto* buf = static_cast<const uint8_t*>(OCG_DuelQueryLocation(handle_, &length, &info));
  if (!buf || !length) return {};
  return Bytes(buf, buf + length);
}

std::vector<std::optional<CardState>> Duel::query_location(uint8_t controller, uint32_t location) {
  OCG_QueryInfo info{CARD_FLAGS, controller, location, 0, 0};
  uint32_t length = 0;
  auto* buf = static_cast<const uint8_t*>(OCG_DuelQueryLocation(handle_, &length, &info));
  std::vector<std::optional<CardState>> out;
  size_t pos = 4;
  uint32_t seq = 0;
  while (pos < length) {
    if (rd<uint16_t>(buf + pos) == 0) {
      out.emplace_back();
      pos += 2;
    } else {
      CardState c;
      c.controller = controller;
      c.location = location;
      c.sequence = seq;
      pos = parse_card(buf, pos, c);
      out.emplace_back(std::move(c));
    }
    ++seq;
  }
  return out;
}

Bytes Duel::query_field() const {
  uint32_t length = 0;
  auto* buf = static_cast<const uint8_t*>(OCG_DuelQueryField(handle_, &length));
  return Bytes(buf, buf + length);
}

std::vector<DebugCard> Duel::cards_debug() {
  constexpr uint32_t FLAGS = QUERY_CODE | QUERY_POSITION | QUERY_CARDID | QUERY_IS_PUBLIC;
  constexpr uint32_t LOCS[] = {LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE,
                               LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA};
  std::vector<DebugCard> out;
  for (uint8_t p = 0; p < 2; ++p)
    for (uint32_t loc : LOCS) {
      OCG_QueryInfo info{FLAGS, p, loc, 0, 0};
      uint32_t length = 0;
      auto* buf = static_cast<const uint8_t*>(OCG_DuelQueryLocation(handle_, &length, &info));
      size_t pos = 4;
      uint32_t seq = 0;
      while (pos < length) {
        if (rd<uint16_t>(buf + pos) == 0) {
          pos += 2;
        } else {
          CardState c;
          c.controller = p;
          c.location = loc;
          c.sequence = seq;
          pos = parse_card(buf, pos, c);
          DebugCard d;
          d.controller = p;
          d.location = loc;
          d.sequence = seq;
          d.position = c.position;
          d.code = c.code;
          d.cardid = c.cardid;
          d.is_public = c.is_public;
          if (loc == LOCATION_HAND && seq < hand_slot_[p].size()) d.known = hand_slot_[p][seq];
          out.push_back(d);
        }
        ++seq;
      }
    }
  return out;
}

}  // namespace ygo
