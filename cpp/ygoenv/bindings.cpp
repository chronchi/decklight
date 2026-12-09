// pybind11 module `decklight._ygoenv`. Thin: the Python wrapper is src/decklight/engine/cpp_env.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ygoenv.h"

#ifdef YGOENV_RUST
// ocgshim (rust/ocgshim): the in-process belief reconstruction (wsp: adopt its duel).
extern "C" char* OCG_ExtBeliefAdopt(const char* req, size_t len);
extern "C" char* OCG_ExtBeliefItems(const char* req, size_t len);
extern "C" char* OCG_ExtBeliefSeatItems(const char* req, size_t len);
extern "C" void OCG_ExtBeliefFreeStr(char* p);
extern "C" void OCG_ExtBeliefFreeDuel(void* duel);
#endif

namespace py = pybind11;
using namespace ygo;

// The module name is _ygoenv, or _ygoenv_rs in the Rust build (-Dcore=rust).
#ifndef YGOENV_MODULE
#define YGOENV_MODULE _ygoenv
#endif

namespace {

template <typename T, size_t N>
py::array_t<T> arr(const std::array<T, N>& a, std::vector<py::ssize_t> shape) {
  py::array_t<T> out(shape);
  std::memcpy(out.mutable_data(), a.data(), N * sizeof(T));
  return out;
}

py::object to_dict(const Obs& o) {
  py::dict d;
  d["cards"] = arr(o.cards, {MAX_CARDS, CARD_COLS});
  d["card_mask"] = arr(o.card_mask, {MAX_CARDS}).attr("astype")("bool");
  d["global"] = arr(o.global, {GLOBAL_COLS});
  d["chain"] = arr(o.chain, {MAX_CHAIN, CHAIN_COLS});
  d["chain_mask"] = arr(o.chain_mask, {MAX_CHAIN}).attr("astype")("bool");
  d["actions"] = arr(o.actions, {MAX_OPTIONS, ACTION_COLS});
  d["action_mask"] = arr(o.action_mask, {MAX_OPTIONS}).attr("astype")("bool");
  d["history"] = arr(o.history, {HISTORY, HISTORY_COLS});
  d["history_mask"] = arr(o.history_mask, {HISTORY}).attr("astype")("bool");
  d["hist_long"] = arr(o.hist_long, {HISTORY_MAX, HISTORY_COLS});
  d["hist_long_mask"] = arr(o.hist_long_mask, {HISTORY_MAX}).attr("astype")("bool");
  d["obs_history"] = arr(o.obs_history, {HISTORY, HISTORY_COLS});
  d["obs_history_mask"] = arr(o.obs_history_mask, {HISTORY}).attr("astype")("bool");
  d["card_known"] = arr(o.card_known, {MAX_CARDS});
  d["known_code"] = arr(o.known_code, {MAX_CARDS});
  d["priv_code"] = arr(o.priv_code, {MAX_CARDS});
  return d;
}

// Zero-copy view of one field across all envs: shape (N, *shape), rows strided by sizeof(Obs).
template <typename T>
py::array view(py::object owner, std::vector<Obs>& obs, const T* first, std::vector<py::ssize_t> shape, const char* dtype) {
  std::vector<py::ssize_t> full{static_cast<py::ssize_t>(obs.size())}, strides{sizeof(Obs)};
  py::ssize_t inner = sizeof(T);
  for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
    strides.insert(strides.begin() + 1, inner);
    inner *= *it;
  }
  full.insert(full.end(), shape.begin(), shape.end());
  return py::array(py::dtype(dtype), full, strides, first, owner);
}

}  // namespace

PYBIND11_MODULE(YGOENV_MODULE, m) {
  m.attr("OBS_VERSION") = OBS_VERSION;

#ifdef YGOENV_BELIEF
  // tsoj's belief reconstruction, in-process (wsp: adopt). `request` is the world request JSON
  // (viewer's stream + init + completion); the answer carries `handle` on success.
  m.def("belief_adopt",
        [](const std::string& request) -> std::string {
          std::string out;
          {
            py::gil_scoped_release nogil;
            char* p = OCG_ExtBeliefAdopt(request.data(), request.size());
            if (p) {
              out.assign(p);
              OCG_ExtBeliefFreeStr(p);
            }
          }
          return out;
        },
        py::arg("request"), "the belief reconstruction on the viewer's stream; JSON in, JSON out");
  m.def("belief_items",
        [](const std::string& request) -> std::string {
          std::string out;
          {
            py::gil_scoped_release nogil;
            char* p = OCG_ExtBeliefItems(request.data(), request.size());
            if (p) {
              out.assign(p);
              OCG_ExtBeliefFreeStr(p);
            }
          }
          return out;
        },
        py::arg("request"), "the viewer's observation stream of a game record (the reconstruction's input)");
  m.def("belief_seat_items",
        [](const std::string& request) -> std::string {
          std::string out;
          {
            py::gil_scoped_release nogil;
            char* p = OCG_ExtBeliefSeatItems(request.data(), request.size());
            if (p) {
              out.assign(p);
              OCG_ExtBeliefFreeStr(p);
            }
          }
          return out;
        },
        py::arg("request"), "the viewer's observation stream rebuilt from one seat's stream (no record)");
  m.def("belief_free_duel",
        [](uint64_t handle) {
          if (handle) OCG_ExtBeliefFreeDuel(reinterpret_cast<void*>(static_cast<uintptr_t>(handle)));
        },
        py::arg("handle"), "drop a reconstructed duel no env took");
#endif

  // Every bound type is module-local: `_ygoenv` (C++ core) and `_ygoenv_rs` (Rust core) bind the same C++
  // types in one process (shared-engine plan step 2), and pybind11 otherwise refuses the second registration
  // ("generic_type: type Engine is already registered"). Instance methods only cross the boundary inside one
  // module (python holds one Env per module); nothing passes a type between the modules.
  py::class_<Engine>(m, "Engine", py::module_local())
      .def(py::init<>())
      .def("add_card",
           [](Engine& e, uint32_t code, uint32_t alias, std::vector<uint16_t> setcodes, uint32_t type, uint32_t level,
              uint32_t attribute, uint64_t race, int32_t attack, int32_t defense, uint32_t lscale, uint32_t rscale,
              uint32_t link_marker) {
             e.add_card({code, alias, std::move(setcodes), type, level, attribute, race, attack, defense, lscale,
                         rscale, link_marker});
           })
      .def("set_scripts", [](Engine& e, std::unordered_map<std::string, std::string> paths) { e.script_paths = std::move(paths); })
      .def("finalize", &Engine::finalize)
      .def_readwrite("precompile", &Engine::precompile)
      .def_property_readonly("num_cards", [](Engine& e) { return e.cards.size(); });

  py::class_<DuelConfig>(m, "DuelConfig", py::module_local())
      .def(py::init([](std::vector<uint32_t> main0, std::vector<uint32_t> extra0, std::vector<uint32_t> main1,
                       std::vector<uint32_t> extra1, uint64_t seed, uint64_t flags, uint32_t lp, uint32_t hand,
                       uint32_t draw, std::vector<std::tuple<uint8_t, uint32_t, uint32_t, uint32_t, uint32_t>> setup,
                       std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> creation,
                       std::vector<std::vector<uint32_t>> order_ids,
                       std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint32_t>>> forced_shuffles,
                       std::vector<std::vector<uint32_t>> forced_set_shuffles, std::vector<int32_t> forced_coins,
                       std::vector<int32_t> forced_dice, std::vector<std::array<uint32_t, 4>> forced_random_selects,
                       std::vector<uint64_t> seed_state) {
             DuelConfig c{std::move(main0), std::move(extra0), std::move(main1), std::move(extra1), seed, flags, lp, hand, draw, {}};
             for (auto& [team, code, loc, seq, pos] : setup) c.setup.push_back({team, code, loc, seq, pos});
             for (auto& [team, loc, code] : creation) c.creation.push_back({team, loc, code});
             for (size_t k = 0; k < 4 && k < order_ids.size(); ++k) c.order_ids[k] = std::move(order_ids[k]);
             for (auto& [p, loc, codes] : forced_shuffles) c.forced_shuffles.push_back({p, loc, std::move(codes)});
             c.forced_set_shuffles = std::move(forced_set_shuffles);
             c.forced_coins = std::move(forced_coins);
             c.forced_dice = std::move(forced_dice);
             c.forced_random_selects = std::move(forced_random_selects);
             if (seed_state.size() == 4) {
               c.seed_state_set = true;
               std::copy(seed_state.begin(), seed_state.end(), c.seed_state);
             }
             return c;
           }),
           py::arg("main0"), py::arg("extra0"), py::arg("main1"), py::arg("extra1"), py::arg("seed"), py::arg("flags"),
           py::arg("lp"), py::arg("hand"), py::arg("draw"),
           py::arg("setup") = std::vector<std::tuple<uint8_t, uint32_t, uint32_t, uint32_t, uint32_t>>{},
           py::arg("creation") = std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{},
           py::arg("order_ids") = std::vector<std::vector<uint32_t>>{},
           py::arg("forced_shuffles") = std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint32_t>>>{},
           py::arg("forced_set_shuffles") = std::vector<std::vector<uint32_t>>{},
           py::arg("forced_coins") = std::vector<int32_t>{}, py::arg("forced_dice") = std::vector<int32_t>{},
           py::arg("forced_random_selects") = std::vector<std::array<uint32_t, 4>>{},
           py::arg("seed_state") = std::vector<uint64_t>{});

  py::class_<Env>(m, "Env", py::module_local())
      .def(py::init<Engine&, DuelConfig, bool>(), py::keep_alive<1, 2>(), py::arg("engine"), py::arg("config"),
           py::arg("auto_single") = true)
      .def_static("adopted",
           [](Engine& engine, DuelConfig config, py::object source, uint64_t handle, std::string pending_hex,
              int viewer, bool auto_single) -> std::unique_ptr<Env> {
             // `source` is this module's Env (the viewer's real env) or its viewer book (bytes): a
             // world adopted from an env on the OTHER core's extension (the two modules' types
             // cannot be passed to each other), `CppEnv.viewer_book()`.
             Bytes book;
             if (py::isinstance<Env>(source)) {
               book = source.cast<const Env&>().viewer_book();
             } else if (py::isinstance<py::bytes>(source) || py::isinstance<py::bytearray>(source)) {
               const py::buffer_info info = py::reinterpret_borrow<py::buffer>(source).request();
               if (info.itemsize != 1) throw py::type_error("Env.adopted: the viewer book is not a byte buffer");
               const auto* p = static_cast<const uint8_t*>(info.ptr);
               book.assign(p, p + info.size * info.itemsize);
             } else {
               throw py::type_error("Env.adopted: source must be this module's Env or a viewer book (bytes)");
             }
             Obs obs;
             std::unique_ptr<Env> env;
             {
               py::gil_scoped_release nogil;
               env = Env::adopt(engine, std::move(config), book, viewer, handle, pending_hex, auto_single, obs);
             }
             return env;
           },
           py::arg("engine"), py::arg("config"), py::arg("source"), py::arg("handle"), py::arg("pending"),
           py::arg("viewer"), py::arg("auto_single") = true, py::keep_alive<0, 1>(),
           "Adopt the in-process belief reconstruction's duel (wsp) for `viewer`, with `source`'s "
           "bookkeeping (the source Env, or its `viewer_book()` bytes)")
      .def("viewer_book",
           [](const Env& env) {
             // Keep the NUL bytes: py::bytes from the whole vector, not a C string.
             const Bytes book = env.viewer_book();
             return py::bytes(reinterpret_cast<const char*>(book.data()), book.size());
           },
           "the sync fields an adopted world takes from this env, serialized (see ygoenv.h ViewerBook)")
      .def("reset",
           [](Env& env) -> py::object {
             Obs obs;
             bool ok;
             {
               py::gil_scoped_release nogil;
               ok = env.reset(obs);
             }
             return ok ? to_dict(obs) : py::none();
           })
      .def("step",
           [](Env& env, int index) -> py::object {
              Obs obs;
              bool ok;
              {
                py::gil_scoped_release nogil;
                ok = env.step(index, obs);
              }
              return ok ? to_dict(obs) : py::none();
            })
      .def("replay_raw",
           [](Env& env, std::vector<std::string> responses) -> py::object {
              Obs obs;
              bool ok;
              {
                py::gil_scoped_release nogil;
                ok = env.replay_raw(responses, obs);
              }
              return ok ? to_dict(obs) : py::none();
            })
      .def("replay",
           [](Env& env, std::vector<int> choices) -> py::object {
              Obs obs;
              bool ok;
              {
                py::gil_scoped_release nogil;
                ok = env.replay(choices, obs);
              }
              return ok ? to_dict(obs) : py::none();
            })
      .def("replay_keys",
           [](Env& env, py::list keys_ranks) -> py::tuple {
              std::vector<std::array<int32_t, 8>> keys;
              std::vector<int> ranks;
              keys.reserve(keys_ranks.size());
              ranks.reserve(keys_ranks.size());
              for (auto item : keys_ranks) {
                py::tuple t = py::cast<py::tuple>(item);
                py::tuple k = py::cast<py::tuple>(t[0]);
                if (k.size() != 8) throw std::invalid_argument("replay_keys: each key has 8 ints");
                std::array<int32_t, 8> a;
                for (size_t i = 0; i < 8; ++i) a[i] = k[i].cast<int32_t>();
                keys.push_back(a);
                ranks.push_back(t[1].cast<int>());
              }
              Obs obs;
              Env::ReplayKeysResult r;
              {
                py::gil_scoped_release nogil;
                r = env.replay_keys(keys, ranks, obs);
              }
              py::object o = r.ok ? to_dict(obs) : py::none();
              py::object reason =
                  r.reason.empty() ? py::none() : py::object(py::str(r.reason));
              return py::make_tuple(std::move(o), std::move(r.resolved), std::move(reason));
            })
      .def("shuffle_decks", &Env::shuffle_decks, py::arg("seed"), py::call_guard<py::gil_scoped_release>())
      .def("reseed", &Env::reseed, py::arg("seed"), py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("done", &Env::done)
      .def_property_readonly("winner", [](const Env& e) -> py::object {
        if (e.winner() < 0) return py::none();
        return py::int_(e.winner());
      })
      .def_property_readonly("player", &Env::player)
      .def_property_readonly("turn", [](const Env& e) { return e.duel().turn; })
      .def("history_len", &Env::history_len)
      .def("history_log", [](const Env& e) {
        auto log = e.history_log();
        py::array_t<int32_t> out({static_cast<py::ssize_t>(log.size()), static_cast<py::ssize_t>(HLOG_COLS)});
        if (!log.empty()) std::memcpy(out.mutable_data(), log.data(), log.size() * sizeof(log[0]));
        return out;
      })
      .def_property_readonly("select_hint", [](const Env& e) { return e.duel().select_hint; })
      .def_property_readonly("knowledge_resyncs", &Env::knowledge_resyncs)
      .def("hand_floating", &Env::hand_floating, "codes the other player knows are in p's hand, slot unknown")
      .def("hand_maybe", &Env::hand_maybe, "floating codes of p's hand after an unseen exit (may have left)")
      .def_property_readonly("errors", [](const Env& e) { return e.duel().errors; })
      .def_readonly("choices", &Env::choices)
      .def_readonly("decisions", &Env::decisions)
      .def_property_readonly("core_responses", &Env::core_responses)
      .def_property_readonly("core_responses_hex", &Env::core_responses_hex)
      .def("obs_now", [](Env& env) -> py::object {
        Obs obs;
        bool ok;
        { py::gil_scoped_release nogil; ok = env.current_obs(obs); }
        return ok ? to_dict(obs) : py::none();
      })
      .def("observe_as", [](Env& env, int viewer) -> py::object {
        Obs obs;
        { py::gil_scoped_release nogil; env.fill_obs_as(obs, viewer); }
        return to_dict(obs);
      }, py::arg("viewer"), "the observation from `viewer`'s side at the current position (debug/audit)")
      .def_readonly("truncated", &Env::truncated)
      .def("cards", [](Env& e) {
        py::gil_scoped_release nogil;
        return e.cards();
      })
      .def("clone", [](Env& env) { return env.clone(); }, py::keep_alive<0, 1>());

  py::class_<DebugCard>(m, "DebugCard", py::module_local())
      .def_readonly("controller", &DebugCard::controller)
      .def_readonly("location", &DebugCard::location)
      .def_readonly("sequence", &DebugCard::sequence)
      .def_readonly("position", &DebugCard::position)
      .def_readonly("code", &DebugCard::code)
      .def_readonly("cardid", &DebugCard::cardid)
      .def_readonly("is_public", &DebugCard::is_public)
      .def_readonly("known", &DebugCard::known);

  py::class_<Episode>(m, "Episode", py::module_local())
      .def_readonly("deck0", &Episode::deck0)
      .def_readonly("deck1", &Episode::deck1)
      .def_readonly("seed", &Episode::seed)
      .def_readonly("index", &Episode::index)
      .def_readonly("winner", &Episode::winner)
      .def_readonly("turns", &Episode::turns)
      .def_readonly("dags", &Episode::dags)
      .def_readonly("choices", &Episode::choices);

  py::class_<VecEnv>(m, "VecEnv", py::module_local())
      .def(py::init([](Engine& engine, std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> decks,
                       int num_envs, int num_threads, uint64_t seed, bool auto_single) {
             std::vector<Deck> ds;
             for (auto& [main, extra] : decks) ds.push_back({main, extra});
             return std::make_unique<VecEnv>(engine, std::move(ds), num_envs, num_threads, seed, auto_single);
           }),
           py::keep_alive<1, 2>(), py::arg("engine"), py::arg("decks"), py::arg("num_envs"), py::arg("num_threads"),
           py::arg("seed"), py::arg("auto_single") = true)
      .def("reset", &VecEnv::reset, py::call_guard<py::gil_scoped_release>())
      .def("async_reset", &VecEnv::async_reset, py::call_guard<py::gil_scoped_release>())
      .def("send",
           [](VecEnv& v, py::array_t<int32_t, py::array::c_style | py::array::forcecast> ids,
              py::array_t<int32_t, py::array::c_style | py::array::forcecast> actions) {
             if (ids.size() != actions.size()) throw std::invalid_argument("send: ids and actions differ in length");
             py::gil_scoped_release nogil;
             v.send(ids.data(), actions.data(), static_cast<int>(ids.size()));
           })
      .def("recv",
           [](VecEnv& v, int min_ready, int max_ready) {
             std::vector<int32_t> out;
             {
               py::gil_scoped_release nogil;
               out = v.recv(min_ready, max_ready);
             }
             py::array_t<int32_t> r(static_cast<py::ssize_t>(out.size()));
             if (!out.empty()) std::memcpy(r.mutable_data(), out.data(), out.size() * sizeof(int32_t));
             return r;
           },
           py::arg("min_ready"), py::arg("max_ready"))
      .def("step",
           [](VecEnv& v, py::array_t<int32_t, py::array::c_style | py::array::forcecast> actions) {
             if (actions.size() != v.num_envs) throw std::invalid_argument("actions must have num_envs entries");
             const int32_t* a = actions.data();
             py::gil_scoped_release nogil;
             v.step(a);
           })
      .def("pop_finished", &VecEnv::pop_finished)
      .def("set_schedule",
           [](VecEnv& v, const std::vector<std::tuple<int, int, uint64_t>>& games) {
             std::vector<Episode> eps;
             for (auto& [d0, d1, seed] : games) eps.push_back(Episode{d0, d1, seed, -1, -1, 0, {}});
             v.set_schedule(std::move(eps));
           })
      .def("set_starts",
           [](VecEnv& v, py::list starts, double p, uint64_t seed) {
             // One start: (main0, extra0, main1, extra1, duel_seed, prefix[, hand, draw, lp, setup]).
             // The mains are already in final (shuffled) order; setup rows are (team, code, loc, seq[, pos]).
             std::vector<DagsStart> out;
             for (auto item : starts) {
               py::tuple t = py::cast<py::tuple>(item);
               if (t.size() != 6 && t.size() != 10)
                 throw std::invalid_argument("set_starts: each start is a 6- or 10-tuple");
               DagsStart s;
               s.main0 = t[0].cast<std::vector<uint32_t>>();
               s.extra0 = t[1].cast<std::vector<uint32_t>>();
               s.main1 = t[2].cast<std::vector<uint32_t>>();
               s.extra1 = t[3].cast<std::vector<uint32_t>>();
               s.seed = t[4].cast<uint64_t>();
               s.prefix = t[5].cast<std::vector<int>>();
               s.hand = t.size() == 10 ? t[6].cast<uint32_t>() : 5;
               s.draw = t.size() == 10 ? t[7].cast<uint32_t>() : 1;
               s.lp = t.size() == 10 ? t[8].cast<uint32_t>() : 8000;
               if (t.size() == 10) {
                 for (auto row : t[9].cast<py::list>()) {
                   py::tuple r = py::cast<py::tuple>(row);
                   if (r.size() != 4 && r.size() != 5)
                     throw std::invalid_argument("set_starts: setup rows are 4- or 5-tuples");
                   s.setup.push_back({r[0].cast<uint8_t>(), r[1].cast<uint32_t>(), r[2].cast<uint32_t>(),
                                      r[3].cast<uint32_t>(), r.size() == 5 ? r[4].cast<uint32_t>() : 0});
                 }
               }
               out.push_back(std::move(s));
             }
             v.set_starts(std::move(out), p, seed);
           },
           py::arg("starts"), py::arg("p"), py::arg("seed"))
      .def("set_max_decisions", &VecEnv::set_max_decisions)
      .def("set_start_weights", [](VecEnv& v, std::vector<double> w) { v.set_start_weights(std::move(w)); })
      .def("set_start_plan",
           [](VecEnv& v, std::vector<int32_t> indices, int group_size) {
             v.set_start_plan(std::move(indices), group_size);
           },
           py::arg("start_indices"), py::arg("group_size"),
           "grouped starts: each new episode consumes the next start index; group = base + cursor/group_size")
      .def("set_ga_share", &VecEnv::set_ga_share, py::arg("p"), py::arg("start"), py::arg("count"),
           py::arg("mixed") = false)
      .def("set_pool_count", &VecEnv::set_pool_count, py::arg("n"))
      .def_readonly_static("TRUNCATED_WINNER", &VecEnv::TRUNCATED_WINNER)
      .def_property_readonly("remaining", &VecEnv::remaining)
      .def_property_readonly("dags_used", &VecEnv::dags_used)
      .def_property_readonly("dags_bad", &VecEnv::dags_bad)
      .def_readonly("num_envs", &VecEnv::num_envs)
      .def("buffers", [](py::object self) {
        auto& v = self.cast<VecEnv&>();
        auto& o = v.obs;
        py::dict d;
        d["cards"] = view(self, o, o[0].cards.data(), {MAX_CARDS, CARD_COLS}, "int32");
        d["card_mask"] = view(self, o, o[0].card_mask.data(), {MAX_CARDS}, "bool");
        d["global"] = view(self, o, o[0].global.data(), {GLOBAL_COLS}, "int32");
        d["chain"] = view(self, o, o[0].chain.data(), {MAX_CHAIN, CHAIN_COLS}, "int32");
        d["chain_mask"] = view(self, o, o[0].chain_mask.data(), {MAX_CHAIN}, "bool");
        d["actions"] = view(self, o, o[0].actions.data(), {MAX_OPTIONS, ACTION_COLS}, "int32");
        d["action_mask"] = view(self, o, o[0].action_mask.data(), {MAX_OPTIONS}, "bool");
        d["history"] = view(self, o, o[0].history.data(), {HISTORY, HISTORY_COLS}, "int32");
        d["history_mask"] = view(self, o, o[0].history_mask.data(), {HISTORY}, "bool");
        d["hist_long"] = view(self, o, o[0].hist_long.data(), {HISTORY_MAX, HISTORY_COLS}, "int32");
        d["hist_long_mask"] = view(self, o, o[0].hist_long_mask.data(), {HISTORY_MAX}, "bool");
        d["obs_history"] = view(self, o, o[0].obs_history.data(), {HISTORY, HISTORY_COLS}, "int32");
        d["obs_history_mask"] = view(self, o, o[0].obs_history_mask.data(), {HISTORY}, "bool");
        d["card_known"] = view(self, o, o[0].card_known.data(), {MAX_CARDS}, "uint8");
        d["known_code"] = view(self, o, o[0].known_code.data(), {MAX_CARDS}, "int32");
        d["priv_code"] = view(self, o, o[0].priv_code.data(), {MAX_CARDS}, "int32");
        d["player"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.player.data(), self);
        d["winner"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.winner.data(), self);
        d["done"] = py::array(py::dtype("bool"), {v.num_envs}, {1}, v.done.data(), self);
        d["game"] = py::array(py::dtype("int64"), {v.num_envs}, {8}, v.game.data(), self);
        d["ga"] = py::array(py::dtype("uint8"), {v.num_envs}, {1}, v.ga.data(), self);
        d["deck0"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.deck0.data(), self);
        d["deck1"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.deck1.data(), self);
        d["seed"] = py::array(py::dtype("uint64"), {v.num_envs}, {8}, v.deal_seed.data(), self);
        d["dags"] = py::array(py::dtype("bool"), {v.num_envs}, {1}, v.dags.data(), self);
        d["dags_last"] = py::array(py::dtype("bool"), {v.num_envs}, {1}, v.dags_last.data(), self);
        d["start"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.start.data(), self);
        d["group"] = py::array(py::dtype("int32"), {v.num_envs}, {4}, v.group.data(), self);
        return d;
      });
}
