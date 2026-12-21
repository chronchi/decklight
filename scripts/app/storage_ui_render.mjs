// Render the real Storage feature (web/features/storage/index.js) to static HTML with fixture server replies, for
// the review shots at 360 and 412 px in en and pt-BR (scripts/app/storage_ui_shots.py drives the browser).
// Usage: node scripts/app/storage_ui_render.mjs <out-dir>
import {mkdirSync, writeFileSync} from "node:fs";
import {join} from "node:path";

globalThis.location = {search: ""};
globalThis.queueMicrotask = (f) => f();
const {storageFeature} = await import("../../web/features/storage/index.js");
const {gamesFeature} = await import("../../web/features/games/index.js");
const {createAssetFlow} = await import("../../web/features/storage/asset-flow.js");
const {describeModel} = await import("../../web/features/describe/index.js");
const {setLocale} = await import("../../web/lib/i18n.js");
import pt from "../../web/i18n/pt-BR.js";

const out = process.argv[2];
if (!out) throw new Error("usage: storage_ui_render.mjs <out-dir>");
mkdirSync(out, {recursive: true});
const now = Date.now();

const usage = {
  games: {bytes: 245e6, count: 612},
  logs: {bytes: 78e6, count: 940, protected_count: 3, protected_bytes: 3.8e6, full_count: 6, full_bytes: 7.6e6},
  lan: {bytes: 1.2e6, count: 3}, trash: {bytes: 2e6, count: 5}, analysis: {bytes: 18e6, count: 37},
  owned: {art: {bytes: 612e6, files: 8412}, models: {bytes: 264e6, files: 12}, record_overhead: {bytes: 4e6}},
  asset_status: {art: true, models: true, locked: true},
  budget_bytes: 323e6, budget_unavailable: false, limit_mib: 300, suspended: false, over_limit_bytes: 23e6,
  over_limit: {msg: "server.storage.over_limit", args: {size: "23.00 MB"}, text: "Over your limit by 23.00 MB"},
  last_report: null, notices: [], system_managed: ["share", "preferences", "webview_cache"],
};

const GAMES = [
  ["g1", "Blue-Eyes", "Branded", "You won", "first", "bot", false],
  ["g2", "Snake-Eye", "Kashtira", "You lost", "second", "remote", true],
  ["g3", "Blue-Eyes", "Snake-Eye", "You won", "hosted", "remote", false],
  ["g4", "Labrynth", "Tenpai", "You won", "first", "bot", false],
  ["g5", "Branded", "Exosister", "You won", "second", "bot", true],
  ["g6", "Swordsoul", "Mathmech", "You lost", "first", "remote", false],
  ["g7", "Purrely", "Rescue-ACE", "You won", "first", "remote", false],
  ["g8", "Yummy", "Floowandereeze", "You lost", "second", "bot", true],
  ["g9", "Mathmech", "Spright", "You won", "first", "bot", false],
];
const when = (i) => (i < 3 ? now - i * 3600e3 : now - (i - 1) * 86400e3);
function list(total = 612) {
  return {filter: "all", more: false, total,
    stats: {days: 30, total: {games: 612, wins: 320, losses: 292, win_rate: 52.3}, first: [], deck: [], opponent_deck: []},
    games: GAMES.map(([id, you, them, result, went, opponent], i) => ({id, when: new Date(when(i)).toISOString(),
      your_deck: you, opponent_deck: them, result: result.toLowerCase(), you_went: went, opponent, turns: 7, kind: "duel"})),
    samples: []};
}
function gameItems() {
  return {items: GAMES.map(([id, , , , , , kept], i) => ({id, kind: "games", bytes: 0.4e6 + i * 1e5, when: when(i),
    starred: kept, protected: kept, log: "s1"})), total: 612};
}
function logItems() {
  return {items: [{id: "20261209-211400-guest-ab12", kind: "logs", bytes: 0.6e6, when: now - 86400e3,
    starred: false, protected: false, reason: null, retention: null}], total: 1};
}
function trashItems() {
  return {items: [
    {id: "local-trash-bb12", kind: "trash", bytes: 0.4e6, when: now - 86400e3, starred: false, protected: false},
    {id: "local-trash-ff01", kind: "trash", bytes: 0.4e6, when: now - 2 * 86400e3, starred: false, protected: false},
    {id: "local-trash-77a2", kind: "trash", bytes: 0.4e6, when: now - 3 * 86400e3, starred: false, protected: false},
    {id: "local-trash-11c9", kind: "trash", bytes: 0.4e6, when: now - 4 * 86400e3, starred: false, protected: false},
    {id: "local-trash-88e0", kind: "trash", bytes: 0.4e6, when: now - 5 * 86400e3, starred: false, protected: true},
  ], total: 5};
}
function lanItems() {
  return {items: [
    {id: "found-01", kind: "lan", bytes: 0.4e6, when: now, starred: false, protected: false},
    {id: "found-02", kind: "lan", bytes: 0.4e6, when: now - 86400e3, starred: false, protected: false},
    {id: "found-03", kind: "lan", bytes: 0.4e6, when: now - 2 * 86400e3, starred: false, protected: false},
  ], total: 3};
}
const PREVIEW_23 = {preview_id: "p1", count: 23, estimated_bytes: 9.2e6, protected_count: 12, protected_bytes: 4.8e6,
  consequences: [
    {msg: "server.storage.slim_effect_many", text: "These games' messages will no longer be available in their match logs"},
    {msg: "server.storage.full_effect_many", text: "The full match logs keep these games' messages"},
    {msg: "server.storage.last_effect_many", text: "Deleting the last saved game of a match also removes its slim match log"},
    {msg: "server.storage.permanent", text: "Delete permanently"},
  ]};
const REPORT = {removed: ["g1", "g2", "g3", "g4"], reclaimed_bytes: 1.6e6, usage_bytes: 323e6,
  skipped: [{id: "g5", reason: {msg: "server.storage.log_changed", text: "The match log changed. Review deletion again."}}],
  journal_removals: ["s1"], kept: 0, full_logs: 6, full_log_bytes: 7.6e6};

function make(lang) {
  setLocale(lang, lang === "pt-BR" ? pt : undefined);
  const sent = [];
  const s = storageFeature({send: (m) => sent.push(m), render: () => {}, mock: false});
  const reply = (t, result, error) => {
    const m = [...sent].reverse().find((x) => x.t === t && !x.done);
    if (!m) throw new Error("no request for " + t);
    m.done = true;
    s.onMessage(error ? {t, req: m.req, error} : {t, req: m.req, result});
  };
  const replyList = (result) => {
    const m = [...sent].reverse().find((x) => x.t === "ask_data" && !x.done);
    m.done = true;
    s.onMessage({t: "ask_data", key: m.key, result});
  };
  const start = (data = usage) => {
    s.enter();
    reply("storage_usage", data);
  };
  return {s, sent, reply, replyList, start};
}

const screens = {};
function shot(name, lang, data, setup) {
  const f = make(lang);
  f.start(data);
  if (setup) setup(f);
  screens[name + "-" + lang] = f.s.html();
}

shot("storage", "en", usage);
shot("storage", "pt-BR", usage);
shot("storage-busy", "en", Object.assign({}, usage, {asset_status: {art: true, models: true, locked: false}}));
shot("storage-restored", "en", Object.assign({}, usage, {suspended: true,
  notices: [{msg: "server.storage.backup", args: {}, text: "Storage settings were restored from a backup"}]}));
shot("storage-recovered", "en", Object.assign({}, usage, {notices: [
  {msg: "server.storage.recovered", args: {n: 2}, text: "Recovered 2 games from match logs", ids: ["g1", "g7"]}]}));
shot("storage-interrupted", "en", Object.assign({}, usage, {notices: [
  {msg: "server.storage.interrupted", args: {}, text: "A deletion was interrupted and may not have finished."}]}));
for (const lang of ["en", "pt-BR"]) {
  shot("storage-games", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:select", {});
    for (const id of ["g1", "g3", "g4", "g6", "g7"]) f.s.act("storage:tick", {getAttribute: () => id});
  });
  shot("storage-age", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:ageopen", {});
    f.s.setAge("2026-01-01");
  });
  shot("storage-age-confirm", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:ageopen", {});
    f.s.setAge("2026-01-01");
    f.s.act("storage:review", {});
    f.reply("storage_delete_preview", {...PREVIEW_23, count: 6, estimated_bytes: 2.4e6,
      consequences: [{msg: "server.storage.slim_effect_many", text: "These games' messages will no longer be available in their match logs"},
        {msg: "server.storage.permanent", text: "Delete permanently"}]});
  });
  shot("storage-confirm", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:select", {});
    for (const id of ["g1", "g3", "g4", "g6"]) f.s.act("storage:tick", {getAttribute: () => id});
    f.s.act("storage:review", {});
    f.reply("storage_delete_preview", PREVIEW_23);
  });
  shot("storage-cap", lang, usage, (f) => {
    f.s.act("storage:capopen", {});
    f.reply("storage_cap_preview", {preview_id: "c1", count: 60, estimated_bytes: 24e6, limit_mib: 300,
      protected_count: 2, protected_bytes: 2.5e6, consequences: [
        {msg: "server.storage.full_kept", args: {n: 6, size: "7.60 MB"}, text: "6 full logs (7.60 MB) kept"},
        {msg: "server.storage.logs_protected", args: {n: 2, size: "2.50 MB"}, text: "2 logs (2.50 MB) kept"},
        {msg: "server.storage.over_limit", args: {size: "23.00 MB"}, text: "Over your limit by 23.00 MB"},
        {msg: "server.storage.cap_effect"},]});
  });
  shot("storage-report", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:select", {});
    f.s.act("storage:tick", {getAttribute: () => "g1"});
    f.s.act("storage:review", {});
    f.reply("storage_delete_preview", PREVIEW_23);
    f.s.act("storage:confirm", {});
    f.reply("storage_delete_confirm", REPORT);
    f.reply("storage_usage", usage);
  });
  shot("storage-busy-report", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "art" : null)});
    f.reply("storage_items", {items: [{id: "small/89631139.jpg", kind: "art", bytes: 0.2e6, when: now}], total: 1});
    f.s.act("storage:select", {});
    f.s.act("storage:tick", {getAttribute: () => "small/89631139.jpg"});
    f.s.act("storage:review", {});
    f.reply("storage_delete_preview", {preview_id: "a1", count: 1, estimated_bytes: 0.2e6,
      consequences: [{msg: "server.storage.permanent", text: "Delete permanently"}]});
    f.s.act("storage:confirm", {});
    f.reply("storage_delete_confirm", {removed_count: 0, reclaimed_bytes: 0,
      error: {msg: "server.storage.busy", text: "Busy"}});
    f.reply("storage_usage", usage);
  });
  shot("storage-expired", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:select", {});
    f.s.act("storage:tick", {getAttribute: () => "g1"});
    f.s.act("storage:review", {});
    f.reply("storage_delete_preview", null, {msg: "server.storage.expired", text: "This preview expired. Review again."});
  });
  shot("storage-lan-found", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:openlan", {});
    f.reply("storage_items", lanItems());
    for (const id of ["found-01", "found-02"]) f.s.act("storage:lantick", {getAttribute: () => id});
  });
  shot("storage-trash", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "trash" : null)});
    f.reply("storage_items", trashItems());
    f.reply("storage_delete_preview", {preview_id: "t1", count: 4, estimated_bytes: 1.6e6,
      consequences: [{msg: "server.storage.empty_trash", text: "Empty Trash permanently"}], protected_count: 0, protected_bytes: 0});
  });
  shot("storage-rebuild", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.s.act("storage:rebuild", {});
    f.reply("storage_items", logItems());
    f.reply("storage_rebuild_preview", {preview_id: "r1", count: 2, estimated_bytes: 0.8e6,
      consequences: [{msg: "server.storage.rebuild_effect", text: "This can bring back games you deleted"}]});
  });
  shot("storage-journal", lang, usage, (f) => {
    f.s.act("storage:open", {getAttribute: (k) => (k === "data-kind" ? "games" : null)});
    f.replyList(list(612));
    f.reply("storage_items", gameItems());
    f.reply("storage_items", logItems());
    f.s.act("storage:log", {getAttribute: () => "20261209-211400-guest-ab12"});
    f.s.onMessage({t: "storage_journal", req: [...f.sent].reverse().find((x) => x.t === "storage_journal").req,
      result: {id: "20261209-211400-guest-ab12", slim: true, settled: true,
        head: {session: "20261209-211400-guest-ab12", started_at: "2026-12-09T21:14:00Z",
          decks: [{name: "Blue-Eyes"}]},
        duels: [{id: "g1", duel: 0, available: true}, {id: "g2", duel: 1, available: false,
          notice: {msg: "server.storage.payload_missing", text: "Saved game payload is unavailable."}},
          {id: "g4", duel: 2, available: true}],
        retention: null}});
  });
}

// The Games tab's own confirm sheet: the same sheet code with the games: action prefix, over the real list.
function gamesConfirm(lang) {
  setLocale(lang, lang === "pt-BR" ? pt : undefined);
  const sent = [];
  const g = gamesFeature({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}});
  g.enter();
  g.panelHTML();
  const lr = [...sent].reverse().find((m) => m.t === "ask_data" && m.what === "list");
  g.onMessage({t: "ask_data", key: lr.key, result: list(612)});
  g.act("games:select", {getAttribute: () => null});
  g.act("games:tick", {getAttribute: () => "g1"});
  g.act("games:delask", {getAttribute: () => null});
  const pv = [...sent].reverse().find((m) => m.t === "storage_delete_preview");
  g.onMessage({t: "storage_delete_preview", req: pv.req, result: {...PREVIEW_23, count: 1, estimated_bytes: 0.4e6,
    consequences: [{msg: "server.storage.slim_effect_one", text: "This game's messages will no longer be available in its match log"},
      {msg: "server.storage.permanent", text: "Delete permanently"}]}});
  return g.panelHTML();
}
for (const lang of ["en", "pt-BR"]) screens["games-confirm-" + lang] = gamesConfirm(lang);

// Games Select with the batch Star control (the same star Watch shows).
function gamesStar(lang) {
  setLocale(lang, lang === "pt-BR" ? pt : undefined);
  const sent = [];
  const g = gamesFeature({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}});
  g.enter();
  g.panelHTML();
  const lr = [...sent].reverse().find((m) => m.t === "ask_data" && m.what === "list");
  g.onMessage({t: "ask_data", key: lr.key, result: list(612)});
  g.act("games:select", {getAttribute: () => null});
  for (const id of ["g1", "g3", "g4"]) g.act("games:tick", {getAttribute: () => id});
  return g.panelHTML();
}
for (const lang of ["en", "pt-BR"]) screens["games-star-" + lang] = gamesStar(lang);

// The owning screens: Card art and the Describe model review their deletion in the shared sheet.
function artSheet(lang) {
  setLocale(lang, lang === "pt-BR" ? pt : undefined);
  const sent = [];
  const f = createAssetFlow({send: (m) => sent.push(m), render: () => {}, prefix: "art"});
  f.open("art");
  const pv = [...sent].reverse().find((m) => m.t === "storage_delete_preview");
  f.onMessage({t: "storage_delete_preview", req: pv.req, result: {preview_id: "a1", count: 12, estimated_bytes: 2.1e6,
    consequences: [{msg: "server.storage.permanent", text: "Delete permanently"}]}});
  return f.html();
}
function describeRemove(lang) {
  setLocale(lang, lang === "pt-BR" ? pt : undefined);
  const sent = [];
  const dm = describeModel({send: (m) => sent.push(m), render: () => {}, mock: false,
    network: () => "wifi", onReady: () => {}});
  dm.onMessage({t: "describe_status", installed: false, downloading: false, bytes: 120e6, total: 1200510818, error: null});
  dm.act("dm:remove");
  const pv = [...sent].reverse().find((m) => m.t === "storage_delete_preview");
  dm.onMessage({t: "storage_delete_preview", req: pv.req, result: {preview_id: "m1", count: 2, estimated_bytes: 120e6,
    consequences: [{msg: "server.storage.permanent", text: "Delete permanently"}]}});
  return dm.html();
}
for (const lang of ["en", "pt-BR"]) {
  screens["art-delete-" + lang] = artSheet(lang);
  screens["describe-delete-" + lang] = describeRemove(lang);
}

for (const [name, html] of Object.entries(screens)) writeFileSync(join(out, name + ".html"), html);
writeFileSync(join(out, "index.json"), JSON.stringify(Object.keys(screens), null, 2));
console.log(Object.keys(screens).length + " screens");
