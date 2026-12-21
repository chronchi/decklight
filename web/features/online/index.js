// Online rooms (Play > Multiplayer > Online; plan docs/plans/2026-12-11-online-rooms.md §10, mock
// docs/ui/mocks/online-rooms/1-list-en.png). The public servers' room lists, the server picker, the two filters, the
// honest states (empty, filtered empty, did-not-answer), the real join and the custom-server sheet. Rows use the LAN
// list's own row builder (render/room.js), never a copy. Frames follow data/cache/briefs/or-contract.md:
// `{type:"online_servers"}` and `{type:"online_rooms", server, fetched_at_ms, total, error, rooms}`.
// UX five (plan docs/plans/2026-12-13-ux-five.md B, C; contract docs/briefs/ux5-contract.md): the "Your deck" picker
// (its own selection, `user:<id>`, remembered; requests carry deck id + revision + request id, stale replies dropped),
// each row's banlist fit line, the room's problems sheet, and the join-outcome sheet with one similar room.
import {esc} from "../../render/card.js";
import {roomRowHTML} from "../../render/room.js";
import {asText, fmtDate, msgKey, msgText, t} from "../../lib/i18n.js";
// One label for a banlist everywhere in the app (deck builder, room rows, the Why sheet): "2026.10 TCG" reads
// "TCG 2026.10", the shipped lists have their own names.
import {listLabel} from "../deckbuilder/banlist.js";

const CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>';
const RESCAN = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.3-5.6"/><path d="M20 4v5h-5"/></svg>';
const TRASH = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M7 7l1 13h8l1-13M10 11v6M14 11v6"/></svg>';
const PLUS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>';
// Create room (plan docs/plans/2026-12-13-create-room.md rev 2; mocks docs/ui/mocks/create-room). The sheet offers
// exactly what the server accepts: R5's modes and pools, R11's ranges, R1's lengths. A controlled field cannot be
// out of range, so only the free text and the numbers are checked here; the server checks again before any socket.
const CREATE_MODES = ["mr1", "mr2", "mr3", "mr4", "mr5", "speed", "rush", "goat"];
const CREATE_POOLS = ["ocg", "tcg", "both", "any"];
const CREATE_LIMITS = {lp: [1, 99999], hand: [1, 20], draw: [0, 10], time_limit: [0, 3600]};
// R1: the player name and the password are at most 19 UTF-16 code units and carry no NUL/CR/LF; the notes are at
// most 199 UTF-8 bytes (EDOPro's field is 200 with its terminator) and carry no NUL.
const NAME_UNITS = 19;
const NOTES_BYTES = 199;
const UTF8 = new TextEncoder();
const noteBytes = (s) => UTF8.encode(String(s == null ? "" : s)).length;
/** A whole number from a form value, or NaN (spaces allowed, signs and fractions are not). */
const wholeOf = (v) => {
  const s = String(v == null ? "" : v).trim();
  return /^\d+$/.test(s) ? Number(s) : NaN;
};
/** R5: TCG rulings and no-shuffle are offered for the Master Rules only; on special modes they would make a Custom room. */
const isMasterRule = (mode) => /^mr[1-5]$/.test(String(mode || ""));
// The lock is EDOPro's closed padlock, drawn at the row's own text size.
const LOCK = '<svg viewBox="0 0 20 20" width="14" height="14" aria-hidden="true" style="vertical-align:-2px;margin-right:4px">' +
  '<rect x="4.5" y="9" width="11" height="8" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.4"/>' +
  '<path d="M7 9V6.5a3 3 0 0 1 6 0V9" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>';

/** A Msg (or the old bare string) as one line; a missing rule key renders as the key, never as an empty chip. */
const wordsOf = (list) => (list || []).map((item) => msgText(item) || (typeof item === "string" ? item : "")).filter(Boolean);

/** The room's join fact. The field is destructured once so the screen asks what the row says, never which server kind. */
function joinFact(room) {
  const join = room.join || {};
  const {kind: joinKind} = join;
  const started = room.state === "started";
  const unknown = room.state === "unknown";
  const refused = joinKind === "refused";
  return {join, joinKind, started, unknown, refused, held: refused || started || unknown};
}

function ruleMeta(room) {
  // The contract carries `best_of` as its own field; decklight-rooms also puts the same fact in `rules`, so drop
  // that word here and render the shorter Bo chip once (the plan's row says "Bo3", not "Bo3 · Best of 3").
  const rules = (room.rules || []).filter((m) => msgKey(m) !== "online.rule.best_of");
  const words = wordsOf(rules);
  const bo = room.best_of ? t("online.ui.best_of", {n: room.best_of}) : "";
  return [bo, ...words, banlistWord(room)].filter(Boolean).join(" · ");
}

/** The list a room checks decks against: its own `!name` when this app has it, "No banlist" for hash 0. */
function banlistWord(room) {
  const banlist = room.banlist;
  if (!banlist) return t("online.ui.no_banlist");
  return banlist.known ? listLabel(banlist.name, (room.list && room.list.id) || banlist.id) : "";
}

/** The list's name as a sentence, for the problems sheet: name, "No banlist", or the hash for a list not shipped. */
function listName(room) {
  const list = room && room.list;
  if (!list || list.status === "none") return t("online.ui.no_banlist");
  if (list.status === "known") return listLabel(list.name, list.id);
  return t("online.ui.unknown_list", {hash: (Number(list.hash) >>> 0).toString(16).padStart(8, "0")});
}

/** The join target the server understands: `address:duelport#roomid` (room.rs parse_address). */
function joinAddress(server, room) {
  if (!server || !server.address || !server.duelport) return "";
  const host = server.address.includes(":") && !server.address.startsWith("[")
    ? "[" + server.address + "]" : server.address;
  return host + ":" + server.duelport + "#" + room.id;
}

const blankServer = () => ({
  name: "", address: "", duelport: "7911", roomaddress: "", roomlistport: "7922",
  roomlistprotocol: "http", error: null,
});

export function onlineFeature(ctx) {
  const send = (m) => { if (!ctx.mock) ctx.send(m); };
  const st = {
    servers: null,        // [{id, name, kind, custom, address, duelport}] or null until the first reply
    serversAsked: false,
    serversError: null,   // a broken shipped/custom file, shown instead of "no servers"
    server: null,         // the selected server id
    rooms: null,          // the last reply's rooms (null = never fetched)
    total: 0,
    unreadable: 0,        // rooms the server sent that this app could not read (partial lists are not errors)
    errorKind: null,      // timeout|connect|http|too_large|bad_body|all_unreadable|no_server|no_list|deck
    fetchedAt: null,
    error: null,
    loading: false,
    waiting: false,       // "Waiting only"
    joinable: false,      // "Joinable only"
    picker: false,        // the server sheet
    pw: null,             // {roomId, value, show} while the password sheet is open
    add: null,            // the custom-server form while it is open
    joining: null,        // the room id whose room_join is in flight
    joinError: null,      // a refused request frame (not a join outcome)
    sheetError: null,     // a refused add/remove, shown in the sheet that asked
    deckId: null,         // the Online tab's own deck selection (`user:<id>`)
    deckSheet: false,     // the "Your deck" picker
    whyRoom: null,        // the room whose problems sheet is open
    attempt: null,        // {room, password, address} kept until a seat or a terminal outcome
    outcome: null,        // the terminal join_outcome the sheet explains
    outcomeText: "",      // the server's fallback sentence from the same frame, shown with the technical details
    req: 0,               // the last online_rooms request id; a reply for another one is stale
    sentDeck: null,       // the deck id the last request carried
    create: null,         // the Create room sheet's draft and its last room_create_check reply
    createSeq: 0,         // one monotonic id for both create requests: a reopened sheet never reuses an old id
  };

  const roomById = (id) => (st.rooms || []).find((r) => String(r.id) === String(id)) || null;
  const serverOf = (id) => (st.servers || []).find((s) => s.id === id) || null;
  const serverName = (id) => {
    const entry = serverOf(id);
    return entry ? entry.name : (id || t("online.ui.unknown_host"));
  };
  const savedDecks = () => (ctx.decks ? (ctx.decks() || []) : []);
  const deckById = (id) => savedDecks().find((d) => d.id === id) || null;

  /** The selected saved deck, defaulting to the last used (remembered) or the first one. */
  function pickDeck() {
    const list = savedDecks();
    if (!list.length) { st.deckId = null; return null; }
    if (st.deckId && list.some((d) => d.id === st.deckId)) return st.deckId;
    const saved = ctx.deckPick ? ctx.deckPick() : null;
    st.deckId = saved && list.some((d) => d.id === saved) ? saved : list[0].id;
    return st.deckId;
  }
  /** The deck selection the requests carry: `{id, rev}`, or null when there is nothing to check. */
  function selection() {
    const d = deckById(pickDeck());
    return d ? {id: d.id, rev: d.rev} : null;
  }

  function requestServers() {
    if (st.servers !== null || st.serversAsked) return;
    st.serversAsked = true;
    st.loading = true;
    send({t: "online_servers"});
  }

  // clear = the list belongs to another server now; a refresh keeps the last list until the reply lands.
  function requestRooms(clear) {
    if (!st.server) return;
    st.req = (st.req || 0) + 1;
    st.loading = true;
    st.error = null;
    st.errorKind = null;
    st.joinError = null;
    if (clear) { st.rooms = null; st.total = 0; st.fetchedAt = null; }
    const deck = selection();
    st.sentDeck = deck ? deck.id : null;
    // The contract's request: a fit request carries the saved deck and its revision, and every request its own id.
    const req = {t: "online_rooms", server: st.server, req: st.req};
    if (deck) req.deck = deck;
    send(req);
  }

  function enter() {
    if (st.servers === null) { requestServers(); return; }
    if (st.server && st.rooms === null && !st.loading) requestRooms(false);
  }

  // Reconnect: the replies in flight died with the old socket. Keep the chosen server and its list; ask again.
  function reset() {
    st.loading = false;
    st.serversAsked = false;
    st.picker = false;
    st.pw = null;
    st.add = null;
    st.joining = null;
    st.joinError = null;
    st.sheetError = null;
    st.error = null;
    st.errorKind = null;
    st.rooms = null;
    st.total = 0;
    st.unreadable = 0;
    st.fetchedAt = null;
    st.servers = null;
    st.serversError = null;
    st.deckSheet = false;
    st.whyRoom = null;
    st.attempt = null;
    st.outcome = null;
    st.outcomeText = "";
    if (st.create && st.create.timer) clearTimeout(st.create.timer);
    st.create = null;
  }

  // ---------------------------------------------------------------- create room (plan 2026-12-13-create-room, rev 2)

  /** A fresh sheet: R5's defaults (Bo1, MR5, TCG pool, TCG rulings) and R11's numbers; the banlist is the server's
   *  `default_hash`, known only after the first `room_create_check` reply. */
  function newDraft() {
    return {
      more: false, sub: null,
      bestOf: 1, lflist: null, mode: "mr5", pool: "tcg",
      tcgRulings: true, noShuffle: false, noCheckContent: false, noCheckSize: false,
      lp: "8000", hand: "5", draw: "1", time: "180",
      password: "", notes: "",
      checkReq: st.createSeq, createReq: st.createSeq, checking: false, creating: false,
      sentServer: null, sentDeck: null,
      lists: [], defaultHash: null, fit: null,
      serverErrors: {}, clientErrors: {}, error: null,
      timer: 0,
    };
  }

  /** The rules object of the contract (data/cache/briefs/cr-contract.md), built from the draft. */
  function rulesOf(d) {
    const int = (v) => { const n = wholeOf(v); return Number.isFinite(n) ? n : 0; };
    const mr = isMasterRule(d.mode);
    return {
      mode: d.mode,
      best_of: d.bestOf === 3 ? 3 : 1,
      lflist: Number(d.lflist) || 0,
      pool: d.pool,
      tcg_rulings: mr ? !!d.tcgRulings : false,
      no_shuffle: mr ? !!d.noShuffle : false,
      no_check_content: !!d.noCheckContent,
      no_check_size: !!d.noCheckSize,
      lp: int(d.lp), hand: int(d.hand), draw: int(d.draw), time_limit: int(d.time),
    };
  }

  /** R1/R11 as the sheet shows them: the field the server would name, never a truncated value. */
  function draftErrors(d) {
    const errors = {};
    const name = String(ctx.name ? ctx.name() : "");
    if (!name.trim()) errors.name = {msg: "online.create.err.name_required", args: {}};
    else if (name.length > NAME_UNITS) errors.name = {msg: "online.create.err.name_long", args: {n: NAME_UNITS}};
    else if (/[\u0000\r\n]/.test(name)) errors.name = {msg: "online.create.err.name_chars", args: {}};
    const pw = String(d.password || "");
    if (pw.length > NAME_UNITS) errors.password = {msg: "online.create.err.password_long", args: {n: NAME_UNITS}};
    else if (/[\u0000\r\n]/.test(pw)) errors.password = {msg: "online.create.err.password_chars", args: {}};
    const notes = String(d.notes || "");
    if (noteBytes(notes) > NOTES_BYTES) errors.notes = {msg: "online.create.err.notes_long", args: {n: NOTES_BYTES}};
    else if (notes.includes("\u0000")) errors.notes = {msg: "online.create.err.notes_chars", args: {}};
    const range = (field, [min, max], key, value) => {
      const n = wholeOf(value);
      if (!Number.isFinite(n) || n < min || n > max) errors[field] = {msg: key, args: {min, max}};
    };
    range("lp", CREATE_LIMITS.lp, "online.create.err.lp", d.lp);
    range("hand", CREATE_LIMITS.hand, "online.create.err.hand", d.hand);
    range("draw", CREATE_LIMITS.draw, "online.create.err.draw", d.draw);
    range("time_limit", CREATE_LIMITS.time_limit, "online.create.err.time", d.time);
    if (!st.server) errors.server = {msg: "online.create.err.server", args: {}};
    if (!selection()) errors.deck = {msg: "online.create.err.deck", args: {}};
    return errors;
  }

  /** R7: the check rides every change of the rules; the reply with an older req is dropped by onMessage. */
  function requestCreateCheck() {
    const d = st.create;
    if (!d || !st.server) return;
    d.checkReq = st.createSeq = (st.createSeq || 0) + 1;
    d.checking = true;
    const deck = selection();
    d.sentServer = st.server;
    d.sentDeck = deck ? deck.id : null;
    const req = {t: "room_create_check", req: d.checkReq, server: st.server, rules: rulesOf(d)};
    if (deck) { req.deck = deck.id; req.deck_rev = deck.rev; }
    send(req);
    ctx.render();
  }

  /** Typing is debounced; a chip or a picker checks at once. */
  function scheduleCreateCheck() {
    const d = st.create;
    if (!d) return;
    if (d.timer) clearTimeout(d.timer);
    d.timer = setTimeout(() => {
      d.timer = 0;
      requestCreateCheck();
    }, ctx.checkDelay == null ? 220 : ctx.checkDelay);
  }

  function openCreate() {
    st.create = newDraft();
    if (st.server) requestCreateCheck();
    else ctx.render();
  }

  function closeCreate() {
    if (st.create && st.create.timer) clearTimeout(st.create.timer);
    st.create = null;
  }

  /** R7/R1: the client checks first; only a draft that passes is sent, and Create stays disabled until the answer. */
  function createRoom() {
    const d = st.create;
    if (!d || d.creating) return;
    d.clientErrors = draftErrors(d);
    d.error = null;
    // A hidden numeric field that is wrong opens More rules, so its own line says what to fix (never a silent block).
    if (d.clientErrors.lp || d.clientErrors.hand || d.clientErrors.draw || d.clientErrors.time_limit) d.more = true;
    if (Object.keys(d.clientErrors).length) { ctx.render(); return; }
    const deck = selection();
    if (!deck) { ctx.render(); return; }
    d.createReq = st.createSeq = (st.createSeq || 0) + 1;
    d.creating = true;
    const req = {t: "room_create", req: d.createReq, server: st.server,
      name: ctx.name ? ctx.name() : "", password: d.password, notes: d.notes, rules: rulesOf(d),
      deck: deck.id, deck_rev: deck.rev};
    send(req);
    ctx.render();
  }

  function onMessage(m) {
    const type = m && (m.type || m.t);
    // The Create room sheet's own two frames (R7): the check reply fills the lists, the fit and the field errors.
    if (type === "room_create_check") {
      const d = st.create;
      if (!d) return true;                                           // the sheet was closed meanwhile
      if (m.req != null && m.req !== d.checkReq) return true;        // a reply for an older draft
      if (m.server && d.sentServer && m.server !== d.sentServer) return true;
      if (m.deck != null && d.sentDeck != null && m.deck !== d.sentDeck) return true;
      d.checking = false;
      d.lists = Array.isArray(m.lists) ? m.lists : [];
      d.defaultHash = m.default_hash != null ? Number(m.default_hash) : null;
      d.serverErrors = m.errors && typeof m.errors === "object" ? m.errors : {};
      d.fit = m.fit || null;
      // The first reply carries the shipped list the server picks; the fit is then computed for that list, not for 0.
      if (d.lflist == null && d.defaultHash != null) {
        d.lflist = d.defaultHash;
        requestCreateCheck();
        return true;
      }
      ctx.render();
      return true;
    }
    // The sheet's room frames (plan R7/R6): a closed one names the field the server refused; an owner frame is the
    // room screen's, so the sheet closes and the frame falls through to app.js.
    if (type === "room" && st.create) {
      const d = st.create;
      if (m.origin === "created" && m.state !== "closed") {
        closeCreate();
        return false;
      }
      if (m.state === "closed") {
        if (m.req != null && d.createReq && m.req !== d.createReq) return true;   // an older create's refusal
        d.creating = false;
        d.checking = false;
        if (m.field && m.error) d.serverErrors = Object.assign({}, d.serverErrors, {[m.field]: m.error});
        else if (m.error) d.error = m.error;
        ctx.render();
        return true;
      }
      return false;
    }
    // An owner room that closed on us (R6 mismatch, server gone): the list says why; the room screen clears itself.
    if (type === "room" && m.origin === "created" && m.state === "closed" && m.error) {
      st.joinError = m.error;
      st.joining = null;
    }
    if (type === "online_servers") {
      st.servers = Array.isArray(m.servers) ? m.servers : [];
      st.serversError = m.error || null;
      st.serversAsked = false;
      if (st.add && !st.serversError) st.add = null;   // the added entry is in this reply
      const previous = st.server;
      const ids = st.servers.map((s) => s.id);
      if (!ids.includes(st.server)) st.server = ids.length ? ids[0] : null;
      st.loading = false;
      if (st.server !== previous) {
        // The selected server was removed (or nothing was selected): the old list belongs to another server.
        st.rooms = null;
        st.total = 0;
        st.fetchedAt = null;
        st.joinError = null;
        if (st.server) requestRooms(false);
      } else if (st.server && st.rooms === null) {
        requestRooms(false);
      }
      ctx.render();
      return true;
    }
    if (type === "online_rooms") {
      const replyServer = m.server || st.server;
      if (replyServer && st.server && replyServer !== st.server) return true;   // a reply for the server we left
      if (m.req != null && st.req != null && m.req !== st.req) return true;     // a reply for an older request
      const replyDeck = m.deck && typeof m.deck === "object" ? m.deck.id : null;
      if (replyDeck !== st.sentDeck) return true;                               // the user changed the deck meanwhile
      st.loading = false;
      st.server = replyServer || st.server;
      st.fetchedAt = Number(m.fetched_at_ms) || null;
      st.total = Number(m.total) || 0;
      st.unreadable = Number(m.unreadable) || 0;
      st.error = m.error || null;
      st.errorKind = m.error_kind || null;
      st.rooms = Array.isArray(m.rooms) ? m.rooms : [];
      ctx.render();
      return true;
    }
    // A room frame during our join: it is the Online screen's until a seat is ours or the outcome is terminal.
    if (type === "room" && st.joining) {
      const o = m.join_outcome || null;
      const ok = o ? o.kind : "";
      if (ok === "seated") {
        st.joining = null;
        st.attempt = null;
        st.outcome = null;
        return false;   // the app's room screen takes the seated room
      }
      if (o && o.terminal) {
        const attemptId = st.joining;
        st.joining = null;
        if (!st.attempt) {
          const room = roomById(attemptId);
          if (room) st.attempt = {room, password: "", address: joinAddress(serverOf(st.server), room)};
        }
        st.outcome = o;
        st.outcomeText = m.error ? asText(m.error) : "";
        ctx.render();
        return true;
      }
      if (ok === "deck_refused" && o.phase === "ready") {
        // The join worked; the room's ready check refused the deck. The room screen keeps the lobby and says so.
        st.joining = null;
        st.attempt = null;
        st.outcome = null;
        return false;
      }
      if (m.state === "closed") {
        st.joining = null;
        st.attempt = null;
        st.joinError = m.error || {text: t("online.ui.error_hint")};
        ctx.render();
        return true;
      }
      return true;   // connecting/waiting without a verdict: stay on the list, "Joining…" is the status
    }
    // A refused request while the add form or a join is in flight: show it where the user is.
    if (type === "error") {
      if (st.create && st.create.creating) {
        st.create.creating = false;
        st.create.error = m;
        ctx.render();
        return true;
      }
      if (st.add) { st.add.error = m; ctx.render(); return true; }
      if (st.picker) { st.sheetError = m; ctx.render(); return true; }
      if (st.joining) { st.joining = null; st.attempt = null; st.joinError = m; ctx.render(); return true; }
      if (typeof m.msg === "string" && m.msg.startsWith("online.")) {
        st.joinError = m;
        ctx.render();
        return true;
      }
      return false;
    }
    return false;
  }

  // A new join starts from a clean sheet; an ended attempt still idling on the server is let go first.
  function leaveAttempt() {
    if (st.attempt || st.outcome) send({t: "room_leave"});
    st.attempt = null;
    st.outcome = null;
    st.outcomeText = "";
  }

  function beginJoin(room, password) {
    const address = joinAddress(serverOf(st.server), room);
    st.joinError = null;
    if (!address) {
      st.joinError = {msg: "online.err.no_server", args: {}};
      ctx.render();
      return;
    }
    const deck = selection();
    st.joining = room.id;
    st.attempt = {room, password: password || "", address};
    const req = {t: "room_join", address, password: password || "", req: (st.req || 0) + 1,
      name: ctx.name ? ctx.name() : "Duelist"};
    if (deck) { req.deck = deck.id; req.deck_rev = deck.rev; }
    send(req);
    ctx.render();
  }

  /** A join from the outcome sheet or a suggestion: the failed attempt is released, the locked rooms ask a password. */
  function joinFresh(room) {
    leaveAttempt();
    if (!room) return;
    if (room.needpass) st.pw = {roomId: room.id, value: "", show: false};
    else beginJoin(room, "");
  }

  function saveServer() {
    const a = st.add;
    if (!a) return;
    const name = a.name.trim();
    const address = a.address.trim();
    if (!name) { a.error = {msg: "online.err.no_name", args: {}}; return; }
    if (!address) { a.error = {msg: "online.err.no_address", args: {}}; return; }
    const duelport = Number(a.duelport);
    const roomlistport = Number(a.roomlistport);
    if (!Number.isInteger(duelport) || duelport < 1 || duelport > 65535) {
      a.error = {msg: "online.err.bad_port", args: {field: t("online.ui.duel_port")}};
      return;
    }
    if (!Number.isInteger(roomlistport) || roomlistport < 1 || roomlistport > 65535) {
      a.error = {msg: "online.err.bad_port", args: {field: t("online.ui.list_port")}};
      return;
    }
    a.error = null;
    send({t: "online_server_add", name, address, duelport,
      roomaddress: a.roomaddress.trim() || address, roomlistport,
      roomlistprotocol: a.roomlistprotocol || "http"});
  }

  function pickDeckId(id) {
    if (!id) return;
    st.deckId = id;
    if (ctx.rememberDeck) ctx.rememberDeck(id);
    // The old rows' fit lines belong to the old deck: clear them rather than show a verdict that is not this deck's.
    if (st.server) requestRooms(true);
    if (st.create) { st.create.clientErrors = {}; requestCreateCheck(); }
  }

  function act(action, el) {
    const id = el && el.getAttribute("data-room");
    if (action === "online:openservers") {
      st.picker = true;
      st.sheetError = null;
    } else if (action === "online:closeservers") {
      st.picker = false;
      st.sheetError = null;
    } else if (action === "online:pickserver") {
      const pick = el.getAttribute("data-server");
      st.picker = false;
      if (pick && pick !== st.server) {
        st.server = pick;
        st.joinError = null;
        st.rooms = null;
        st.total = 0;
        st.fetchedAt = null;
        requestRooms(false);
        // The banlists belong to the server: ask again and let the reply pick its default.
        if (st.create) { st.create.lflist = null; st.create.lists = []; requestCreateCheck(); }
      } else if (pick) {
        requestRooms(false);
        if (st.create) requestCreateCheck();
      }
    } else if (action === "online:opencreate") {
      openCreate();
    } else if (action === "online:closecreate") {
      closeCreate();
    } else if (action === "online:createbo") {
      if (st.create) { st.create.bestOf = el.getAttribute("data-bo") === "3" ? 3 : 1; requestCreateCheck(); }
    } else if (action === "online:createsub") {
      if (st.create) st.create.sub = el.getAttribute("data-sub") || null;
    } else if (action === "online:createbanlist") {
      if (st.create) {
        st.create.lflist = Number(el.getAttribute("data-hash")) || 0;
        st.create.sub = null;
        requestCreateCheck();
      }
    } else if (action === "online:createmode") {
      if (st.create) {
        const mode = el.getAttribute("data-mode");
        if (CREATE_MODES.includes(mode)) {
          // R5/the contract: a special mode's preset starts with 4 cards; a hand the user chose is kept as it is.
          const oldDefault = ["speed", "rush"].includes(st.create.mode) ? "4" : "5";
          const newDefault = ["speed", "rush"].includes(mode) ? "4" : "5";
          if (st.create.hand === oldDefault) st.create.hand = newDefault;
          st.create.mode = mode;
        }
        st.create.sub = null;
        requestCreateCheck();
      }
    } else if (action === "online:createpool") {
      if (st.create) {
        const pool = el.getAttribute("data-pool");
        if (CREATE_POOLS.includes(pool)) st.create.pool = pool;
        requestCreateCheck();
      }
    } else if (action === "online:createflag") {
      if (st.create) {
        const flag = el.getAttribute("data-flag");
        if (["tcgRulings", "noShuffle", "noCheckContent", "noCheckSize"].includes(flag)) {
          st.create[flag] = !st.create[flag];
          requestCreateCheck();
        }
      }
    } else if (action === "online:createmore") {
      if (st.create) st.create.more = !st.create.more;
    } else if (action === "online:create") {
      createRoom();
      return;
    } else if (action === "online:filter") {
      const f = el.getAttribute("data-filter");
      if (f === "waiting") st.waiting = !st.waiting;
      else if (f === "joinable") st.joinable = !st.joinable;
    } else if (action === "online:refresh" || action === "online:retry") {
      requestRooms(false);
    } else if (action === "online:join") {
      const room = roomById(id);
      if (room && !joinFact(room).held) {
        if (room.needpass) st.pw = {roomId: room.id, value: "", show: false};
        else beginJoin(room, "");
      }
    } else if (action === "online:pwshow") {
      if (st.pw) st.pw.show = !st.pw.show;
    } else if (action === "online:closepw") {
      st.pw = null;
    } else if (action === "online:joinpw") {
      if (st.pw) {
        const room = roomById(st.pw.roomId);
        const password = st.pw.value;
        st.pw = null;
        if (room) { leaveAttempt(); beginJoin(room, password); }
      }
    } else if (action === "online:opendeck") {
      st.deckSheet = true;
    } else if (action === "online:closedeck") {
      st.deckSheet = false;
    } else if (action === "online:pickdeck") {
      const pick = el.getAttribute("data-deck");
      st.deckSheet = false;
      pickDeckId(pick);
    } else if (action === "online:why") {
      st.whyRoom = id;
    } else if (action === "online:closewhy") {
      st.whyRoom = null;
    } else if (action === "online:fixdeck") {
      // The deck builder's own open hook: the room's list is a preview, and saving the choice stays explicit there.
      const room = roomById(st.whyRoom);
      const deck = deckById(pickDeck());
      st.whyRoom = null;
      if (room && deck && ctx.openDeck) ctx.openDeck(deck.id, room.list && room.list.id);
    } else if (action === "online:usedeck") {
      st.whyRoom = null;
      st.deckSheet = true;
    } else if (action === "online:joinoutcome" || action === "online:joinsuggest") {
      joinFresh(roomById(id));
    } else if (action === "online:retrypassword") {
      // The same room, with the password field again: the attempt is kept until this second try ends.
      const room = st.attempt && st.attempt.room;
      if (room) {
        st.outcome = null;
        st.pw = {roomId: room.id, value: st.attempt.password || "", show: false};
        leaveAttempt();
      }
    } else if (action === "online:backrooms") {
      leaveAttempt();
      st.joining = null;
      st.pw = null;
      if (st.server) requestRooms(false);
    } else if (action === "online:addserver") {
      st.picker = false;
      st.add = blankServer();
    } else if (action === "online:closeadd") {
      st.add = null;
      st.picker = true;
    } else if (action === "online:protocol") {
      if (st.add) st.add.roomlistprotocol = el.getAttribute("data-proto") === "https" ? "https" : "http";
    } else if (action === "online:saveserver") {
      saveServer();
    } else if (action === "online:removeserver") {
      const server = el.getAttribute("data-server");
      st.sheetError = null;
      if (server) send({t: "online_server_remove", id: server});
    }
    ctx.render();
  }

  function input(value, id) {
    const v = String(value == null ? "" : value);
    // The Create room sheet's free fields (R1/R11). Its own draft holds them; the counter and the field errors follow
    // the typing through a re-render (the morph keeps the focused input's value).
    if (st.create && id && id.startsWith("oncr")) {
      const d = st.create;
      const field = {"oncrpw": "password", "oncrnotes": "notes", "oncrlp": "lp", "oncrhand": "hand",
        "oncrdraw": "draw", "oncrtime": "time"}[id];
      if (!field) return;
      d[field] = v;
      const errKey = field === "time" ? "time_limit" : field;
      if (d.clientErrors[errKey]) delete d.clientErrors[errKey];
      d.error = null;
      scheduleCreateCheck();
      ctx.render();
      return;
    }
    if (st.pw && (!id || id === "onpw")) { st.pw.value = v; return; }
    if (!st.add) return;
    if (id === "onsrvname") st.add.name = v;
    else if (id === "onsrvaddr") st.add.address = v;
    else if (id === "onsrvduel") st.add.duelport = v;
    else if (id === "onsrvroom") st.add.roomaddress = v;
    else if (id === "onsrvlist") st.add.roomlistport = v;
  }

  function visibleRooms() {
    return (st.rooms || []).filter((room) => (!st.waiting || room.state === "waiting") &&
      (!st.joinable || !joinFact(room).held));
  }

  // ---------------------------------------------------------------- deck fit (plan B, contract Online)

  /** The row's fit line: the selected deck checked against this room's list, or "not checked" when it cannot be. */
  function fitOf(room) {
    const fit = room.fit || {};
    if (!st.deckId) return null;
    if (fit.status === "ok") return {text: t("online.ui.fit_ok"), cls: "ok", mark: "✓"};
    if (fit.status !== "over") return {text: t("online.ui.fit_unchecked"), cls: "muted", mark: ""};
    const over = Number(fit.over) || 0;
    const absent = Number(fit.absent) || 0;
    if (absent && absent === over) return {text: t("online.ui.fit_absent", {n: absent}), cls: "bad", mark: "!"};
    let text = t("online.ui.fit_over", {n: over});
    // `forbidden` is part of `over` (a forbidden card is over its limit): only an absent whitelist family is named.
    if (absent && absent < over) text += " · " + t("online.ui.fit_absent", {n: absent});
    return {text, cls: "bad", mark: "!"};
  }

  /** A refusal the room's problems sheet can explain: the deck is what the room would not take. */
  const fitRefused = (room) => {
    const fact = joinFact(room);
    if (!fact.refused || fact.started || fact.unknown) return false;
    const why = fact.join.why || {};
    return (room.fit && room.fit.status === "over") || msgKey(why) === "online.why.deck_size";
  };

  /** The title of a failed list, by the frame's class: only timeout/connect may say "did not answer". */
  function errorTitle() {
    const key = st.errorKind === "http" ? "online.ui.error_title_http"
      : st.errorKind === "too_large" || st.errorKind === "bad_body" || st.errorKind === "all_unreadable"
        ? "online.ui.error_title_unreadable"
        : st.errorKind === "no_server" || st.errorKind === "no_list" ? "online.ui.error_title_missing"
          : st.errorKind === "deck" ? "online.ui.error_title_deck"
            : "online.ui.error_title";
    return t(key, {server: serverName(st.server)});
  }

  function rowHTML(room) {
    const title = room.host || t("online.ui.unknown_host");
    const fact = joinFact(room);
    // A started room says only "In duel" (no Why, no fit line): the facts are still in the frame for diagnostics.
    // An unknown state says so, also without a Why action or a fit line (contract: started rooms / states).
    const why = fact.started ? ""
      : fact.unknown ? t("online.ui.state_unknown")
        : fact.join.why ? msgText(fact.join.why)
          : fact.refused ? t("online.ui.refused")
            : fact.joinKind === "after_join" ? t("online.ui.after_join")
              : "";
    // The fit line carries the banlist refusal itself: two sentences for one problem would only be noise.
    const banlistRefusal = fact.refused && msgKey(fact.join.why) === "online.why.banlist_illegal";
    const fit = fact.started || fact.unknown ? null : fitOf(room);
    const withWhy = fitRefused(room) && !!fit;
    let go = "";
    if (fact.started) go = esc(t("online.ui.in_duel"));
    else if (!fact.held && !withWhy) go = (room.needpass ? LOCK : "") + esc(t("online.ui.join"));
    const base = {
      title,
      note: room.notes || "",
      why: banlistRefusal ? "" : why,
      fitHTML: fit ? (fit.mark ? '<span class="sign" aria-hidden="true">' + fit.mark + "</span>" : "") + esc(fit.text) : "",
      fitClass: fit ? fit.cls : "",
      meta: ruleMeta(room),
      goHTML: withWhy ? "" : go,
      goClass: fact.started ? "muted" : "",
      attrs: fact.held || st.joining || withWhy ? "" : ' data-act="online:join" data-room="' + esc(String(room.id)) + '"',
      aria: fact.held || withWhy ? "" : t(room.needpass ? "online.ui.join_locked_aria" : "online.ui.join_room_aria", {host: title}),
      disabled: fact.held || !!st.joining,
    };
    if (withWhy) {
      base.secondAttrs = ' data-act="online:why" data-room="' + esc(String(room.id)) + '"';
      base.secondLabel = t("online.ui.why");
      base.secondAria = t("online.ui.why_aria", {host: title});
    }
    return roomRowHTML(base);
  }

  /** One similar room (plan C): same best_of and machine rule, waiting, joinable, the deck fits, not the failed one. */
  function suggestion() {
    const failed = st.attempt && st.attempt.room;
    if (!failed) return null;
    const candidates = (st.rooms || []).filter((room) => {
      if (String(room.id) === String(failed.id)) return false;
      if (room.state !== "waiting") return false;
      if (room.best_of !== failed.best_of) return false;
      if (room.master_rule !== failed.master_rule) return false;
      const fact = joinFact(room);
      if (fact.held || fact.joinKind !== "joinable") return false;
      const fit = room.fit || {};
      return fit.status === "ok";   // known-compatible: the list checked the deck and it fits
    });
    // Open seats first, then the ones behind a password (the password sheet is their way in).
    candidates.sort((a, b) => (a.needpass ? 1 : 0) - (b.needpass ? 1 : 0) || Number(a.id) - Number(b.id));
    return candidates[0] || null;
  }

  function suggestionLabel(room) {
    const bits = [room.best_of ? t("online.ui.best_of", {n: room.best_of}) : "", listName(room)].filter(Boolean);
    return t("online.join.suggest", {name: room.host || t("online.ui.unknown_host"), meta: bits.join(" · ")});
  }

  // ---------------------------------------------------------------- join outcome (plan C, contract Room/session)

  /** One sentence per outcome kind, and the action that can follow it (only the wrong password can be retried). */
  function outcomeText(o) {
    const kind = (o && o.kind) || "";
    switch (kind) {
      case "wrong_password": return {key: "online.join.wrong_password", retry: true};
      case "version": return {key: "online.join.version"};
      case "deck_refused": return {key: "online.join.deck_refused"};
      case "side_refused": return {key: "online.join.side_refused"};
      case "no_player_seat": return {key: "online.join.no_player_seat"};
      case "timeout": return {key: "online.join.timeout"};
      case "closed": return {key: "online.join.closed"};
      case "connect_failed": return {key: "online.join.connect_failed"};
      case "deck_changed": return {key: "online.join.deck_changed"};
      case "refused": {
        // EDOPro's 1/9 and any truncated error say nothing the app can name: one neutral sentence.
        if (o && o.type === 1 && o.subcode === 9) return {key: "online.join.neutral"};
        return {key: "online.join.refused"};
      }
      default: return {key: "online.join.neutral"};
    }
  }

  function outcomeSheetHTML() {
    const o = st.outcome;
    const room = st.attempt && st.attempt.room;
    const host = (room && room.host) || t("online.ui.unknown_host");
    const say = outcomeText(o);
    const sug = suggestion();
    const note = sug
      ? '<p class="olp m">' + esc(t("online.join.suggest_note", {name: sug.host || t("online.ui.unknown_host"),
        match: t("online.deck.best_of", {n: sug.best_of}),
        rule: t("online.rule." + (sug.master_rule || "mr5"))})) + "</p>"
      : "";
    const retry = say.retry
      ? '<button class="rbtn primary" data-act="online:retrypassword">' + esc(t("online.join.retry_password")) + "</button>"
      : "";
    const joinSug = sug
      ? '<button class="rbtn' + (retry ? "" : " primary") + '" data-act="online:joinsuggest" data-room="' +
        esc(String(sug.id)) + '">' + (sug.needpass ? LOCK : "") + esc(suggestionLabel(sug)) + "</button>"
      : "";
    const tech = t("online.join.tech_line", {id: room ? room.id : "?", address: (st.attempt && st.attempt.address) || "",
      origin: (o && o.origin) || "?", phase: (o && o.phase) || "?", type: o && o.type != null ? o.type : "–",
      subcode: o && o.subcode != null ? o.subcode : "–"}) +
      (st.outcomeText ? " " + st.outcomeText : "") +
      (o && Array.isArray(o.version) && o.version.length ? " " + t("online.join.tech_version", {v: o.version.join(".")}) : "") +
      (room && st.attempt && st.attempt.password ? " " + t("online.join.tech_password") : "");
    return '<div class="ak-scrim" data-act="online:backrooms"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(t("online.join.title", {name: host})) +
      '" data-close="online:backrooms"><div class="grab"></div>' +
      '<h2>' + esc(t("online.join.title", {name: host})) + "</h2>" +
      '<div class="sh-body">' +
      '<p class="olp">' + esc(t(say.key)) + "</p>" + note +
      '<details class="tech"><summary>' + esc(t("online.join.tech")) + "</summary><p>" + esc(tech) + "</p></details>" +
      '<div class="btnrow sh-sticky">' + retry + joinSug +
      '<button class="rbtn' + (retry || joinSug ? "" : " primary") + '" data-act="online:backrooms">' +
      esc(t("online.ui.back")) + "</button></div></div></div>";
  }

  function problemsSheetHTML() {
    const room = roomById(st.whyRoom);
    if (!room) return "";
    const deck = deckById(pickDeck());
    const fit = room.fit || {};
    const list = listName(room);
    const over = Number(fit.over) || 0;
    const absent = Number(fit.absent) || 0;
    const why = room.join && room.join.why;
    // The room checks size before the banlist (join.rs): a size violation keeps its own sentence, shown first.
    const size = room.size || {};
    const reason = size.status === "failed" ? size.reason : null;
    const section = reason && reason.section ? t("decks.section." + reason.section) : "";
    const sentences = [];
    if (reason) {
      sentences.push(t("online.why.deck_size", {section, current: reason.count, min: reason.min, max: reason.max}));
    }
    if (fit.status === "over") {
      sentences.push(absent && absent === over
        ? t("online.deck.absent_sentence", {n: absent, list})
        : t("online.deck.over_sentence", {n: over, list}));
    } else if (!reason && why) {
      sentences.push(msgText(why));
    }
    const rows = (fit.problems || []).map((p) => {
      const card = ctx.cardName ? ctx.cardName(p.code) : "#" + p.code;
      const right = p.limit == null ? t("online.deck.absent_row")
        : t("online.deck.limit_row", {copies: p.copies, limit: p.limit});
      return '<div class="prob"><span>' + esc(card) + "</span><span>" + esc(right) + "</span></div>";
    }).join("");
    // Each fact once: the table carries the match, the list and the master rule; the line under it carries the rest
    // (card pool, LP, hands, what the room refuses). The frame often repeats the rule word in `rules`.
    const ruleWord = room.master_rule ? "online.rule." + room.master_rule : "";
    const facts = (room.rules || []).filter((m) => {
      const k = msgKey(m);
      return k && k !== "online.rule.best_of" && k !== ruleWord;
    });
    return '<div class="ak-scrim" data-act="online:closewhy"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(room.host || t("online.ui.unknown_host")) +
      '" data-close="online:closewhy"><div class="grab"></div>' +
      '<h2>' + esc(room.host || t("online.ui.unknown_host")) + "</h2>" +
      '<div class="sh-body">' +
      '<div class="olsec"><h3>' + esc(t("online.ui.room_rules")) + '</h3><dl class="olrules">' +
      "<dt>" + esc(t("online.deck.match")) + "</dt><dd>" + esc(room.best_of
        ? t("online.deck.best_of", {n: room.best_of}) : t("online.deck.single")) + "</dd>" +
      "<dt>" + esc(t("online.deck.banlist")) + "</dt><dd>" + esc(list) + "</dd>" +
      (room.best_of && room.master_rule ? "<dt>" + esc(t("online.deck.rule")) + "</dt><dd>" +
        esc(t("online.rule." + room.master_rule)) + "</dd>" : "") +
      "</dl>" + (wordsOf(facts).length ? '<p class="olp m">' + esc(wordsOf(facts).join(" · ")) + "</p>" : "") + "</div>" +
      '<div class="olsec"><h3>' + esc(t("online.deck.your_deck", {name: deck ? deck.name : ""})) + "</h3>" +
      sentences.map((s) => '<p class="olbad">' + esc(s) + "</p>").join("") + rows + "</div>" +
      '<p class="olp m">' + esc(t("online.deck.no_banlist_note")) + "</p>" +
      '<div class="btnrow sh-sticky"><button class="rbtn primary" data-act="online:fixdeck">' + esc(t("online.deck.fix")) + "</button>" +
      '<button class="rbtn" data-act="online:usedeck">' + esc(t("online.deck.use_other")) + "</button></div>" +
      "</div></div>";
  }

  function chipsHTML() {
    const chip = (on, filter, label) => '<button class="olchip" data-act="online:filter" data-filter="' + filter +
      '" aria-pressed="' + (on ? "true" : "false") + '">' + esc(label) + "</button>";
    return '<div class="olchips">' + chip(st.waiting, "waiting", t("online.ui.waiting_only")) +
      chip(st.joinable, "joinable", t("online.ui.joinable_only")) + "</div>";
  }

  function statusHTML() {
    const open = (st.rooms || []).filter((room) => room.state === "waiting").length;
    const text = st.joining ? t("online.ui.joining")
      : st.fetchedAt
        ? t("online.ui.status", {n: open, time: fmtDate(st.fetchedAt, {hour: "2-digit", minute: "2-digit", hour12: false})})
        : t(st.loading ? "online.ui.checking" : "online.ui.not_checked");
    return '<div class="olstat"><span>' + esc(text) + '</span><button class="iconbtn' + (st.loading ? " spin" : "") +
      '" data-act="online:refresh" aria-label="' + esc(t("online.ui.refresh")) + '"' +
      (st.loading ? ' aria-busy="true" disabled' : "") + ">" + RESCAN + "</button></div>";
  }

  function emptyText() {
    const all = st.rooms || [];
    if (all.length && (st.waiting || st.joinable)) return t("online.ui.empty_filter");
    if (st.total > 0) return t("online.ui.empty_unknown", {n: st.total});
    return t("online.ui.empty");
  }

  function otherServersHTML() {
    const others = (st.servers || []).filter((s) => s.id !== st.server);
    if (!others.length) return "";
    return '<h3 class="olsrvh">' + esc(t("online.ui.other_servers")) + '</h3><div class="nearby olrows olsrv" role="list">' +
      others.map((s) => roomRowHTML({
        title: s.name,
        meta: s.custom ? t("online.ui.custom") : "",
        goHTML: "›",
        attrs: ' data-act="online:pickserver" data-server="' + esc(s.id) + '"',
      })).join("") + "</div>";
  }

  function serverPickerHTML() {
    const name = st.servers === null ? t("online.ui.loading_servers")
      : st.server ? serverName(st.server) : t("online.ui.no_servers");
    const count = st.rooms && !st.error ? t("online.ui.rooms", {n: st.total || st.rooms.length}) : "";
    const broken = st.serversError
      ? '<p class="ferr" role="alert">' + esc(msgText(st.serversError)) + "</p>" : "";
    return '<section class="rsec" aria-labelledby="ol-srv-h"><h3 id="ol-srv-h">' + esc(t("online.ui.server")) + "</h3>" +
      '<button class="pickbtn" data-act="online:openservers" aria-haspopup="listbox" aria-expanded="' +
      (st.picker ? "true" : "false") + '"' + (st.servers === null ? " disabled" : "") + ">" +
      '<span class="nm">' + esc(name) + "</span>" + (count ? '<span class="g">' + esc(count) + "</span>" : "") +
      CHEV + "</button>" + broken + "</section>";
  }

  // The Online tab's own deck selection (plan B): the saved decks the deck builder lists, remembered on the device.
  function deckPickerHTML() {
    if (!ctx.decks) return "";
    const list = savedDecks();
    const cur = deckById(pickDeck());
    const label = cur ? cur.name : t("online.ui.no_saved_decks");
    return '<section class="rsec" aria-labelledby="ol-deck-h"><h3 id="ol-deck-h">' + esc(t("online.ui.your_deck")) +
      "</h3>" +
      '<button class="pickbtn" data-act="online:opendeck" aria-haspopup="listbox" aria-expanded="' +
      (st.deckSheet ? "true" : "false") + '"' + (list.length ? "" : " disabled") + ">" +
      '<span class="nm">' + esc(label) + "</span>" + CHEV + "</button>" + (list.length ? '<p class="rhint">' + esc(t("online.ui.deck_fit_note")) + "</p>" : "") + "</section>";
  }

  function listHTML() {
    let h = '<section class="rsec">';
    if (st.error) {
      const title = errorTitle();
      const detail = asText(st.error) || t("online.ui.error_hint");
      h += '<div class="olerr" role="alert"><b>' + esc(title) + "</b><p>" + esc(detail) + "</p>" +
        '<div><button class="rbtn small" data-act="online:retry">' + esc(t("online.ui.retry")) + "</button></div></div>" +
        otherServersHTML() + createButtonHTML() + "</section>";
      return h;
    }
    h += chipsHTML() + createButtonHTML() + statusHTML();
    if (st.joinError) {
      h += '<div class="olerr" role="alert"><p>' + esc(asText(st.joinError) || t("online.ui.error_hint")) + "</p></div>";
    }
    // A partial list is not an error: the readable rooms are drawn, and the skipped ones are counted once.
    if (st.unreadable > 0) {
      h += '<p class="rnote" role="status">' + esc(t("online.ui.unreadable", {n: st.unreadable})) + "</p>";
    }
    if (st.rooms === null) {
      // The status line already says "Checking…" while the first request is in flight.
      if (!st.loading) h += '<p class="rnote">' + esc(t("online.ui.not_checked")) + "</p>";
    } else {
      const rows = visibleRooms();
      h += rows.length
        ? '<div class="nearby olrows" role="list">' + rows.map(rowHTML).join("") + "</div>"
        : '<p class="rnote">' + esc(emptyText()) + "</p>";
    }
    return h + "</section>";
  }

  function serverSheetHTML() {
    const servers = st.servers || [];
    const rows = servers.length
      ? '<div class="decklist" role="listbox" aria-label="' + esc(t("online.ui.server_picker_aria")) + '">' +
        servers.map((s) => '<div class="olsrvrow"><button class="deckrow' + (s.id === st.server ? " sel" : "") +
          '" role="option" aria-selected="' + (s.id === st.server ? "true" : "false") +
          '" data-act="online:pickserver" data-server="' + esc(s.id) + '">' +
          '<span class="col"><span class="nm">' + esc(s.name) + "</span>" +
          '<span class="sub">' + esc([s.address && s.duelport ? s.address + ":" + s.duelport : "",
            s.custom ? t("online.ui.custom") : ""].filter(Boolean).join(" · ")) + "</span></span></button>" +
          (s.custom ? '<button class="iconbtn oldel" data-act="online:removeserver" data-server="' + esc(s.id) +
            '" aria-label="' + esc(t("online.ui.delete_server_aria", {name: s.name})) + '">' + TRASH + "</button>" : "") +
          "</div>").join("") + "</div>"
      : '<p class="rnote">' + esc(t("online.ui.no_servers")) + "</p>";
    const broken = st.serversError
      ? '<p class="ferr" role="alert">' + esc(msgText(st.serversError)) + "</p>" : "";
    return '<div class="ak-scrim" data-act="online:closeservers"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(t("online.ui.servers")) +
      '" data-close="online:closeservers"><div class="grab"></div><h2>' + esc(t("online.ui.servers")) + "</h2>" +
      '<div class="sh-body">' + broken + (st.sheetError ? '<p class="ferr" role="alert">' + esc(msgText(st.sheetError)) + "</p>" : "") + rows + "</div>" +
      '<button class="rbtn wide sh-sticky" data-act="online:addserver">' + esc(t("online.ui.add_server")) + "</button></div>";
  }

  function deckSheetHTML() {
    const list = savedDecks();
    const cur = pickDeck();
    const rows = list.length
      ? '<div class="decklist" role="listbox" aria-label="' + esc(t("online.ui.deck_picker_aria")) + '">' +
        list.map((d) => '<button class="deckrow' + (d.id === cur ? " sel" : "") + '" role="option" aria-selected="' +
          (d.id === cur ? "true" : "false") + '" data-act="online:pickdeck" data-deck="' + esc(d.id) + '">' +
          '<span class="col"><span class="nm">' + esc(d.name) + "</span></span></button>").join("") + "</div>"
      : '<p class="rnote">' + esc(t("online.ui.no_saved_decks_hint")) + "</p>";
    return '<div class="ak-scrim" data-act="online:closedeck"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(t("online.ui.deck_picker_aria")) +
      '" data-close="online:closedeck"><div class="grab"></div><h2>' + esc(t("online.ui.your_deck")) + "</h2>" +
      '<div class="sh-body"><p class="rnote">' + esc(t("online.ui.deck_picker_note")) + "</p>" + rows + "</div></div>";
  }

  function addSheetHTML() {
    const a = st.add;
    const field = (id, label, value, opts) => {
      const o = opts || {};
      return '<div class="rfield"><label for="' + id + '">' + esc(label) + '</label>' +
        (o.hint ? '<p class="rhint">' + esc(o.hint) + "</p>" : "") +
        '<input id="' + id + '" class="rinput' + (o.mono ? " mono" : "") + '"' +
        (o.numeric ? ' inputmode="numeric"' : "") + ' autocomplete="off" spellcheck="false" value="' +
        esc(value) + '"></div>';
    };
    const proto = a.roomlistprotocol === "https" ? "https" : "http";
    const protoBtn = (p) => '<button class="olchip" data-act="online:protocol" data-proto="' + p +
      '" aria-pressed="' + (proto === p) + '">' + p.toUpperCase() + "</button>";
    return '<div class="ak-scrim" data-act="online:closeadd"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(t("online.ui.add_server_title")) +
      '" data-close="online:closeadd"><div class="grab"></div><h2>' + esc(t("online.ui.add_server_title")) + "</h2>" +
      '<div class="sh-body"><p class="rnote">' + esc(t("online.ui.add_server_note")) + "</p>" +
      (a.error ? '<p class="ferr" role="alert">' + esc(msgText(a.error)) + "</p>" : "") +
      field("onsrvname", t("online.ui.server_name"), a.name, {hint: t("online.ui.server_name_hint")}) +
      field("onsrvaddr", t("online.ui.server_address"), a.address, {mono: true, hint: t("online.ui.server_address_hint")}) +
      field("onsrvduel", t("online.ui.duel_port"), a.duelport, {numeric: true}) +
      field("onsrvroom", t("online.ui.room_address"), a.roomaddress, {mono: true, hint: t("online.ui.room_address_hint")}) +
      field("onsrvlist", t("online.ui.list_port"), a.roomlistport, {numeric: true}) +
      '<div class="rfield"><span class="flabel">' + esc(t("online.ui.protocol")) + '</span><div class="olchips">' +
      protoBtn("http") + protoBtn("https") + "</div></div>" +
      '<div class="olrow sh-sticky"><button class="rbtn quiet" data-act="online:closeadd">' + esc(t("online.ui.cancel")) +
      '</button><button class="rbtn" data-act="online:saveserver">' + esc(t("online.ui.save_server")) + "</button></div></div></div>";
  }

  function passwordSheetHTML() {
    const room = roomById(st.pw.roomId);
    const title = room && room.host ? room.host : t("online.ui.password");
    const show = !!st.pw.show;
    return '<div class="ak-scrim" data-act="online:closepw"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(t("online.ui.password")) +
      '" data-close="online:closepw"><div class="grab"></div><h2>' + esc(title) + "</h2>" +
      '<div class="sh-body rfield"><label for="onpw">' + esc(t("online.ui.password")) + '</label><div class="pwrow">' +
      '<div class="pwbox"><input id="onpw" class="rinput" type="' + (show ? "text" : "password") +
      '" maxlength="20" autocomplete="off" spellcheck="false" placeholder="' +
      esc(t("online.ui.password_placeholder")) + '" value="' + esc(st.pw.value) + '">' +
      '<button class="pwshow" data-act="online:pwshow" aria-pressed="' + show + '" aria-label="' +
      esc(t(show ? "online.ui.hide" : "online.ui.show")) + '">' + esc(t(show ? "online.ui.hide" : "online.ui.show")) +
      "</button></div><button class=\"rbtn\" data-act=\"online:joinpw\">" + esc(t("online.ui.join")) +
      "</button></div></div></div>";
  }

  // ---------------------------------------------------------------- Create room sheet (mocks create-room/2-3)

  /** The chosen banlist, "No banlist" for hash 0, the hash when the server lists it but this app cannot name it. */
  function listWord(d) {
    if (d.lflist === 0) return t("online.create.no_banlist");
    if (d.lflist == null) return t("online.create.banlist_loading");
    const entry = (d.lists || []).find((l) => Number(l.hash) === Number(d.lflist));
    if (entry) return listLabel(entry.name, String(entry.hash));
    return t("online.ui.unknown_list", {hash: (Number(d.lflist) >>> 0).toString(16).padStart(8, "0")});
  }

  const rulesWord = (d) => t("online.rule." + d.mode) + " · " + t("online.create.pool." + d.pool);

  /** The deck row's fit line, the same check the room rows carry, for the draft's list and rules (R7). */
  function createFitLine(d) {
    if (!selection()) return null;
    const fit = d.fit || {};
    const list = listWord(d);
    if (fit.status === "ok") return {text: t("online.create.fit_ok"), cls: "ok", mark: "✓"};
    if (fit.status !== "over") {
      return {text: t(d.checking || !d.fit ? "online.create.checking" : "online.create.fit_unchecked"), cls: "muted", mark: ""};
    }
    const over = Number(fit.over) || 0;
    const absent = Number(fit.absent) || 0;
    if (absent && absent === over) return {text: t("online.create.fit_absent", {n: absent, list}), cls: "bad", mark: "!"};
    let text = t("online.create.fit_over", {n: over, list});
    if (absent && absent < over) text += " · " + t("online.create.fit_absent", {n: absent, list});
    return {text, cls: "bad", mark: "!"};
  }

  /** A pickable row: label, value (and its small line), a chevron. The accessible name is the row's own text. */
  function crRow(label, value, act, o) {
    const opt = o || {};
    return '<button type="button" class="crrow" data-act="' + act + '"' + (opt.data || "") + ">" +
      '<span class="k">' + esc(label) + '</span><span class="v' + (opt.bad ? " bad" : "") + '">' + esc(value) +
      (opt.sub ? "<small>" + esc(opt.sub) + "</small>" : "") + "</span>" + CHEV + "</button>";
  }

  function crField(id, label, value, o) {
    const opt = o || {};
    const err = opt.error ? asText(opt.error) : "";
    const hint = opt.hint || opt.count
      ? '<p class="rhint">' + (opt.hint ? esc(opt.hint) : "") +
        (opt.count ? '<span class="crcount" id="' + id + '-count">' + esc(opt.count) + "</span>" : "") + "</p>"
      : "";
    return '<div class="rfield"><label for="' + id + '">' + esc(label) + "</label>" + hint +
      '<input id="' + id + '" class="rinput" type="text"' + (opt.numeric ? ' inputmode="numeric" pattern="[0-9]*"' : "") +
      ' autocomplete="off" spellcheck="false" placeholder="' + esc(opt.placeholder || "") + '" value="' + esc(value) + '"' +
      (err ? ' aria-invalid="true" aria-describedby="' + id + '-err"' : "") + ">" +
      (err ? '<p id="' + id + '-err" class="ferr" role="alert">' + esc(err) + "</p>" : "") + "</div>";
  }

  function crChips(label, options, current, act, attr) {
    return '<div class="rfield"><span class="flabel">' + esc(label) + '</span><div class="olchips crseg">' +
      options.map((o) => '<button type="button" class="olchip" data-act="' + act + '" ' + attr + '="' +
        esc(String(o.value)) + '" aria-pressed="' + (String(o.value) === String(current)) + '">' +
        esc(o.label) + "</button>").join("") + "</div></div>";
  }

  function crCheck(flag, on, label, hint) {
    return '<button type="button" class="crcheck" role="checkbox" aria-checked="' + !!on +
      '" data-act="online:createflag" data-flag="' + flag + '"><span class="bx' + (on ? " on" : "") +
      '" aria-hidden="true"></span><span>' + esc(label) + (hint ? "<small>" + esc(hint) + "</small>" : "") +
      "</span></button>";
  }

  /** The sheet's frame: grab bar, title, the scrolling body and the Cancel/Create row. A sub-list goes Back to the
   *  draft instead of closing it. */
  function createShell(d, body, label) {
    const left = d.sub
      ? '<button class="rbtn quiet" data-act="online:createsub">' + esc(t("online.create.back")) + "</button>"
      : '<button class="rbtn quiet" data-act="online:closecreate">' + esc(t("online.create.cancel")) + "</button>";
    return '<div class="ak-scrim" data-act="online:closecreate"></div>' +
      '<div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + esc(label) +
      '" data-close="online:closecreate"><div class="grab"></div><h2>' + esc(label) + "</h2>" +
      '<div class="sh-body">' + body + "</div>" +
      '<div class="olrow sh-sticky">' + left + '<button class="rbtn" data-act="online:create"' +
      (d.creating ? ' disabled aria-busy="true"' : "") + ">" +
      esc(t(d.creating ? "online.create.creating" : "online.create.submit")) + "</button></div></div>";
  }

  function crList(rows, current, act, attr, aria) {
    return '<div class="decklist" role="listbox" aria-label="' + esc(aria) + '">' + rows.map((r) =>
      '<button type="button" class="deckrow' + (String(r.value) === String(current) ? " sel" : "") +
      '" role="option" aria-selected="' + (String(r.value) === String(current)) + '" data-act="' + act + '" ' +
      attr + '="' + esc(String(r.value)) + '"><span class="nm">' + esc(r.label) + "</span></button>").join("") +
      "</div>";
  }

  function createBody(d, errs) {
    const deck = deckById(pickDeck());
    const server = st.server ? serverName(st.server) : t("online.create.no_server_short");
    const fit = createFitLine(d);
    const top = ["name", "server", "deck", "best_of", "lflist", "mode", "pool"].filter((k) => errs[k])
      .map((k) => '<p class="ferr" role="alert">' + esc(asText(errs[k])) + "</p>").join("");
    let h = (d.error ? '<p class="ferr" role="alert">' + esc(asText(d.error)) + "</p>" : "") + top;
    h += crRow(t("online.create.server"), server, "online:openservers");
    h += crRow(t("online.create.deck"), deck ? deck.name : t("online.create.no_deck"), "online:opendeck",
      {sub: fit ? (fit.mark ? fit.mark + " " : "") + fit.text : "", bad: !!(fit && fit.cls === "bad")});
    h += crChips(t("online.create.match"),
      [{value: 1, label: t("online.create.bo1")}, {value: 3, label: t("online.create.bo3")}],
      d.bestOf, "online:createbo", "data-bo");
    h += crRow(t("online.create.banlist"), listWord(d), "online:createsub", {data: ' data-sub="banlist"'});
    h += crRow(t("online.create.rules"), rulesWord(d), "online:createsub", {data: ' data-sub="rules"'});
    h += crField("oncrpw", t("online.create.password"), d.password,
      {hint: t("online.create.password_hint"), placeholder: t("online.create.password_placeholder"),
        error: errs.password});
    // The counter follows the typing; the field error appears as soon as the bytes are over, before any Create.
    const notesOver = noteBytes(d.notes) > NOTES_BYTES
      ? {msg: "online.create.err.notes_long", args: {n: NOTES_BYTES}} : null;
    h += crField("oncrnotes", t("online.create.notes"), d.notes,
      {hint: t("online.create.notes_hint"),
        count: t("online.create.notes_count", {used: noteBytes(d.notes), total: NOTES_BYTES}), error: errs.notes || notesOver});
    h += '<button type="button" class="crmore" data-act="online:createmore" aria-expanded="' + !!d.more + '">' +
      esc(t(d.more ? "online.create.fewer" : "online.create.more")) + CHEV + "</button>";
    if (d.more) {
      h += '<div class="crgrid">' +
        crField("oncrlp", t("online.create.lp"), d.lp, {numeric: true, error: errs.lp}) +
        crField("oncrhand", t("online.create.hand"), d.hand, {numeric: true, error: errs.hand}) +
        crField("oncrdraw", t("online.create.draw"), d.draw, {numeric: true, error: errs.draw}) + "</div>" +
        crField("oncrtime", t("online.create.time"), d.time,
          {numeric: true, hint: t("online.create.time_hint"), error: errs.time_limit});
      h += crChips(t("online.create.pool"),
        CREATE_POOLS.map((p) => ({value: p, label: t("online.create.pool." + p)})), d.pool,
        "online:createpool", "data-pool");
      // R5: these two are Master Rule settings; on a special mode they would ask EDOPro for a Custom room.
      if (isMasterRule(d.mode)) {
        h += crCheck("tcgRulings", d.tcgRulings, t("online.create.tcg_rulings"), t("online.create.tcg_rulings_hint"));
        h += crCheck("noShuffle", d.noShuffle, t("online.create.no_shuffle"), "");
      }
      h += crCheck("noCheckContent", d.noCheckContent, t("online.create.no_check_content"),
        t("online.create.no_check_content_hint"));
      h += crCheck("noCheckSize", d.noCheckSize, t("online.create.no_check_size"), "");
    }
    h += '<p class="rnote">' + esc(t("online.create.closes_note")) + "</p>";
    return h;
  }

  function createSheetHTML() {
    const d = st.create;
    const errs = Object.assign({}, d.serverErrors, d.clientErrors);
    const title = t("online.create.title");
    if (d.sub === "banlist") {
      const rows = [{value: 0, label: t("online.create.no_banlist")}].concat(
        (d.lists || []).map((l) => ({value: Number(l.hash), label: listLabel(l.name, String(l.hash))})));
      return createShell(d, crList(rows, d.lflist, "online:createbanlist", "data-hash", title + " · " +
        t("online.create.banlist")), title);
    }
    if (d.sub === "rules") {
      const rows = CREATE_MODES.map((mode) => ({value: mode, label: t("online.rule." + mode)}));
      return createShell(d, crList(rows, d.mode, "online:createmode", "data-mode", title + " · " +
        t("online.create.rules")), title);
    }
    return createShell(d, createBody(d, errs), title);
  }

  function createButtonHTML() {
    const name = st.server ? serverName(st.server) : "";
    const cap = name ? t("online.create.caption", {server: name}) : t("online.create.no_server");
    return '<button type="button" class="crbtn" data-act="online:opencreate"' + (st.server ? "" : " disabled") + ">" +
      PLUS + esc(t("online.create.button")) + "</button>" +
      '<p class="rnote crcap">' + esc(cap) + "</p>";
  }

  function sheetsHTML() {
    return (st.create ? createSheetHTML() : "") +
      (st.add ? addSheetHTML() : st.picker ? serverSheetHTML() : "") +
      (st.deckSheet ? deckSheetHTML() : "") +
      (st.pw ? passwordSheetHTML() : "") +
      (st.outcome ? outcomeSheetHTML() : "") +
      (st.whyRoom ? problemsSheetHTML() : "");
  }

  function panelHTML() {
    return serverPickerHTML() + deckPickerHTML() + listHTML() + sheetsHTML();
  }

  function headHTML() {
    return '<h2 class="sr-only">' + esc(t("online.ui.title")) + '</h2><p class="tabintro">' +
      esc(t("online.ui.intro")) + "</p>";
  }

  function tabsHTML(active) {
    const tab = (key, label) => '<button role="tab" data-act="online:tab" data-tab="' + key + '" aria-selected="' +
      (active === key ? "true" : "false") + '"' + (active === key ? ' class="sel"' : "") + ">" + esc(label) + "</button>";
    return '<div class="seg" role="tablist" style="margin-top:4px">' +
      tab("online", t("online.ui.tab_online")) + tab("local", t("online.ui.tab_local")) + "</div>";
  }

  // Mock screenshots: the same intake as a live socket, one payload per screen (web/mock/93-…).
  function mockInit(p) {
    if (!p) return;
    if (p.servers) onMessage({type: "online_servers", servers: p.servers, error: p.servers_error || null});
    if (p.server) st.server = p.server;
    if (p.deck) st.deckId = p.deck;
    if (p.rooms) {
      if (p.server) st.server = p.server;
      if (p.sent_deck !== undefined) st.sentDeck = p.sent_deck;
      onMessage(Object.assign({type: "online_rooms", server: p.server || st.server}, p.rooms));
    }
    if (p.why) { st.whyRoom = String(p.why); ctx.render(); }
    // The Create room sheet for screenshots (web/mock): the same fields a room_create_check reply would fill.
    if (p.create) {
      openCreate();
      const d = st.create;
      d.lists = Array.isArray(p.create.lists) ? p.create.lists : [];
      d.defaultHash = p.create.default_hash != null ? Number(p.create.default_hash) : null;
      if (p.create.lflist != null) d.lflist = Number(p.create.lflist);
      else if (d.defaultHash != null) d.lflist = d.defaultHash;
      d.fit = p.create.fit || null;
      d.serverErrors = p.create.errors || {};
      d.more = !!p.create.more;
      if (p.create.notes != null) d.notes = String(p.create.notes);
      if (p.create.password != null) d.password = String(p.create.password);
      if (p.create.best_of === 3) d.bestOf = 3;
      if (p.create.mode) d.mode = p.create.mode;
      if (p.create.pool) d.pool = p.create.pool;
      d.checking = false;
      ctx.render();
    }
    if (p.attempt || p.outcome) {
      const room = p.attempt ? roomById(String(p.attempt.id)) : null;
      st.attempt = room ? {room, password: p.attempt.password || "", address: joinAddress(serverOf(st.server), room)} : null;
      st.joining = room ? room.id : null;
      if (p.outcome) { st.outcome = p.outcome; st.joining = null; }
      else if (p.attempt && p.attempt.joining) st.joining = room ? room.id : null;
      ctx.render();
    }
  }

  return {headHTML, tabsHTML, panelHTML, onMessage, act, enter, reset, input, serverName, mockInit,
    // Read-only state for screenshots and tests.
    state: () => st};
}
