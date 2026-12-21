// "Describe a card" model (docs/design/deck-builder.md, Search): the optional 1.2 GB download that turns on semantic search.
// Settings shows this panel; the deck builder's search asks `ready()`. Server messages: describe_status /
// describe_download / describe_cancel (docs/design/api/cards-and-decks.md). Actions are `dm:*`. Deleting the model
// goes through the shared Storage preview/confirm sheet (plan rev 7 §4), not describe_remove.
import {esc} from "../../render/card.js";
import {t} from "../../lib/i18n.js";
import {createAssetFlow} from "../storage/asset-flow.js";
import {reportCardHTML} from "../storage/sheet.js";

const GB = 1e9;
const MODEL_ID = "qwen3-embed-0.6b-fp16";
const size = (b) => (b >= GB ? (b / GB).toFixed(1) + " GB" : Math.round(b / 1e6) + " MB");

export function describeModel(ctx) {
  // st: the last describe_status ({installed, downloading, bytes, total, error}) or null before the first one.
  let st = null;
  let arm = null;          // "data" (download on mobile data): the second tap confirms
  let armTimer = 0;
  let mockTimer = 0;
  let report = null;
  const flow = createAssetFlow({
    send: (m) => { if (!ctx.mock) ctx.send(m); },
    render: () => ctx.render(),
    prefix: "dm",
    onDone(r) {
      report = r;
      // The server remeasured the model tree; ask its status again so the panel says the truth.
      if (!ctx.mock) ctx.send({t: "describe_status"});
    },
  });

  function setStatus(s) {
    st = s;
    if (ctx.onReady) ctx.onReady(!!(s && s.installed));
  }
  function armFor(kind) {
    arm = kind;
    clearTimeout(armTimer);
    armTimer = setTimeout(() => { arm = null; ctx.render(); }, 5000);
  }

  // Mock mode: a fake download that moves 4% per tick.
  const MOCK_TOTAL = 1200510818;
  function mockSend(m) {
    if (m.t === "describe_status" && !st) setStatus({installed: false, downloading: false, bytes: 0, total: MOCK_TOTAL, error: null});
    else if (m.t === "describe_download") {
      setStatus(Object.assign({}, st, {downloading: true, error: null}));
      clearInterval(mockTimer);
      mockTimer = setInterval(() => {
        const bytes = Math.min(st.total, st.bytes + st.total * 0.04);
        const done = bytes >= st.total;
        setStatus(Object.assign({}, st, {bytes, downloading: !done, installed: done}));
        if (done) clearInterval(mockTimer);
        ctx.render();
      }, 400);
    } else if (m.t === "describe_cancel") { clearInterval(mockTimer); setStatus(Object.assign({}, st, {downloading: false})); }
    else if (m.t === "describe_remove") setStatus({installed: false, downloading: false, bytes: 0, total: MOCK_TOTAL, error: null});
  }
  const send = (m) => (ctx.mock ? mockSend(m) : ctx.send(m));

  function html() {
    const intro = '<p class="dmnote">' + t("app.describe.intro") + '</p>';
    let body;
    if (!st) {
      body = '<p class="dmline" role="status">' + t("app.describe.checking") + '</p>';
    } else if (st.installed) {
      body = '<p class="dmline" role="status"><span class="dmok" aria-hidden="true">✓</span> ' +
        t("app.describe.installed", {size: size(st.total)}) + '</p>' +
        '<div class="artbtns"><button class="artbtn danger" data-act="dm:remove">' +
        t("app.describe.remove") + "</button></div>";
    } else {
      const pct = st.total ? Math.min(100, Math.round((st.bytes / st.total) * 100)) : 0;
      const line = st.error ? '<span class="dmerr">' + esc(st.error) + "</span>"
        : st.downloading ? t("app.describe.downloading", {done: size(st.bytes), total: size(st.total), pct})
        : st.bytes > 0 ? t("app.describe.paused", {done: size(st.bytes), total: size(st.total)})
        : t("app.describe.not_downloaded", {size: size(st.total)});
      const cell = !st.downloading && ctx.network() === "cellular";
      const go = st.bytes > 0 ? t("app.describe.resume") : t("app.describe.download", {size: size(st.total)});
      const btn = st.downloading
        ? '<button class="artbtn" data-act="dm:pause">' + t("app.describe.pause") + '</button>'
        : '<button class="artbtn' + (cell && arm === "data" ? " confirm" : "") + '" data-act="dm:download">' +
          (cell ? (arm === "data" ? t("app.describe.data_arm") : t("app.describe.on_data", {action: go})) : go) + "</button>";
      // A partial download is still owned bytes: its own cleanup goes through the reviewed sheet too.
      const cleanup = !st.downloading && st.bytes > 0
        ? '<button class="artbtn danger" data-act="dm:remove">' + t("app.describe.remove") + "</button>" : "";
      body = '<p class="dmline" role="status" aria-live="polite">' + line + "</p>" +
        (st.downloading || st.bytes > 0 ? '<div class="artbar" aria-hidden="true"><i style="width:' + pct + '%"></i></div>' : "") +
        (cell ? '<p class="dmnote">' + t("app.describe.wifi_note") + "</p>" : "") +
        '<div class="artbtns">' + btn + cleanup + "</div>";
    }
    return '<div class="field-group dmpanel" data-feature="describe" id="set-describe" role="group" aria-labelledby="lb-describe">' +
      '<h3 class="flabel" id="lb-describe">' + t("app.describe.title") + '</h3>' + intro + body +
      (report ? reportCardHTML(report, "delete", [["dm:reportclose", t("storage.expired.close")]]) : "") +
      flow.html() + "</div>";
  }

  function act(kind) {
    const a = kind.slice(3);
    if (a === "close" || a === "confirm" || a === "retry") { flow.act(kind); return; }
    if (a === "reportclose") { report = null; ctx.render(); return; }
    if (a === "download") {
      if (ctx.network() === "cellular" && arm !== "data") { armFor("data"); ctx.render(); return; }
      arm = null;
      send({t: "describe_download"});
    } else if (a === "pause") send({t: "describe_cancel"});
    else if (a === "remove") {
      if (ctx.mock) { send({t: "describe_remove"}); ctx.render(); return; }
      report = null;
      flow.open("models", {model: MODEL_ID});
      return;
    }
    ctx.render();
  }

  // True when the message was a describe_status (pushed during a download, or a reply).
  function onMessage(m) {
    if (flow.onMessage(m)) return true;
    if (!m || m.t !== "describe_status") return false;
    setStatus(m);
    ctx.render();
    return true;
  }

  return {
    html, act, onMessage,
    refresh() { send({t: "describe_status"}); },
    ready: () => !!(st && st.installed),
    assetOpen: () => flow.isOpen,
    closeAssetFlow() { if (flow.isOpen) flow.close(); },
  };
}
