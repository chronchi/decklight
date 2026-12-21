// The reviewed preview -> confirm state machine shared by Games and Settings > Storage
// (docs/plans/2026-12-11-storage.md §4): every *_preview is single-use and bound to the reviewed consequences,
// an expired preview offers "Review again", dismissal releases the preview, and a consumed confirmation replays
// its old report without writes. The server owns all checks; this only carries request/reply correlation.
import {flowSheetHTML} from "./sheet.js";

const COMMANDS = {
  delete: {preview: "storage_delete_preview", confirm: "storage_delete_confirm"},
  rebuild: {preview: "storage_rebuild_preview", confirm: "storage_rebuild_confirm"},
  restore: {preview: "storage_lan_restore_preview", confirm: "storage_lan_restore_confirm"},
  cap: {preview: "storage_cap_preview", confirm: "storage_cap_confirm"},
};

const EXPIRED = "server.storage.expired";
const PRESETS = [300, 500, 1024];
let FLOWS = 0;

export function createFlow({send, onDone} = {}) {
  const st = {
    open: false,
    kind: null,
    itemKind: null,
    args: null,
    preview: null,
    pending: false,
    confirming: false,
    expired: false,
    error: null,
    report: null,
    rows: null,
    // cap sheet
    capChoice: "off",
    custom: null,
    previewValue: null,
    previewKind: null,
  };
  let seq = 0;
  let req = null;
  const flowId = ++FLOWS;

  const command = (name, args) => {
    req = "storage-flow:" + flowId + ":" + (++seq);
    send({t: name, args, req});
    return req;
  };
  const sameValue = (a, b) => (a == null ? "off" : a) === (b == null ? "off" : b);

  function start(kind, args, rows) {
    const cmds = COMMANDS[kind];
    st.kind = kind;
    st.itemKind = (args && args.kind) || (kind === "rebuild" ? "logs" : kind === "restore" ? "lan" : kind === "cap" ? "games" : null);
    st.args = args || {};
    st.rows = rows || null;
    st.open = true;
    st.preview = null;
    st.pending = true;
    st.confirming = false;
    st.expired = false;
    st.error = null;
    st.report = null;
    st.previewKind = kind;
    st.previewValue = kind === "cap" ? (st.args.limit_mib == null ? "off" : st.args.limit_mib) : null;
    command(cmds.preview, st.args);
  }

  function close() {
    if (!st.open) return false;
    // Dismissal releases the preview (a consumed confirmation has none left to release).
    if (st.preview && !st.confirming && !st.report) {
      command("storage_preview_dismiss", {preview_id: st.preview.preview_id});
    }
    st.open = false;
    st.preview = null;
    st.pending = false;
    st.confirming = false;
    st.error = null;
    st.expired = false;
    st.args = null;
    st.itemKind = null;
    st.rows = null;
    st.previewValue = null;
    return true;
  }

  function onMessage(m) {
    if (!m || m.req == null || m.req !== req) return false;
    const kind = st.previewKind;
    const cmds = COMMANDS[kind];
    if (!cmds) return true;
    if (m.t === cmds.preview) {
      st.pending = false;
      if (m.error) {
        if (m.error.msg === EXPIRED) st.expired = true;
        else st.error = m.error;
        st.preview = null;
      } else {
        st.preview = m.result || {};
        // The sheet was dismissed while its review was still being built: release the preview now.
        if (!st.open && st.preview.preview_id) {
          const id = st.preview.preview_id;
          st.preview = null;
          command("storage_preview_dismiss", {preview_id: id});
        }
      }
      return true;
    }
    if (m.t === cmds.confirm) {
      st.pending = false;
      st.confirming = false;
      const reviewed = st.preview;
      if (m.error) {
        if (m.error.msg === EXPIRED) st.expired = true;
        else st.error = m.error;
        st.preview = null;
        st.open = true;
        return true;
      }
      st.preview = null;
      st.open = false;
      st.report = m.result || {};
      if (onDone) onDone(st.report, kind, reviewed);
      return true;
    }
    // storage_preview_dismiss's own reply (and anything else on this request) is not shown.
    return true;
  }

  return {
    state: st,
    start,
    close,
    onMessage,
    // Escape / Android back: the open sheet closes before the screen.
    back() { return this.close(); },
    retry() {
      if (st.kind === "cap") return this.startCap(st.capChoice, st.custom);
      start(st.kind, st.args || {}, st.rows);
      return true;
    },
    confirm() {
      if (!st.preview || st.pending || st.confirming) return false;
      if (st.kind === "cap" && !sameValue(st.previewValue, st.capChoice === "custom" ? st.custom : st.capChoice)) {
        // The reviewed policy is not the one on screen: review the chosen one first.
        return this.startCap(st.capChoice, st.custom);
      }
      st.confirming = true;
      command(COMMANDS[st.kind].confirm, {preview_id: st.preview.preview_id});
      return true;
    },
    // --- cap sheet ---------------------------------------------------------------------------------------------
    openCap(usage) {
      const raw = usage ? usage.limit_mib : null;
      const value = raw == null ? "off" : PRESETS.includes(raw) ? raw : "custom";
      this.startCap(value, PRESETS.includes(raw) || raw == null ? null : raw);
    },
    startCap(value, custom) {
      st.capChoice = value == null ? "off" : value;
      if (custom != null) st.custom = custom;
      const limit = st.capChoice === "off" ? null
        : st.capChoice === "custom" ? Math.max(1, Math.floor(Number(st.custom) || 0)) || null
        : st.capChoice;
      start("cap", {limit_mib: limit});
      return true;
    },
    setCustom(value) {
      st.custom = value === "" ? null : Math.max(0, Math.floor(Number(value) || 0));
      st.capChoice = "custom";
    },
    /** Called by a screen action or the custom field's change event. */
    capset(value) {
      if (value === "custom") {
        st.capChoice = "custom";
        return true;
      }
      if (value === "off") return this.startCap("off", null);
      const numeric = Number(value);
      return Number.isFinite(numeric) && numeric > 0 ? this.startCap(numeric, null) : true;
    },
    html(usage, prefix, passthrough) { return flowSheetHTML(st, usage, prefix, passthrough); },
  };
}
