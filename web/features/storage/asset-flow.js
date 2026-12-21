// The owning screens' delete path (plan rev 7 §4): Card art, the Describe model and on-device models open the same
// reviewed preview -> confirm sheet as Settings > Storage, with the Busy and other-copy refusals. One wrapper around
// ./flow.js and ./sheet.js keeps the markup and the state machine in one place; each screen only renders the sheet
// and routes its own action prefix.
import {createFlow} from "./flow.js";

export function createAssetFlow({send, render, prefix, onDone}) {
  const flow = createFlow({
    send,
    onDone(report, kind) {
      if (onDone) onDone(report, kind);
      render();
    },
  });
  const action = (name) => prefix + ":" + name;
  return {
    /** Review a deletion of `kind` ("art" | "models"), optionally narrowed to one model. */
    open(kind, extra) {
      flow.start("delete", Object.assign({kind}, extra || {}));
      render();
    },
    act(kind) {
      const a = kind.slice(prefix.length + 1);
      if (a === "close") flow.close();
      else if (a === "retry") flow.retry();
      else if (a === "confirm") flow.confirm();
      render();
    },
    onMessage(m) {
      if (!flow.onMessage(m)) return false;
      render();
      return true;
    },
    html(usage) { return flow.html(usage, prefix, true); },
    close() { return flow.close(); },
    get isOpen() { return flow.state.open; },
    get state() { return flow.state; },
    action,
  };
}
