// Error values on the wire: Phase 0 `{text, msg, args}` (or a bare string from an old
// server/mock). One place decides the rendered text and whether it is the quiet "Stopped."
// (docs/plans/i18n-phase0-schema.md §4 C15, §5.1).
import {asText, msgKey} from "./i18n.js";

/** `{text, key, stopped}` for an error wrapper `{message, action, msg?}` or a bare message. */
export function errorInfo(e) {
  const message = e && typeof e === "object" && "message" in e ? e.message : e;
  const key = (e && e.msg) || msgKey(message);
  // Phase 0 mocks/older servers still send the bare English string.
  const stopped = key === "ask.err.stopped" || (typeof message === "string" && /^Stopped\b/.test(message));
  return {text: asText(message), key, stopped};
}
