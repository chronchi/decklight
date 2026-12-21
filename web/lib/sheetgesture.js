// One swipe-down-to-close behaviour for every sheet (user 2026-12-13: "in general it should be from anywhere in the
// screen from top to bottom it should close").
//
// A sheet with a grab bar promises the phone's own gesture: a downward drag closes it. Before this module the drag
// only started on the grab bar and the title band (app.js SWIPE_SHEETS), because a gesture on the body fought the
// body's own scrolling. Here the gesture starts anywhere on the sheet, and the scroll container under the finger
// decides: at its top a downward drag belongs to the sheet; scrolled content, a horizontal drag or a control keeps
// its own behaviour. The panel follows the finger and snaps back under the close threshold. The backdrop never moves.
//
// The pure decisions live in `shouldLock` and `swipeVerdict` (node tests: tests/js/sheet_gesture.test.mjs); the DOM
// wiring is `installSheetSwipe`, called once by app.js with one adapter per surface. Each surface keeps its own
// close/back action: a feature sheet's `data-close`, the pile's close, the log, the deck browser.

/** A drag must pass this many pixels before it counts as vertical intent. */
export const INTENT_PX = 8;
/** Past this distance a released drag closes the sheet. */
export const CLOSE_PX = 80;
/** A flick this fast (px/ms) closes even when it is shorter than CLOSE_PX. */
export const FLICK_PX_MS = 0.5;
/** A flick must also be at least this long, so a small jitter is never a close. */
export const FLICK_MIN_PX = 24;
/** The snap-back / close animation; skipped under prefers-reduced-motion. */
export const SETTLE_MS = 180;

/** Controls that keep their own gesture: fields, sliders, drag targets and the hand's cards. A plain button or row is
 *  still a tap (nothing moves, so nothing locks) but a drag from it belongs to the sheet: the user's "from anywhere". */
export const CONTROL_SELECTOR = "input, textarea, select, [contenteditable]:not([contenteditable=\"false\"]), " +
  "[role=\"slider\"], [draggable=\"true\"], .hcard";

/**
 * May this move start a sheet drag? Top of the scroll container, downward, more vertical than horizontal.
 * `startTop` is the scroll offset captured when the touch began (a list already scrolled never locks, even if the
 * finger carries it back to the top on the way down).
 */
export function shouldLock({y0, y, x0 = 0, x = 0, startTop = 0, locked = false}) {
  if (locked) return true;
  if (startTop > 0) return false;
  const dy = y - y0;
  const dx = x - x0;
  if (dy < INTENT_PX) return false;
  return Math.abs(dy) > Math.abs(dx);
}

/**
 * The verdict for a released drag: "close" (past the distance or a flick), "snap" (a real downward drag, too short)
 * or "scroll" (not a drag of ours: already scrolled, horizontal, or too small/upward).
 */
export function swipeVerdict({y0, y, x0 = 0, x = 0, scrollTop = 0, velocity = 0}) {
  const dy = y - y0;
  const dx = x - x0;
  if (scrollTop > 0) return "scroll";
  if (Math.abs(dx) > Math.abs(dy)) return "scroll";
  if (dy < INTENT_PX) return "scroll";
  if (dy >= CLOSE_PX || (dy >= FLICK_MIN_PX && velocity > FLICK_PX_MS)) return "close";
  return "snap";
}

/** The nearest scrollable ancestor of `target` inside `panel` (the sheet is its own scroller when it has no body). */
export function scrollParent(target, panel, view) {
  const win = view || (panel && panel.ownerDocument && panel.ownerDocument.defaultView);
  const style = win && win.getComputedStyle ? (el) => win.getComputedStyle(el) : null;
  for (let el = target; el && el !== panel; el = el.parentElement) {
    if (!style) break;
    const s = style(el);
    const y = s.overflowY;
    if ((y === "auto" || y === "scroll" || y === "overlay") && el.scrollHeight > el.clientHeight + 1) return el;
  }
  // No inner scroller: the panel itself scrolls (Ask's `.ak-bsheet`, Games' Export).
  if (panel && panel.scrollHeight > panel.clientHeight + 1) return panel;
  return panel || target;
}

/** The surface (sheet panel) under a touched element, as {el, dismiss}. */
function surfaceOf(target, surfaces) {
  let best = null;
  let bestDepth = -1;
  for (const s of surfaces) {
    const el = target.closest && target.closest(s.selector);
    if (!el) continue;
    let depth = 0;
    for (let n = el; n; n = n.parentElement) depth += 1;
    if (depth > bestDepth) { best = {el, dismiss: s.dismiss}; bestDepth = depth; }
  }
  return best;
}

/**
 * Wire the gesture once per document.
 * options: {
 *   surfaces: [{selector, dismiss(el)}],  // one adapter per surface; nearest ancestor wins
 *   reduceMotion: () => boolean,
 *   view: window (defaults to document.defaultView)
 * }
 * Returns a function that removes the listeners (tests and hot reloads).
 */
export function installSheetSwipe(doc, options = {}) {
  const surfaces = options.surfaces || [];
  const win = options.view || doc.defaultView || (typeof window !== "undefined" ? window : null);
  const reduce = () => (options.reduceMotion ? options.reduceMotion() : !!(win && win.matchMedia &&
    win.matchMedia("(prefers-reduced-motion: reduce)").matches));
  let g = null;              // {panel, scroll, startTop, y0, x0, y, x, t, velocity, locked, timer}
  let suppressClick = false; // a committed drag eats the click the browser would send after touchend
  let suppressTimer = 0;     // ...and only that one: never a tap 350 ms later
  function suppress() {
    suppressClick = true;
    if (suppressTimer) clearTimeout(suppressTimer);
    suppressTimer = setTimeout(() => { suppressClick = false; suppressTimer = 0; }, 350);
  }

  function reset(panel, animate) {
    if (!panel) return;
    if (animate && !reduce()) {
      panel.style.transition = "translate " + SETTLE_MS + "ms ease-out";
      panel.style.translate = "";
    } else {
      panel.style.transition = "none";
      panel.style.translate = "";
    }
    if (g && g.timer) clearTimeout(g.timer);
    g = null;
  }

  function onStart(ev) {
    const target = ev.target;
    if (ev.touches && ev.touches.length > 1) { if (g) reset(g.panel, true); return; }
    if (!target || !target.closest) return;
    if (target.closest(CONTROL_SELECTOR)) return;
    const surface = surfaceOf(target, surfaces);
    if (!surface) return;
    const t = ev.touches && ev.touches[0] ? ev.touches[0] : ev;
    const scroll = scrollParent(target, surface.el, win);
    g = {panel: surface.el, dismiss: surface.dismiss, scroll, startTop: scroll ? scroll.scrollTop : 0,
      y0: t.clientY, x0: t.clientX, y: t.clientY, x: t.clientX, t: Date.now(), velocity: 0, locked: false, timer: 0};
  }

  function onMove(ev) {
    if (!g) return;
    if (ev.touches && ev.touches.length > 1) { suppressClick = false; reset(g.panel, true); return; }
    const t = ev.touches && ev.touches[0] ? ev.touches[0] : ev;
    if (!t) return;
    const now = Date.now();
    const dt = Math.max(1, now - g.t);
    g.velocity = (t.clientY - g.y) / dt;
    g.y = t.clientY;
    g.x = t.clientX;
    g.t = now;
    if (!g.locked) {
      // A native scroll that already moved the body is the body's gesture, and so is an upward/horizontal one.
      if (g.scroll && g.scroll.scrollTop > g.startTop) return;
      if (!shouldLock({y0: g.y0, y: g.y, x0: g.x0, x: g.x, startTop: g.startTop})) return;
      g.locked = true;
      suppress();
      g.panel.style.transition = "none";
    }
    if (ev.cancelable) ev.preventDefault();
    const dy = Math.max(0, g.y - g.y0);
    g.panel.style.translate = "0 " + dy + "px";
  }

  function onEnd() {
    if (!g) return;
    const drag = g;
    g = null;
    if (!drag.locked) return;
    const verdict = swipeVerdict({y0: drag.y0, y: drag.y, x0: drag.x0, x: drag.x,
      scrollTop: drag.startTop, velocity: drag.velocity});
    const panel = drag.panel;
    if (verdict === "close") {
      if (reduce()) { panel.style.translate = ""; drag.dismiss(panel); return; }
      panel.style.transition = "translate " + SETTLE_MS + "ms ease-out";
      panel.style.translate = "0 100%";
      drag.timer = setTimeout(() => {
        panel.style.transition = "none";
        panel.style.translate = "";
        drag.dismiss(panel);
      }, SETTLE_MS);
      return;
    }
    reset(panel, true);
  }

  function onCancel() {
    if (!g) return;
    suppressClick = false;
    reset(g.panel, true);
  }

  function onClickCapture(ev) {
    if (!suppressClick) return;
    suppressClick = false;
    if (suppressTimer) { clearTimeout(suppressTimer); suppressTimer = 0; }
    ev.preventDefault();
    ev.stopPropagation();
  }

  const nonPassive = {passive: false};
  doc.addEventListener("touchstart", onStart, {passive: true});
  doc.addEventListener("touchmove", onMove, nonPassive);
  doc.addEventListener("touchend", onEnd, {passive: true});
  doc.addEventListener("touchcancel", onCancel, {passive: true});
  doc.addEventListener("click", onClickCapture, true);
  return function remove() {
    doc.removeEventListener("touchstart", onStart);
    doc.removeEventListener("touchmove", onMove);
    doc.removeEventListener("touchend", onEnd);
    doc.removeEventListener("touchcancel", onCancel);
    doc.removeEventListener("click", onClickCapture, true);
  };
}
