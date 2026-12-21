// The one sheet gesture (web/lib/sheetgesture.js): the pure decisions, the DOM wiring with real touch events, and
// the inventory that keeps every sheet on it. Node only: the DOM is the small fake below; the real touch behaviour
// is checked in the browser by scripts/app/web_checks/sheet_swipe.py and scripts/app/web_checks/sheet_shots.py.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync, readdirSync} from 'node:fs';

import {shouldLock, swipeVerdict, scrollParent, installSheetSwipe, INTENT_PX, CLOSE_PX, FLICK_MIN_PX}
  from '../../web/lib/sheetgesture.js';

const WEB = new URL('../../web/', import.meta.url);
const src = (rel) => readFileSync(new URL(rel, WEB), 'utf8');

// ---------------------------------------------------------------- the pure decisions

test('a downward drag at the top closes past the threshold or on a flick', () => {
  assert.equal(swipeVerdict({y0: 100, y: 100 + CLOSE_PX, scrollTop: 0, velocity: 0}), 'close');
  assert.equal(swipeVerdict({y0: 100, y: 100 + FLICK_MIN_PX, scrollTop: 0, velocity: 0.8}), 'close');
  assert.equal(swipeVerdict({y0: 100, y: 100 + CLOSE_PX - 1, scrollTop: 0, velocity: 0.1}), 'snap');
  assert.equal(swipeVerdict({y0: 100, y: 100 + FLICK_MIN_PX - 1, scrollTop: 0, velocity: 0.9}), 'snap',
    'a flick shorter than the minimum is still a snap');
});

test('scrolled content, horizontal and upward gestures are not ours', () => {
  assert.equal(swipeVerdict({y0: 100, y: 300, scrollTop: 40, velocity: 0}), 'scroll');
  assert.equal(swipeVerdict({y0: 100, y: 140, x0: 100, x: 200, scrollTop: 0, velocity: 0}), 'scroll');
  assert.equal(swipeVerdict({y0: 200, y: 120, scrollTop: 0, velocity: 0}), 'scroll');
  assert.equal(swipeVerdict({y0: 100, y: 100 + INTENT_PX - 1, scrollTop: 0, velocity: 9}), 'scroll');
});

test('a drag locks only after downward vertical intent at the top', () => {
  assert.equal(shouldLock({y0: 100, y: 100 + INTENT_PX, scrollTop: 0}), true);
  assert.equal(shouldLock({y0: 100, y: 100 + INTENT_PX - 1, scrollTop: 0}), false);
  assert.equal(shouldLock({y0: 100, y: 140, x0: 100, x: 180, scrollTop: 0}), false, 'horizontal wins');
  assert.equal(shouldLock({y0: 200, y: 160, scrollTop: 0}), false, 'upward scrolls');
  assert.equal(shouldLock({y0: 100, y: 200, startTop: 12}), false, 'a list already scrolled keeps its gesture');
  assert.equal(shouldLock({y0: 100, y: 200, startTop: 12, locked: true}), true);
});

test('the scroll container under the finger is the one captured', () => {
  const view = {getComputedStyle: (el) => ({overflowY: el.overflowY || "visible"})};
  const body = {overflowY: "auto", scrollHeight: 900, clientHeight: 400, parentElement: null, scrollTop: 120};
  const inner = {overflowY: "visible", scrollHeight: 50, clientHeight: 50, parentElement: body};
  const panel = {overflowY: "visible", scrollHeight: 500, clientHeight: 400, parentElement: null};
  body.parentElement = panel;
  assert.equal(scrollParent(inner, panel, view), body);
  // No inner scroller: the sheet itself, when it scrolls.
  const plain = {overflowY: "visible", scrollHeight: 50, clientHeight: 50, parentElement: panel};
  assert.equal(scrollParent(plain, panel, view), panel);
});

// ---------------------------------------------------------------- the DOM wiring

function el(over) {
  const node = Object.assign({
    parentElement: null, scrollTop: 0, scrollHeight: 0, clientHeight: 0, overflowY: "visible",
    style: {translate: ""}, control: false, surface: null, isConnected: true,
  }, over || {});
  node.closest = (sel) => {
    if (sel.includes("input")) return node.control ? node : null;   // CONTROL_SELECTOR
    return node.surface && sel === node.surface.selector ? node.surface.panel : null;
  };
  // an element's closest walks the surface adapter through its panel
  node.panelClosest = (sel) => (node.surface && sel === node.surface.selector ? node.surface.panel : null);
  return node;
}

function fakeDoc() {
  const listeners = new Map();
  return {
    defaultView: {getComputedStyle: (n) => ({overflowY: n.overflowY || "visible"})},
    addEventListener(type, fn, opts) {
      const capture = opts === true || !!(opts && opts.capture);
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push({fn, capture});
    },
    removeEventListener(type, fn) {
      listeners.set(type, (listeners.get(type) || []).filter((l) => l.fn !== fn));
    },
    fire(type, ev) {
      ev.preventDefault = ev.preventDefault || (() => { ev.defaultPrevented = true; });
      ev.stopPropagation = ev.stopPropagation || (() => { ev.stopped = true; });
      for (const l of listeners.get(type) || []) l.fn(ev);
      return ev;
    },
    count: () => [...listeners.values()].reduce((n, l) => n + l.length, 0),
  };
}

const touch = (y, x = 100) => ({touches: [{clientY: y, clientX: x}], cancelable: true});

function rig(opts = {}) {
  const doc = fakeDoc();
  const panel = el({scrollHeight: 1200, clientHeight: 700});
  const body = el({overflowY: "auto", scrollHeight: 1200, clientHeight: 500, parentElement: panel});
  const target = el({parentElement: body});
  const surface = {selector: "#s", panel};
  target.surface = surface;
  body.surface = surface;
  panel.surface = surface;
  const closed = [];
  const remove = installSheetSwipe(doc, Object.assign({
    surfaces: [{selector: "#s", dismiss: (p) => closed.push(p)}],
    reduceMotion: () => false,
  }, opts));
  return {doc, panel, body, target, closed, remove};
}

test('a touch drag from the body follows the finger and closes past the threshold', () => {
  const {doc, panel, target, closed} = rig({reduceMotion: () => true});
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(330), {target}));
  assert.equal(panel.style.translate, "0 30px");
  doc.fire("touchmove", Object.assign(touch(420), {target}));
  assert.equal(panel.style.translate, "0 120px");
  doc.fire("touchend", Object.assign(touch(420), {target, touches: []}));
  assert.equal(closed.length, 1, "the release closed the sheet");
  // ...and the click the browser sends after the drag is eaten once, never the next tap.
  const click = doc.fire("click", {target});
  assert.equal(click.defaultPrevented, true);
  const later = doc.fire("click", {target});
  assert.ok(!later.defaultPrevented);
});

test('a short drag snaps back; a scrolled body keeps its scroll', () => {
  const {doc, panel, body, target, closed} = rig();
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(312), {target}));
  doc.fire("touchend", Object.assign(touch(312), {target, touches: []}));
  assert.equal(closed.length, 0);
  assert.equal(panel.style.translate, "");
  assert.match(panel.style.transition, /translate/);

  body.scrollTop = 300;
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  const move = doc.fire("touchmove", Object.assign(touch(420), {target}));
  assert.equal(move.defaultPrevented, undefined, "native scrolling was left alone");
  doc.fire("touchend", Object.assign(touch(420), {target, touches: []}));
  assert.equal(closed.length, 0);
});

test('horizontal gestures and controls are never hijacked', () => {
  const {doc, panel, target, closed} = rig();
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(310, 220), {target}));
  doc.fire("touchend", Object.assign(touch(310, 220), {target, touches: []}));
  assert.equal(panel.style.translate, "");
  assert.equal(closed.length, 0);

  target.control = true;
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(500), {target}));
  assert.equal(panel.style.translate, "");
  doc.fire("touchend", Object.assign(touch(500), {target, touches: []}));
  assert.equal(closed.length, 0);
});

test('a second touch, a cancelled drag and reduced motion do what they say', () => {
  const {doc, panel, target, closed} = rig();
  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(330), {target}));
  doc.fire("touchstart", {touches: [{clientY: 400}, {clientY: 300}]});
  assert.equal(panel.style.translate, "", "a second touch restores the panel");
  assert.equal(closed.length, 0);

  doc.fire("touchstart", Object.assign(touch(300), {target}));
  doc.fire("touchmove", Object.assign(touch(480), {target}));
  doc.fire("touchcancel", {touches: []});
  assert.equal(closed.length, 0);
  assert.equal(panel.style.translate, "");

  const reduced = rig({reduceMotion: () => true});
  reduced.doc.fire("touchstart", Object.assign(touch(300), {target: reduced.target}));
  reduced.doc.fire("touchmove", Object.assign(touch(450), {target: reduced.target}));
  reduced.doc.fire("touchend", Object.assign(touch(450), {target: reduced.target, touches: []}));
  assert.equal(reduced.closed.length, 1, "reduced motion closes at once, without the settle animation");
});

test('the installer can be removed and leaves no listener behind', () => {
  const {doc, remove} = rig();
  assert.ok(doc.count() > 0);
  remove();
  assert.equal(doc.count(), 0);
});

// ---------------------------------------------------------------- the inventory

// Every surface with a grab bar and a way out, and the one module that owns the gesture. A copied swipe handler in
// a feature file would fight this one on the phone (two preventDefault owners), so it is a test failure.
const SURFACE_ADAPTERS = [
  "#sheet.pilesheet", "#logdrawer", "#decksheet", "#gamemenu", "#primersheet", "#licencesheet", "[data-close]",
];

test('app.js installs the shared gesture with one adapter per surface', () => {
  const app = src("app.js");
  assert.match(app, /installSheetSwipe\(document,/);
  assert.doesNotMatch(app, /addEventListener\("touchmove"/, "no second touchmove owner");
  assert.doesNotMatch(app, /SWIPE_SHEETS/, "the old header-band swipe is gone");
  for (const sel of SURFACE_ADAPTERS) {
    assert.ok(app.includes('selector: "' + sel + '"'), `missing adapter for ${sel}`);
  }
  // Required decisions and the terminal disconnect sheet are not in the list: their own buttons leave them.
  assert.ok(!app.includes('selector: "#sheet "') && !app.includes('selector: "#sheet,"'), "prompt sheet is not dismissible");
  assert.ok(!app.includes('selector: ".dsheet"'), "the disconnect sheet is not dismissible");
  assert.ok(!app.includes('selector: ".siding"'), "the siding step is not dismissible");
});

test('every rendered sheet goes through the shared module and the shared body/footer', () => {
  const files = [];
  const walk = (dir) => {
    for (const e of readdirSync(new URL(dir, WEB), {withFileTypes: true})) {
      if (e.name === "vendor") continue;
      if (e.isDirectory()) walk(dir + e.name + "/");
      else if (e.name.endsWith(".js")) files.push(dir + e.name);
    }
  };
  walk("");
  // The files that draw a sheet with a grab bar: each names data-close (the adapter) or is one of the three that own
  // their close action in app.js (pile, log, deck browser; they are listed above).
  const sheets = files.filter((f) => /class="grab"/.test(src(f)) || /class="[^"]*\bgrab\b/.test(src(f)));
  assert.ok(sheets.length >= 8, `only ${sheets.length} sheet renderers found`);
  for (const f of sheets) {
    const s = src(f);
    const owns = new Set(["app.js", "render/decks.js", "render/hand.js", "render/room.js", "features/storage/sheet.js", "features/storage/index.js"]);
    if (!owns.has(f)) assert.match(s, /data-close=/, `${f}: its sheet must name a data-close action`);
    // A sheet body and actions use the shared classes; the layout test below keeps them honest.
    assert.match(s, /sh-body|mbody|sbody|loglist/, `${f}: no scrolling body`);
  }
  // Every feature sheet file that we changed to a fixed head + scrolling body names both classes.
  for (const f of ["features/online/index.js", "features/ask/index.js", "features/ask/attach.js",
    "features/storage/sheet.js", "features/storage/index.js", "features/games/export.js", "render/room.js"]) {
    assert.match(src(f), /sh-body/, `${f}: no shared sheet body`);
  }
  for (const f of ["features/online/index.js", "features/storage/sheet.js", "features/games/export.js", "render/room.js"]) {
    assert.match(src(f), /sh-sticky|gx-foot/, `${f}: its actions are not a sticky footer`);
  }
});

test('every sheet close action is a close or a back, never a destructive confirmation', () => {
  // A swipe (and Escape, and Android back) runs the sheet's `data-close`; a dismissal must never delete, restore or
  // apply anything (Storage's sheet takes its prefix's close action, not its confirm one).
  const files = [];
  const walk = (dir) => {
    for (const e of readdirSync(new URL(dir, WEB), {withFileTypes: true})) {
      if (e.name === "vendor") continue;
      if (e.isDirectory()) walk(dir + e.name + "/");
      else if (e.name.endsWith(".js")) files.push(dir + e.name);
    }
  };
  walk("");
  const bad = /confirm|delete|remove|restore|apply|wipe|keep|save|join|ready|state|retry|again/i;
  let seen = 0;
  for (const f of files) {
    for (const m of src(f).matchAll(/data-close="([^"]+)"/g)) {
      seen += 1;
      assert.doesNotMatch(m[1], bad, `${f}: data-close="${m[1]}" is not a dismissal`);
    }
  }
  assert.ok(seen >= 12, `only ${seen} data-close actions found`);
  // Storage builds its data-close from the flow's prefix: only the close/ageclose actions, never confirm/delete.
  const storage = src("features/storage/sheet.js");
  const closes = [...storage.matchAll(/data-close="' \+ action\(prefix, "([^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(closes.length >= 4, `only ${closes.length} computed storage close actions found`);
  for (const v of closes) {
    assert.doesNotMatch(v, bad, `storage: data-close="${v}" is not a dismissal`);
    assert.match(v, /^(close|ageclose)$/, `storage: data-close="${v}" is not one of its close actions`);
  }
});

test('the stylesheet gives every sheet a viewport-safe height and one scroll body', () => {
  const styles = src("styles.css");
  assert.match(styles, /\.sh-body\s*\{[^}]*overflow-y:\s*auto/);
  assert.match(styles, /\.sh-sticky\s*\{[^}]*position:\s*sticky/);
  assert.match(styles, /#sheet\s*\{[^}]*max-height:\s*min\([^}]*100dvh/);
  for (const f of ["features/ask/ask.css", "features/games/games.css", "features/storage/storage.css",
    "features/deckbuilder/deckbuilder.css"]) {
    assert.match(src(f), /100dvh/, `${f}: the sheet height ignores the visual viewport`);
  }
  // The shared .ak-btn is 40 px on the Ask tab; inside a sheet every action is a 44 px target.
  assert.match(src("features/ask/ask.css"), /\.ak-bsheet \.ak-btn\s*\{[^}]*min-height:\s*44px/);
});
