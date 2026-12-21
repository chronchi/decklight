// The play screen as a replay player (docs/plans/export.md): the app itself in an iframe (index.html?replay=embed, the
// same app.js, CSS and card sizing as a duel), fed `games:watch` frames. Watch shows it full screen; exports and the
// chat's stills snapshot it: the document is copied into an SVG image (all its CSS, the card sizes app.js set on
// <html>, every image inlined as a data URL) and drawn on a canvas.

import {cardArtOn} from "../render/card.js";
import {t} from "./i18n.js";

// The frames of a `games:watch` reply. A saved duel is either a full record's replay or a seat record's folded stream
// (an online room game), and both come as the play screen's `state` frames: the player only ever sees this list, so
// nothing here (or in Watch) asks how the record was saved.
export function framesOf(result) {
  return Array.isArray(result) ? result : (result && result.frames) || [];
}

const XHTML = "http://www.w3.org/1999/xhtml";
const art = new Map();   // url -> data URL ("" when it failed: the card shows without its art)

// A fetch that hangs (a stalled connection) must not stall the picture: after ART_MS the card shows without its art,
// and only art that arrived is kept (2026-11-16: the chat's boards stayed on "Drawing the board…" for good).
const ART_MS = 8000;
async function dataUrl(url) {
  if (art.has(url)) return art.get(url);
  let v = "";
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ART_MS);
  try {
    const r = await fetch(url, {signal: ctl.signal});
    if (r.ok) {
      const b = await r.blob();
      v = await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.onerror = () => res(""); fr.readAsDataURL(b); });
    }
  } catch (e) { /* no art */ } finally { clearTimeout(timer); }
  if (v) art.set(url, v);
  return v;
}

// Every url(...) in a CSS or markup string as a data URL (an SVG image loads nothing from outside).
async function inlineUrls(text, base) {
  const urls = new Map();
  for (const m of text.matchAll(/url\((&quot;|"|')?(.*?)\1\)/g)) {
    const u = m[2].replace(/&amp;/g, "&");
    if (!u.startsWith("data:")) urls.set(m[0], new URL(u, base).href);
  }
  // All at once: each waits at most ART_MS, so a picture waits ART_MS at most, not ART_MS per image.
  const got = await Promise.all([...urls.values()].map(dataUrl));
  // FileReader returns base64 data URLs, which need no quotes in raw CSS or serialized XHTML.
  [...urls.keys()].forEach((whole, k) => { text = text.split(whole).join(got[k] ? "url(" + got[k] + ")" : "none"); });
  return text;
}

export class Player {
  // host: the element the iframe goes in; o.width/o.height: its CSS size (a fixed size for exports and stills, so a
  // file looks the same on every phone); o.hidden: off screen (exports, stills).
  constructor(host, o) {
    o = o || {};
    const f = document.createElement("iframe");
    const token = new URLSearchParams(location.search).get("t");
    // The replay is a second document (index.html?replay=embed) with no lobby/state frames, so it cannot learn the
    // main document's art choice. Carry it explicitly (user 2026-12-09, bug 4: main showed art, replays did not).
    f.src = "index.html?replay=embed&cardart=" + (cardArtOn() ? "1" : "0") + (token ? "&t=" + encodeURIComponent(token) : "");
    f.title = o.title || t("render.player.title");
    f.setAttribute("tabindex", "-1");   // the board only shows; the page around it has the controls
    if (o.hidden) f.setAttribute("aria-hidden", "true");
    f.className = "player" + (o.hidden ? " player-off" : "");
    if (o.width) f.style.width = o.width + "px";
    if (o.height) f.style.height = o.height + "px";
    host.appendChild(f);
    this.frame = f;
    this.css = null;
    this.ready = new Promise((res, rej) => {
      const t0 = Date.now();
      const tick = () => {
        let w = null;
        try { w = f.contentWindow; } catch (e) { /* not loaded */ }
        if (w && w.playerReady) { res(w); return; }
        if (Date.now() - t0 > 20000) { rej(new Error(t("render.player.err_start"))); return; }
        setTimeout(tick, 50);
      };
      tick();
    });
  }
  async load(frames, o) {
    const w = await this.ready;
    w.loadFrames(frames, o || {});
    this.n = frames.length;
  }
  // i: the frame; o: {cues: false} shows the board at once, {cue: k, t: 0..1} freezes cue scene k (see app.js).
  async speed(s) { const w = await this.ready; w.setSpeed(s); }
  async show(i, o) { const w = await this.ready; await w.showFrame(i, o || {cues: false}); }
  async plan(i) { const w = await this.ready; return w.cuePlan(i) || []; }
  destroy() { this.frame.remove(); }

  // The app's style sheets, read once; #cue-hide (the cards a cue scene lifted off the board) changes during a scene,
  // so each picture reads it again (hide()).
  async styles(doc) {
    if (this.css != null) return this.css;
    // :root is the SVG inside an image: the app's tokens go on its <html> instead.
    const html = (v) => v.replace(/:root\b/g, "html");
    this.rules = [];   // [selector (null: an at-rule, always kept), text]
    for (const sh of doc.styleSheets) {
      if (sh.ownerNode && sh.ownerNode.id === "cue-hide") continue;
      try {
        for (const r of sh.cssRules) this.rules.push([r.selectorText ? html(r.selectorText).replace(/::?(before|after|placeholder|marker|selection|backdrop|first-line|first-letter)\b/g, "") : null, html(r.cssText)]);
      } catch (e) { /* another origin's sheet */ }
    }
    this.css = await inlineUrls(this.rules.map((r) => r[1]).join("\n"), doc.baseURI);
    this.cssFor = new Map();
    return this.css;
  }
  // Only the rules that match something in `root` (a small copy, such as the cue layer alone): the picture's cost
  // grows with its CSS. Cached by the copy's tags, ids and classes.
  async stylesFor(doc, root) {
    await this.styles(doc);
    const names = new Set();
    for (const el of root.querySelectorAll("*")) {
      names.add(el.localName);
      if (el.id) names.add("#" + el.id);
      for (const k of el.classList) names.add("." + k);
    }
    const key = [...names].sort().join(" ");
    if (!this.cssFor.has(key)) {
      const keep = this.rules.filter(([sel]) => {
        if (!sel) return true;
        try { return !!root.querySelector(sel.replace(/:(hover|focus|focus-visible|focus-within|active|visited)\b/g, "")) || /^\s*(html|body)\b/.test(sel); } catch (e) { return true; }
      });
      if (this.cssFor.size > 50) this.cssFor.clear();
      this.cssFor.set(key, await inlineUrls(keep.map((r) => r[1]).join("\n"), doc.baseURI));
    }
    return this.cssFor.get(key);
  }
  hide(doc) {
    const el = doc.getElementById("cue-hide");
    return el ? el.textContent : "";
  }

  // A copy of the player's document for a picture: no scripts or style elements (the CSS goes in whole), its size fixed.
  copy(doc, W, H) {
    const root = doc.documentElement.cloneNode(true);
    for (const el of root.querySelectorAll("script, link, style, meta, title, iframe, noscript")) el.remove();
    root.setAttribute("style", (root.getAttribute("style") || "") + ";width:" + W + "px;height:" + H + "px;overflow:hidden");
    return root;
  }

  // `root` drawn on a new canvas `scale` times the player's size, over `bg` (null: transparent).
  async picture(w, root, css, scale, bg) {
    const doc = w.document;
    const W = w.innerWidth, H = w.innerHeight;
    const ims = [...root.querySelectorAll("img[src]")];
    const got = await Promise.all(ims.map((im) => dataUrl(new URL(im.getAttribute("src"), doc.baseURI).href)));
    ims.forEach((im, k) => { if (got[k]) im.setAttribute("src", got[k]); else im.removeAttribute("src"); });
    const head = root.querySelector("head") || root.insertBefore(doc.createElementNS(XHTML, "head"), root.firstChild);
    const st = doc.createElementNS(XHTML, "style");
    st.textContent = css;
    head.appendChild(st);
    let xml = new XMLSerializer().serializeToString(root);
    xml = await inlineUrls(xml, doc.baseURI);
    const cw = Math.round(W * scale), ch = Math.round(H * scale);
    // The image is the player's CSS size (its media queries see that width, not the file's) and the canvas scales it:
    // an SVG image is drawn as vectors at the canvas size.
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + W + '" height="' + H + '"><foreignObject x="0" y="0" width="' + W + '" height="' + H + '">' + xml + "</foreignObject></svg>";
    const img = new Image();
    // A data URL: a blob: URL with a foreignObject taints the canvas (toBlob and VideoFrame refuse it).
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    await img.decode();
    const c = document.createElement("canvas");
    c.width = cw; c.height = ch;
    const g = c.getContext("2d");
    if (bg) {
      g.fillStyle = bg;
      g.fillRect(0, 0, cw, ch);
    }
    g.drawImage(img, 0, 0, cw, ch);
    return c;
  }

  // The screen as it is now: a canvas `scale` times its CSS size.
  async snap(scale) {
    const w = await this.ready;
    const doc = w.document;
    const css = (await this.styles(doc)) + "\n" + this.hide(doc);
    return this.picture(w, this.copy(doc, w.innerWidth, w.innerHeight), css, scale, getComputedStyle(doc.body).backgroundColor || "#141310");
  }

  // The same picture for a video frame. In a cue scene only the narration layer (#ov-cues, above the board) moves, so
  // the screen under it is drawn again only when its markup changes and the layer alone is drawn over it each frame.
  async shot(scale) {
    const w = await this.ready;
    const doc = w.document;
    const W = w.innerWidth, H = w.innerHeight;
    const css = await this.styles(doc);
    const hide = this.hide(doc);
    const under = this.copy(doc, W, H);
    const cues = under.querySelector("#ov-cues");
    if (!cues) return this.snap(scale);
    cues.textContent = "";
    const key = scale + "|" + hide + "|" + new XMLSerializer().serializeToString(under);
    if (!this.under || this.under.key !== key) {
      this.under = {key, c: await this.picture(w, under, css + "\n" + hide, scale, getComputedStyle(doc.body).backgroundColor || "#141310")};
    }
    const live = doc.getElementById("ov-cues");
    const c = document.createElement("canvas");
    c.width = this.under.c.width; c.height = this.under.c.height;
    const g = c.getContext("2d");
    g.drawImage(this.under.c, 0, 0);
    // An empty layer (no scene, nothing dimmed) adds nothing.
    if (live && live.querySelector(".cue-stage").childElementCount + live.querySelectorAll(".on").length === 0 &&
        !(Number(w.getComputedStyle(live.querySelector(".cue-dim")).opacity) > 0)) return c;
    // The layer alone: every other branch of the document goes, and nothing paints a background.
    const top = this.copy(doc, W, H);
    let node = top.querySelector("#ov-cues");
    while (node && node.parentNode && node !== top) {
      for (const sib of [...node.parentNode.children]) if (sib !== node && sib.localName !== "head") sib.remove();
      node = node.parentNode;
    }
    const clear = "\nhtml, body, #layer { background: transparent !important; } html::before, html::after, body::before, body::after { display: none !important; }";
    g.drawImage(await this.picture(w, top, (await this.stylesFor(doc, top)) + clear, scale, null), 0, 0);
    return c;
  }
}
