// Ask answers as Markdown. The parser is the pinned, offline browser ESM build of markdown-it 15.0.3
// (web/vendor/markdown-it/README.md): raw HTML is off, links are HTTP(S) only, images become their alt text and the
// `[[Name|label]]` card marks stay buttons. Everything the model writes is escaped by the renderer; card names and
// aliases never reach an attribute without esc().
import MarkdownIt from "../../vendor/markdown-it/markdown-it.esm.min.mjs";
import {esc} from "../../render/card.js";
import {t} from "../../lib/i18n.js";

export const MARKDOWN_IT_VERSION = "15.0.3";

// One policy for rendered links and the click delegate: an absolute http:// or https:// URL, and nothing else.
// Rejects relative and protocol-relative paths, mailto:/tel:/ftp:/file:/data:/blob:/javascript:/vbscript:, controls
// and embedded whitespace. Returns the normalized href, or null.
export function externalUrl(value) {
  if (typeof value !== "string") return null;
  const raw = value.trim();
  if (!raw || raw.length > 2048) return null;
  if (/\s|[\u0000-\u001f\u007f]/.test(raw)) return null;
  let url;
  try { url = new URL(raw); } catch (e) { return null; }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  if (!url.hostname) return null;
  return url.href;
}

const md = new MarkdownIt({html: false, breaks: true, linkify: true, typographer: false});
// The live-tournament prompt asks the model to cite URLs; linkify makes a bare https:// citation tappable. Keep fuzzy
// domain and e-mail guessing off: only an explicit scheme is a link.
if (md.linkify) md.linkify.set({fuzzyLink: false, fuzzyEmail: false});
md.validateLink = (url) => externalUrl(url) !== null;

// No remote image is ever emitted: alt text stays text. renderInlineAsText returns unescaped text, so escape it.
md.renderer.rules.image = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  return esc(self.renderInlineAsText(token.children || [], options, env));
};

// A second gate after validateLink (linkify and autolinks have their own paths): an invalid href renders as a span,
// never an anchor. Valid links carry rel/target for the browser fallback; the Ask click delegate opens them outside
// the WebView on Android.
md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  const href = externalUrl(token.attrGet("href"));
  env.akLinkStack = env.akLinkStack || [];
  if (!href) {
    env.akLinkStack.push("span");
    return '<span class="ak-link-blocked">';
  }
  token.attrSet("href", href);
  token.attrSet("target", "_blank");
  token.attrSet("rel", "noopener noreferrer");
  env.akLinkStack.push("a");
  return self.renderToken(tokens, idx, options);
};
md.renderer.rules.link_close = (tokens, idx, options, env) => {
  const tag = (env.akLinkStack && env.akLinkStack.pop()) || "span";
  return "</" + tag + ">";
};

// GFM tables become a locally scrollable, keyboard-focusable region with a stable key (morph preserves a sideways
// scroll position across a streaming re-render) and column headers. A hint follows the region, not the table.
md.renderer.rules.table_open = (tokens, idx, options, env) => {
  env.akTable = (env.akTable || 0) + 1;
  env.akTableCols = 0;
  return '<div class="ak-tablewrap" role="region" aria-label="' + t("askui.md.table") + '" tabindex="0" data-key="ak-table-' +
    env.akTable + '"><table>';
};
md.renderer.rules.table_close = (tokens, idx, options, env) => {
  // The mock's hint is only a true statement for a table wide enough to have more columns off screen.
  const hint = (env.akTableCols || 0) >= 3 ?
    '<p class="ak-table-hint">' + t("askui.md.table_hint") + ' <span aria-hidden="true">→</span></p>' : "";
  env.akTableCols = 0;
  return "</table></div>" + hint;
};
md.renderer.rules.th_open = (tokens, idx, options, env, self) => {
  env.akTableCols = (env.akTableCols || 0) + 1;
  tokens[idx].attrSet("scope", "col");
  return self.renderToken(tokens, idx, options);
};

// Fenced code: escaped source in a focusable horizontal scroller. No syntax highlighter.
function codeHTML(token, lang) {
  return '<pre class="ak-pre" tabindex="0" aria-label="' + t("askui.md.code") + '"><code' +
    (lang ? ' class="language-' + lang + '"' : "") + ">" + esc(token.content) + "</code></pre>";
}
md.renderer.rules.fence = (tokens, idx) => {
  const lang = String(tokens[idx].info || "").trim().split(/\s+/)[0].replace(/[^\w-]/g, "");
  return codeHTML(tokens[idx], lang);
};
md.renderer.rules.code_block = (tokens, idx) => codeHTML(tokens[idx], "");

// The Ask screen's own title is an h2, so an answer starts at h3: no second h1 and no competing h2.
md.core.ruler.push("ak_headings", (state) => {
  for (const token of state.tokens) {
    if ((token.type === "heading_open" || token.type === "heading_close") && /^h[1-6]$/.test(token.tag)) {
      token.tag = "h" + Math.min(6, Number(token.tag[1]) + 2);
    }
  }
});

const escapeRe = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// A text run with `[[Name|label]]` marks and known card names longest-first. The split runs on token text, never on
// rendered tags, so an existing attribute string can never be reprocessed. Marked-but-unknown names stay plain while
// an answer streams (the server has not resolved them yet) and become a dotted "which card?" button once saved.
function splitText(content, cards, live, Token, nameRe) {
  const markRe = /\[\[([^\]\n]{1,80})\]\]/;
  const re = new RegExp(markRe.source + (nameRe ? "|" + nameRe : ""), "g");
  const textToken = (text) => Object.assign(new Token("text", "", 0), {content: text});
  const cardToken = (label, meta) => Object.assign(new Token("ak_card", "", 0), {content: label, meta});
  const out = [];
  let last = 0;
  let match;
  while ((match = re.exec(content))) {
    if (match.index > last) out.push(textToken(content.slice(last, match.index)));
    if (match[1] != null) {
      const [name, alias] = match[1].split("|", 2).map((part) => part.trim());
      if (!name) {
        out.push(textToken(match[0]));
      } else {
        const code = cards.get(name);
        const label = alias || name;
        if (Number.isInteger(code) && code > 0) out.push(cardToken(label, {code}));
        else if (live) out.push(textToken(label));
        else out.push(cardToken(label, {name}));
      }
    } else {
      const code = cards.get(match[0]);
      if (Number.isInteger(code) && code > 0) out.push(cardToken(match[0], {code}));
      else out.push(textToken(match[0]));
    }
    last = match.index + match[0].length;
  }
  if (last < content.length) out.push(textToken(content.slice(last)));
  return out;
}

// Core pass after inline parsing: split text tokens into card tokens and keep a card button out of a link label (an
// interactive element inside an anchor is invalid and the tap would navigate). Code spans and fences are already
// separate tokens, so card names in them stay code.
md.core.ruler.push("ak_cards", (state) => {
  const cards = state.env.akCards instanceof Map ? state.env.akCards : new Map();
  const live = !!state.env.akLive;
  const names = [...cards.keys()].filter((name) => typeof name === "string" && name.length >= 4)
    .sort((a, b) => b.length - a.length);
  const nameRe = names.length ? names.map(escapeRe).join("|") : "";
  for (const block of state.tokens) {
    if (block.type !== "inline" || !Array.isArray(block.children)) continue;
    const out = [];
    let linkDepth = 0;
    for (const token of block.children) {
      if (token.type === "link_open") { linkDepth += 1; out.push(token); continue; }
      if (token.type === "link_close") { linkDepth = Math.max(0, linkDepth - 1); out.push(token); continue; }
      if (token.type !== "text" || !token.content) { out.push(token); continue; }
      for (const part of splitText(token.content, cards, live, state.Token, nameRe)) {
        if (linkDepth && part.type === "ak_card") {
          out.push(Object.assign(new state.Token("text", "", 0), {content: part.content}));
        } else out.push(part);
      }
    }
    block.children = out;
  }
});

md.renderer.rules.ak_card = (tokens, idx) => {
  const token = tokens[idx];
  const meta = token.meta || {};
  const label = esc(token.content);
  if (meta.name != null) {
    return '<button class="ak-card unres" data-act="ask:find" data-name="' + esc(meta.name) + '">' + label + "</button>";
  }
  if (!Number.isInteger(meta.code) || meta.code <= 0) return label;
  return '<button class="ak-card" data-act="ask:card" data-code="' + meta.code + '">' + label + "</button>";
};

// The model sometimes names cards as [[Name|alias]] inside a GFM table, where the alias pipe is a cell separator
// before inline parsing. Escape pipes inside marks outside fences and code spans; markdown-it turns `\|` back into `|`
// in the cell's text token, so the card rule sees the intact mark.
function protectMarkPipes(line) {
  let out = "";
  let i = 0;
  let ticks = 0;
  while (i < line.length) {
    const ch = line[i];
    if (ticks) {
      if (ch === "`") {
        let n = 0;
        while (line[i + n] === "`") n += 1;
        out += line.slice(i, i + n);
        i += n;
        if (n >= ticks) ticks = 0;
      } else { out += ch; i += 1; }
      continue;
    }
    if (ch === "`") {
      let n = 0;
      while (line[i + n] === "`") n += 1;
      out += line.slice(i, i + n);
      i += n;
      ticks = n;
      continue;
    }
    if (ch === "[" && line[i + 1] === "[") {
      const end = line.indexOf("]]", i + 2);
      if (end !== -1) {
        const body = line.slice(i + 2, end).replace(/(?<!\\)\|/g, "\\|");
        out += "[[" + body + "]]";
        i = end + 2;
        continue;
      }
    }
    out += ch;
    i += 1;
  }
  return out;
}

// Lines outside ```/~~~ fences only (a fence's bytes are the author's code, including any `[[` or `•`).
function mapLines(text, fn) {
  const lines = text.split("\n");
  let fence = null;
  for (let i = 0; i < lines.length; i += 1) {
    const m = /^ {0,3}(`{3,}|~{3,})/.exec(lines[i]);
    if (fence) {
      if (m && m[1][0] === fence.char && m[1].length >= fence.len) fence = null;
      continue;
    }
    if (m) {
      fence = {char: m[1][0], len: m[1].length};
      continue;
    }
    lines[i] = fn(lines[i]);
  }
  return lines.join("\n");
}

// The old renderer accepted "•" as a bullet; keep it, outside fences. markdown-it handles -/*/+ and 1./1) itself.
const protectBullets = (text) => mapLines(text, (line) => line.replace(/^(\s*)•\s+/, "$1- "));

export function mdHTML(text, cards, live) {
  const source = protectBullets(mapLines(String(text == null ? "" : text), protectMarkPipes));
  const env = {akCards: cards instanceof Map ? cards : new Map(), akLive: !!live, akLinkStack: [], akTable: 0};
  return md.render(source, env);
}

// Answer text without the [[ ]] marks (Copy). Other Markdown syntax stays as typed, as before.
export const plainText = (text) => String(text || "").replace(/\[\[([^\]]{1,80})\]\]/g, (_, marked) => {
  const [name, alias] = marked.split("|", 2).map((part) => part.trim());
  return alias || name;
});

// Exposed for the test that pins html:false (a later edit must not flip the security option silently).
export const markdown = md;
