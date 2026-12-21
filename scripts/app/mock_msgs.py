"""Rewrite web/mock/*.json into the Phase 0 wire shape (i18n schema §5.1).

For every English string the client draws, derive the `{msg, args}` the server would
emit (catalog `web/i18n/en/*.json`, representative args in `config/i18n/*_cases.tsv`),
set `text`/`label`/`sub`/`note` to the catalog rendering (rendered by `node` with
`web/lib/i18n.js`), and fill the typed fields the old English carried (zone args,
`position`, `pick`, `neg`, `mark` enum, `counts` enum keys).

Strings that have no key (engine text, card/deck names, mock-only status lines) stay
`text` only and are reported. The rewrite is surgical: JSON formatting, key order and
unrelated values are preserved, so the diff is the wording change and nothing else.

  uv run python scripts/app/mock_msgs.py            # rewrite
  uv run python scripts/app/mock_msgs.py --check    # exit 1 if a rerun would change a file
  uv run python scripts/app/mock_msgs.py --wording /tmp/p0-6-wording.txt

Exit codes: 0 ok, 1 --check found a change, 2 invalid input or a render failure.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOCK = ROOT / "web" / "mock"
I18N = ROOT / "web" / "lib" / "i18n.js"

# Files that are data, not frames: their `text` is card/deck content.
DATA_FILES = {"card-text.json", "deckbuilder.json", "deck-index.json"}

MARK_ALIAS = {
    "Good": "good",
    "Inaccuracy": "inaccuracy",
    "Mistake": "mistake",
    "Blunder": "blunder",
    "Missed response": "missed",
}
MARK_ENUM = set(MARK_ALIAS.values())
ZONE_SIDE = {"you": "you", "bot": "opp", "opp": "opp"}
POSITION = {
    "To Attack": "atk",
    "To Defense": "def",
    "To Face-down Attack": "fd_attack",
    "To Face-down Defense": "fd_defense",
}
POSITION_KEY = {
    "atk": "view.label.pos_attack",
    "def": "view.label.pos_defense",
    "fd_attack": "view.label.pos_fd_attack",
    "fd_defense": "view.label.pos_fd_defense",
}
SAY_KEY = {
    "summon": "view.say.summon",
    "spsummon": "view.say.spsummon",
    "repos": "view.say.repos",
    "mset": "view.say.mset",
    "sset": "view.say.sset",
    "activate": "view.say.activate",
    "attack": "view.say.attack",
    "to_battle": "view.say.to_battle",
    "to_main2": "view.say.to_main2",
    "end_turn": "view.say.end_turn",
    "pass": "view.say.pass",
    "effect_yes": "view.say.effect_yes",
    "effect_no": "view.say.effect_no",
    "choose": "view.say.choose",
    "select": "view.say.select",
    "unselect": "view.say.unselect",
    "finish": "view.say.finish",
    "cancel": "view.say.cancel",
    "place": "view.say.place",
    "position": "view.say.position_for",
    "declare_number": "view.say.declare_number",
    "declare_attribute": "view.say.declare_attribute",
    "declare_type": "view.say.declare_type",
    "declare_card": "view.say.declare_card",
    "sort": "view.say.order",
    "counter": "view.say.remove_counters",
    "rps": "view.say.rock_paper_scissors",
    "plays": "view.say.plays",
}
HIDDEN_KEY = {
    "activate": "view.hidden.activate",
    "select": "view.hidden.select",
    "unselect": "view.hidden.select",
    "summon": "view.hidden.summon",
    "spsummon": "view.hidden.spsummon",
    "mset": "view.hidden.mset",
    "sset": "view.hidden.sset",
    "repos": "view.hidden.repos",
    "position": "view.hidden.position",
    "effect_yes": "view.hidden.effect_yes",
    "effect_no": "view.hidden.effect_no",
    "option": "view.hidden.option",
    "attack": "view.hidden.attack",
    "place": "view.hidden.place",
}
CARD_KINDS: dict[int, str] = {}


def load_card_kinds():
    path = MOCK / "deckbuilder.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(c["code"]): c.get("kind") for c in data.get("cards", []) if isinstance(c.get("code"), int)}


NEEDS_CARD = {
    "summon", "spsummon", "repos", "mset", "sset", "activate", "attack", "effect_yes",
    "effect_no", "choose", "select", "unselect", "place", "position", "sort", "counter",
}


# ---------------------------------------------------------------- position-aware JSON

class Node:
    """A parsed JSON value with its raw [start, end) span and object/array children."""

    __slots__ = ("end", "entries", "items", "kind", "start", "value")

    def __init__(self, kind: str, start: int, end: int, value):
        self.kind = kind
        self.start = start
        self.end = end
        self.value = value
        self.entries: list[tuple[str, int, Node]] = []
        self.items: list[Node] = []

    @property
    def obj(self) -> dict:
        return self.value


class Parser:
    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def parse(self) -> Node:
        self.ws()
        node = self.value()
        self.ws()
        if self.i != len(self.text):
            raise ValueError(f"trailing data at {self.i}")
        return node

    def ws(self):
        while self.i < len(self.text) and self.text[self.i] in " \t\r\n":
            self.i += 1

    def value(self) -> Node:
        c = self.text[self.i]
        if c == "{":
            return self.object()
        if c == "[":
            return self.array()
        if c == '"':
            return self.string()
        for word, val in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(word, self.i):
                start = self.i
                self.i += len(word)
                return Node("literal", start, self.i, val)
        start = self.i
        m = re.match(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self.text[self.i:])
        if not m:
            raise ValueError(f"bad value at {self.i}: {self.text[self.i:self.i + 20]!r}")
        self.i += len(m.group(0))
        raw = self.text[start:self.i]
        num = float(raw) if any(ch in raw for ch in ".eE") else int(raw)
        return Node("number", start, self.i, num)

    def string(self) -> Node:
        start = self.i
        self.i += 1
        while self.i < len(self.text):
            c = self.text[self.i]
            if c == "\\":
                self.i += 2
                continue
            if c == '"':
                self.i += 1
                return Node("string", start, self.i, json.loads(self.text[start:self.i]))
            self.i += 1
        raise ValueError(f"unterminated string at {start}")

    def object(self) -> Node:
        start = self.i
        self.i += 1
        node = Node("object", start, 0, {})
        self.ws()
        if self.text[self.i] == "}":
            self.i += 1
            node.end = self.i
            return node
        while True:
            self.ws()
            key = self.string()
            self.ws()
            if self.text[self.i] != ":":
                raise ValueError(f"expected ':' at {self.i}")
            self.i += 1
            self.ws()
            val = self.value()
            node.entries.append((key.value, key.start, val))
            node.value[key.value] = val.value
            self.ws()
            if self.text[self.i] == ",":
                self.i += 1
                continue
            if self.text[self.i] == "}":
                self.i += 1
                node.end = self.i
                return node
            raise ValueError(f"expected ',' or '}}' at {self.i}")

    def array(self) -> Node:
        start = self.i
        self.i += 1
        node = Node("array", start, 0, [])
        self.ws()
        if self.text[self.i] == "]":
            self.i += 1
            node.end = self.i
            return node
        while True:
            self.ws()
            item = self.value()
            node.items.append(item)
            node.value.append(item.value)
            self.ws()
            if self.text[self.i] == ",":
                self.i += 1
                continue
            if self.text[self.i] == "]":
                self.i += 1
                node.end = self.i
                return node
            raise ValueError(f"expected ',' or ']' at {self.i}")


def entry_map(node: Node) -> dict[str, Node]:
    return {key: val for key, _, val in node.entries}


# ---------------------------------------------------------------- catalog rendering

class Renderer:
    """Batch-render `{msg,args,card}` with the client's own i18n runtime via node."""

    def __init__(self):
        self.requests: list[dict] = []
        self.cards: dict[str, str] = {}

    def add(self, msg: str, args: dict, card_name: str | None, code: int | None) -> int:
        card = {"code": code or 0, "name": card_name} if card_name else None
        self.requests.append({"msg": msg, "args": args, "card": card})
        if card_name and code:
            self.cards[str(code)] = card_name
        return len(self.requests) - 1

    def flush(self) -> list[str]:
        if not self.requests:
            return []
        program = f"""
import {{msgText, setCardNameResolver}} from {json.dumps(I18N.as_uri())};
import {{readFileSync}} from "node:fs";
const data = JSON.parse(readFileSync(0, "utf8"));
const names = data.cards || {{}};
setCardNameResolver((code) => names[String(code)] ?? (code ? "#" + code : ""));
const out = data.records.map((r) => msgText(r));
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", program],
            input=json.dumps({"cards": self.cards, "records": self.requests}),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(2)
        out = json.loads(proc.stdout)
        if len(out) != len(self.requests):
            raise SystemExit(2)
        self.requests = []
        return out


# ---------------------------------------------------------------- frame analysis

class Rewrite:
    """Surgical edits for one file: value replacements plus appended object fields."""

    def __init__(self, text: str):
        self.text = text
        self.replace: dict[tuple[int, int], str] = {}
        self.append: dict[int, tuple[Node, list[tuple[str, object]]]] = {}
        self.changes: list[tuple[str, str, str]] = []      # path, old, new
        self.unmatched: list[tuple[str, str, str]] = []    # path, text, reason

    def has(self, node: Node, key: str) -> bool:
        return key in entry_map(node)

    def set(self, node: Node, key: str, value):
        em = entry_map(node)
        if key in em:
            val = em[key]
            if val.value != value:
                self.replace[(val.start, val.end)] = json.dumps(value, ensure_ascii=False)
            return
        if node.start not in self.append:
            self.append[node.start] = (node, [])
        fields = self.append[node.start][1]
        for i, (k, _) in enumerate(fields):
            if k == key:
                fields[i] = (key, value)
                return
        fields.append((key, value))

    def note_change(self, path: str, old, new):
        if isinstance(old, str) and old != new:
            self.changes.append((path, old, new))

    def note_unmatched(self, path: str, text, reason: str):
        if isinstance(text, str) and text:
            self.unmatched.append((path, text, reason))

    def apply(self) -> str:
        edits: list[tuple[int, int, str]] = []
        for (start, end), value in self.replace.items():
            edits.append((start, end, value))
        for node, fields in self.append.values():
            if not fields:
                continue
            body = self.text[node.start:node.end]
            multiline = "\n" in body
            indent = ""
            if node.entries:
                first = node.entries[0][1]
                line = self.text.rfind("\n", node.start, first)
                if line != -1:
                    indent = self.text[line + 1:first]
            pos = node.entries[-1][2].end if node.entries else node.start + 1
            parts = []
            for key, value in fields:
                parts.append(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
            if multiline:
                ins = "".join(",\n" + indent + part for part in parts)
            else:
                ins = "".join(", " + part for part in parts)
            edits.append((pos, pos, ins))
        for start, end, ins in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
            self.text = self.text[:start] + ins + self.text[end:]
        return self.text


def card_info(obj: dict | None) -> tuple[int, str | None]:
    if not isinstance(obj, dict):
        return 0, None
    code = obj.get("code")
    code = code if isinstance(code, int) else 0
    name = obj.get("name")
    name = name if isinstance(name, str) and name else None
    return code, name


def collect_cards(value, into: dict[str, str]):
    if isinstance(value, dict):
        if "code" in value and "name" in value:
            code, name = card_info(value)
            if code and name:
                into[str(code)] = name
        for v in value.values():
            collect_cards(v, into)
    elif isinstance(value, list):
        for v in value:
            collect_cards(v, into)


def infer_actor(code: int, view: dict, log: list) -> str:
    for event in reversed(log or []):
        if isinstance(event, dict) and (event.get("card") or {}).get("code") == code:
            return "you" if event.get("actor") == "you" else "opponent"
    for side in ("you", "bot"):
        board = view.get(side) or {}
        for slot in ("hand", "mzone", "szone", "gy", "banished", "extra", "emz"):
            cards = board.get(slot)
            if isinstance(cards, dict):
                cards = [cards]
            for c in cards or []:
                if isinstance(c, dict) and c.get("code") == code:
                    return "you" if side == "you" else "opponent"
    return "opponent"


def zone_args(where: dict, label: str) -> dict | None:
    side = ZONE_SIDE.get(where.get("side"), "opp")
    zone = where.get("zone")
    if zone in ("mzone", "szone"):
        seq = where.get("seq")
        if not isinstance(seq, int):
            return None
        col = seq + 1 if side == "you" else 5 - seq
        return {"side": side, "zone": zone, "seq": seq, "col": col, "slot": None}
    if zone == "field":
        return {"side": side, "zone": "field", "seq": None, "col": None, "slot": None}
    if zone in ("emz", "pendulum"):
        m = re.search(r"\((left|right)\)", label or "")
        slot = m.group(1) if m else None
        if slot is None:
            return None
        return {"side": side, "zone": zone, "seq": None, "col": None, "slot": slot}
    return None


def option_message(o: dict, position: str | None, prompt_kind: str | None = None) -> tuple[str, dict] | None:
    """The `{msg, args}` the server's `label_english` would emit for this option."""
    verb = o.get("verb")
    code, name = card_info(o.get("card"))
    named = bool(name)
    effect = o.get("effect")
    index = o.get("index")
    where = o.get("where") or {}

    def card(key: str) -> tuple[str, dict]:
        return key, {"card": code}

    if verb == "normal" and named:
        return card("view.label.normal_summon")
    if verb == "special" and named:
        return card("view.label.special_summon")
    if verb == "set" and named:
        if CARD_KINDS.get(code) in ("spell", "trap"):
            return card("view.label.set_spell")
        return card("view.label.set_monster")
    if verb == "set_spell" and named:
        return card("view.label.set_spell")
    if verb == "activate" and named:
        if effect:
            return "view.label.activate_effect", {"card": code, "effect": effect}
        return card("view.label.activate")
    if verb == "attack" and named:
        return card("view.label.attack")
    if verb == "direct" and named:
        return card("view.label.direct_attack")
    if verb == "to_battle":
        return "view.label.to_battle", {}
    if verb == "to_main2":
        return "view.label.to_main2", {}
    if verb == "end_turn":
        return "view.label.end_turn", {}
    if verb == "pass":
        # A chain window's decline is the engine's PASS (kind 11); elsewhere it stays "Pass".
        if prompt_kind == "chain":
            return "view.label.dont_chain", {}
        return "view.label.pass", {}
    if verb == "yes":
        return card("view.label.yes_card") if named else ("view.label.yes", {})
    if verb == "no":
        if prompt_kind == "chain" and not named:
            return "view.label.dont_chain", {}
        return card("view.label.decline") if named else ("view.label.no", {})
    if verb == "finish":
        return "view.label.done", {}
    if verb == "cancel":
        return "view.label.cancel", {}
    if verb == "position":
        key = POSITION_KEY.get(position or "")
        return (key, {}) if key else None
    if verb == "place":
        args = zone_args(where, o.get("label") or "")
        return ("view.zone." + args["zone"], args) if args else None
    if verb == "select" and named:
        zone = where.get("zone")
        if zone and zone not in ("hand", "deck"):
            return "view.label.card_zone", {"card": code, "zone": zone}
        return None  # a card name alone is data
    if verb == "unselect":
        return card("view.label.unselect_card") if named else ("view.label.unselect", {})
    if verb == "repos" and named:
        return card("view.label.change_position")
    if verb == "option":
        if effect:
            return "view.label.option_effect", {"effect": effect}
        return "view.label.option", {"n": (index or 0) + 1}
    return None


def prompt_message(prompt: dict, view: dict, log: list) -> tuple[str, dict, dict] | None:
    """`{msg,args}` for a prompt plus extra typed fields (e.g. `pick`)."""
    kind = prompt.get("kind")
    card = prompt.get("card")
    code, name = card_info(card)
    if kind == "idle":
        return "view.prompt.idle", {"phase": view.get("phase", "main1")}, {}
    if kind == "battle":
        return "view.prompt.battle", {}, {}
    if kind == "chain":
        if not code:
            return "view.prompt.chain_plain", {}, {}
        who = infer_actor(code, view, log)
        said = {"msg": "view.say.activate", "args": {"card": code}}
        return "view.prompt.chain", {"who": who, "said": said}, {}
    if kind == "place":
        if name:
            return "view.prompt.place_card", {"card": code}, {}
        return "view.prompt.place", {}, {}
    if kind == "position":
        if name:
            return "view.prompt.position_card", {"card": code}, {}
        return "view.prompt.position", {}, {}
    if kind == "card":
        pick = prompt.get("pick") if isinstance(prompt.get("pick"), dict) else {
            "min": prompt.get("min", 0), "max": prompt.get("max", 0)}
        mn, mx = pick.get("min", 0), pick.get("max", 0)
        hint = None
        if prompt.get("msg") in ("view.prompt.card_pick_range", "view.prompt.card_pick_one"):
            base = (prompt.get("args") or {}).get("prompt") or {}
            hint = (base.get("args") or {}).get("text")
        elif prompt.get("msg") == "view.prompt.card_hint":
            hint = (prompt.get("args") or {}).get("text")
        if hint is None:
            hint = prompt.get("text") or ""
            hint = re.sub(r" \(pick [^)]*\)$", "", hint)
        base = ({"msg": "view.prompt.card_hint", "args": {"text": hint}} if hint
                else {"msg": "view.prompt.card", "args": {}})
        if mx > mn:
            return "view.prompt.card_pick_range", {"prompt": base, "min": mn, "max": mx}, {"pick": pick}
        if mn == 1 and mx == 1:
            return "view.prompt.card_pick_one", {"prompt": base}, {"pick": pick}
        return base["msg"], base["args"], {"pick": pick}
    if kind == "announce":
        return "view.prompt.announce_card", {}, {}
    if kind == "option":
        return "view.prompt.option", {}, {}
    if kind == "sort":
        return "view.prompt.sort", {}, {}
    return None


def event_message(event: dict) -> tuple[str, dict] | None:
    kind = event.get("kind")
    if not kind:
        return None
    code, name = card_info(event.get("card"))
    if not name:
        key = HIDDEN_KEY.get(kind)
        return (key, {}) if key else None
    key = SAY_KEY.get(kind)
    if not key:
        return None
    if kind in NEEDS_CARD or key == "view.say.plays":
        return key, {"card": code}
    return key, {}


def slot_message(label: str, card: dict | None, args: dict | None) -> tuple[str, dict] | None:
    if args and args.get("zone"):
        zone = args["zone"]
        return "view.zone." + zone, args
    code, name = card_info(card)
    named = bool(name)
    if label == "Pass":
        return "view.label.pass", {}
    if label == "Done":
        return "view.label.done", {}
    if label == "Cancel":
        return "view.label.cancel", {}
    if label.startswith("Activate ") and named:
        return "view.label.activate", {"card": code}
    if label.startswith("Normal Summon ") and named:
        return "view.label.normal_summon", {"card": code}
    if label.startswith("Special Summon ") and named:
        return "view.label.special_summon", {"card": code}
    if label.startswith("Attack with ") and named:
        return "view.label.attack", {"card": code}
    if label.startswith("Direct attack with ") and named:
        return "view.label.direct_attack", {"card": code}
    m = re.match(r"Place in zone (\d+)$", label)
    if m:
        col = int(m.group(1))
        return "view.zone.mzone", {"side": "you", "zone": "mzone", "seq": col - 1, "col": col, "slot": None}
    if label.startswith("Set ") and named:
        return "view.label.set_monster", {"card": code}
    return None


def mark_map(value: str) -> str:
    return MARK_ALIAS.get(value, value)


def moment_message(text: str, name_codes: dict[str, int]) -> tuple[str, dict] | None:
    if text.startswith("Bot attacked with "):
        name = text[len("Bot attacked with "):]
        return "view.stats.bot_attack", {"card": name_codes.get(name, 0)}
    if text.startswith("Your ") and text.endswith(" attacked"):
        name = text[len("Your "):-len(" attacked")]
        return "view.stats.your_attack", {"card": name_codes.get(name, 0)}
    if text.startswith("Your ") and text.endswith(" was negated"):
        name = text[len("Your "):-len(" was negated")]
        return "view.stats.negated_you", {"card": name_codes.get(name, 0)}
    if text.startswith("Bot's ") and text.endswith(" was negated"):
        name = text[len("Bot's "):-len(" was negated")]
        return "view.stats.negated_bot", {"card": name_codes.get(name, 0)}
    if text.endswith(" was negated"):
        name = text[:-len(" was negated")]
        return "view.stats.negated", {"card": name_codes.get(name, 0)}
    return None


def sub_message(text: str, name_codes: dict[str, int]) -> tuple[str, dict] | None:
    m = re.match(r"(\d+) damage$", text or "")
    if m:
        return "view.stats.damage_sub", {"n": int(m.group(1))}
    m = re.match(r"by (.+)$", text or "")
    if m:
        return "view.stats.by", {"card": name_codes.get(m.group(1), 0)}
    if text == "effect negated":
        return "view.stats.negated_effect", {}
    if text == "activation negated":
        return "view.stats.negated_activation", {}
    return None


def split_join(text: str) -> tuple[str, str] | None:
    parts = (text or "").split(" · ")
    if len(parts) == 2 and parts[1].startswith("you were ") and parts[1].endswith("%"):
        m = re.match(r"you were (\d+)%, then (\d+)%$", parts[1])
        if m:
            return parts[0], m.groups()
    return None


# ---------------------------------------------------------------- per-file rewrite

def rewrite_file(name: str, text: str, renderer: Renderer) -> tuple[str, list, list]:
    out = Rewrite(text)
    data = Parser(text).parse()
    root = data.value
    if name in DATA_FILES:
        return text, [], [("whole file", "data (card/deck content)", "no frame strings")]
    if not isinstance(root, dict):
        return text, [], [("whole file", "not a frame object", "no frame strings")]

    cards: dict[str, str] = {}
    collect_cards(root, cards)
    renderer.cards.update(cards)
    name_codes = {v: int(k) for k, v in cards.items()}

    pending: list[tuple[int, Node, str, str]] = []

    def emit(node: Node, msg: str, args: dict, text_key: str, card_name: str | None,
             code: int | None, path: str):
        out.set(node, "msg", msg)
        out.set(node, "args", args)
        pending.append((renderer.add(msg, args, card_name, code), node, text_key, path))

    # --- prompt
    prompt = root.get("prompt")
    pnode = child(data, "prompt")
    if isinstance(prompt, dict) and pnode is not None:
        got = prompt_message(prompt, root.get("view") or {}, root.get("log") or [])
        if got:
            msg, args, extra = got
            code, cname = card_info(prompt.get("card"))
            emit(pnode, msg, args, "text", cname, code, "prompt.text")
            for key, value in extra.items():
                out.set(pnode, key, value)
        else:
            out.note_unmatched("prompt.text", prompt.get("text"), "no key")
        opt_nodes = array_entries(pnode, "options")
        for i, opt in enumerate(prompt.get("options") or []):
            if i >= len(opt_nodes) or not isinstance(opt, dict):
                continue
            onode = opt_nodes[i]
            pos = opt.get("position")
            if pos is None and opt.get("verb") == "position":
                old = opt.get("label") or ""
                for prefix, token in POSITION.items():
                    if old.startswith(prefix):
                        pos = token
                        break
            if pos:
                out.set(onode, "position", pos)
            got = option_message(opt, pos, prompt.get("kind"))
            if got:
                msg, args = got
                code, cname = card_info(opt.get("card"))
                emit(onode, msg, args, "label", cname, code, f"prompt.options[{i}].label")
            elif opt.get("verb") not in ("select",):
                out.note_unmatched(f"prompt.options[{i}].label", opt.get("label"), "no key")

    # --- log
    log_nodes = array_entries(data, "log")
    for i, event in enumerate(root.get("log") or []):
        if i >= len(log_nodes) or not isinstance(event, dict):
            break
        enode = log_nodes[i]
        # typed negation
        neg = event.get("neg")
        if isinstance(neg, str):
            m = re.match(r"by (.+)$", neg)
            if m:
                code = name_codes.get(m.group(1), 0)
                out.set(enode, "neg", {"kind": "by", "card": {"code": code, "name": m.group(1)}})
        got = event_message(event)
        if got:
            msg, args = got
            code, cname = card_info(event.get("card"))
            emit(enode, msg, args, "text", cname, code, f"log[{i}].text")
        else:
            out.note_unmatched(f"log[{i}].text", event.get("text"),
                               "mock/system line (no server key)")

    # --- stats moments
    stats = root.get("stats")
    snode = child(data, "stats")
    if isinstance(stats, dict) and snode is not None:
        # Chart ticks: "T3" -> view.stats.chart_turn {n}, "now" -> view.stats.chart_now (server shape).
        labels = stats.get("chart_labels")
        if isinstance(labels, list) and any(isinstance(l, str) for l in labels):
            shaped = []
            for l in labels:
                m = re.fullmatch(r"T(\d+)", l) if isinstance(l, str) else None
                if m:
                    shaped.append({"text": l, "msg": "view.stats.chart_turn", "args": {"n": int(m.group(1))}})
                elif l == "now":
                    shaped.append({"text": l, "msg": "view.stats.chart_now", "args": {}})
                else:
                    shaped.append(l)
            out.set(snode, "chart_labels", shaped)
        m_nodes = array_entries(snode, "moments")
        for i, moment in enumerate(stats.get("moments") or []):
            if i >= len(m_nodes) or not isinstance(moment, dict):
                break
            mnode = m_nodes[i]
            if moment.get("msg"):
                msg, args = moment["msg"], moment.get("args") or {}
            else:
                got = moment_message(moment.get("text") or "", name_codes)
                msg, args = got if got else (None, None)
            if msg:
                out.set(mnode, "msg", msg)
                out.set(mnode, "args", args)
                pending.append((renderer.add(msg, args, None, None), mnode, "text",
                                f"stats.moments[{i}].text"))
            else:
                out.note_unmatched(f"stats.moments[{i}].text", moment.get("text"), "no key")
            sub = moment.get("sub") or ""
            if moment.get("sub_msg"):
                smsg, sargs = moment["sub_msg"], moment.get("sub_args") or {}
            else:
                joined = split_join(sub)
                if joined:
                    base, (a, b) = joined
                    bmsg = sub_message(base, name_codes)
                    bpart = {"msg": bmsg[0], "args": bmsg[1]} if bmsg else base
                    smsg = "view.stats.join"
                    sargs = {"a": bpart,
                             "b": {"msg": "view.stats.winchance_span",
                                   "args": {"a": int(a), "b": int(b)}}}
                else:
                    bmsg = sub_message(sub, name_codes)
                    smsg, sargs = bmsg if bmsg else (None, None)
            if smsg:
                out.set(mnode, "sub_msg", smsg)
                out.set(mnode, "sub_args", sargs)
                pending.append((renderer.add(smsg, sargs, None, None), mnode, "sub",
                                f"stats.moments[{i}].sub"))
            elif sub:
                out.note_unmatched(f"stats.moments[{i}].sub", sub, "no key")

    # --- model rows (server attaches msg beside the label string)
    models = root.get("models")
    if isinstance(models, list):
        mod_nodes = array_entries(data, "models")
        for i, model in enumerate(models):
            if i >= len(mod_nodes) or not isinstance(model, dict):
                continue
            if model.get("label") == "Base model":
                out.set(mod_nodes[i], "msg", "server.model.base")
                out.set(mod_nodes[i], "args", {})
                pending.append((renderer.add("server.model.base", {}, None, None), mod_nodes[i],
                                "label", f"models[{i}].label"))
            elif not model.get("msg"):
                out.note_unmatched(f"models[{i}].label", model.get("label"),
                                   "Python-only model label (no server key)")

    # --- review and review_frame
    def rewrite_entry(entry_node: Node, entry: dict, path: str):
        if not isinstance(entry, dict):
            return
        out.set(entry_node, "mark", mark_map(entry.get("mark", "good")))
        for slot_name in ("your", "agent"):
            slot = entry.get(slot_name)
            snode = child(entry_node, slot_name)
            if isinstance(slot, dict) and snode is not None:
                if slot.get("msg") and isinstance(slot.get("args"), dict):
                    out.set(snode, "msg", slot["msg"])
                    out.set(snode, "args", slot["args"])
                    code, cname = card_info(slot.get("card"))
                    emit(snode, slot["msg"], slot["args"], "label", cname, code,
                         f"{path}.{slot_name}.label")
                    continue
                code, cname = card_info(slot.get("card"))
                got = slot_message(slot.get("label") or "", slot.get("card"), slot.get("args"))
                if got:
                    out.set(snode, "msg", got[0])
                    out.set(snode, "args", got[1])
                    emit(snode, got[0], got[1], "label", cname, code, f"{path}.{slot_name}.label")
                else:
                    out.note_unmatched(f"{path}.{slot_name}.label", slot.get("label"), "no key")
        note = entry.get("note") or ""
        if entry.get("note_msg"):
            out.set(entry_node, "note_msg", entry["note_msg"])
            out.set(entry_node, "note_args", entry.get("note_args") or {})
            pending.append((renderer.add(entry["note_msg"], entry.get("note_args") or {}, None, None),
                            entry_node, "note", f"{path}.note"))
        elif note:
            agent = entry.get("agent") or {}
            acode, aname = card_info(agent.get("card"))
            if agent.get("msg"):
                got = (agent["msg"], agent.get("args") or {})
            else:
                got = slot_message(agent.get("label") or "", agent.get("card"), agent.get("args"))
            if got and entry.get("missed_response"):
                msg = "server.review.missed_note"
                args = {"agent": {"msg": got[0], "args": got[1]}, "pp": entry.get("win_pts_lost")}
                out.set(entry_node, "note_msg", msg)
                out.set(entry_node, "note_args", args)
                pending.append((renderer.add(msg, args, aname, acode), entry_node, "note",
                                f"{path}.note"))
            else:
                out.note_unmatched(f"{path}.note", note, "no key")
        else:
            out.set(entry_node, "note_msg", "")
            out.set(entry_node, "note_args", {})

    if root.get("t") == "review":
        out.set(data, "format", 4)
        counts = root.get("counts")
        cnode = child(data, "counts")
        if isinstance(counts, dict) and cnode is not None:
            mapped = {mark_map(key): value for key, value in counts.items()}
            if cnode.value != mapped:
                out.replace[(cnode.start, cnode.end)] = json.dumps(mapped, ensure_ascii=False)
        dec_nodes = array_entries(data, "decisions")
        for i, entry in enumerate(root.get("decisions") or []):
            if i < len(dec_nodes):
                rewrite_entry(dec_nodes[i], entry, f"decisions[{i}]")
    elif root.get("t") == "review_frame":
        enode = child(data, "entry")
        if isinstance(root.get("entry"), dict) and enode is not None:
            rewrite_entry(enode, root["entry"], "entry")
        opt_nodes = array_entries(data, "options")
        for i, opt in enumerate(root.get("options") or []):
            if i >= len(opt_nodes) or not isinstance(opt, dict):
                continue
            got = option_message(opt, opt.get("position"))
            if got:
                code, cname = card_info(opt.get("card"))
                emit(opt_nodes[i], got[0], got[1], "label", cname, code, f"options[{i}].label")
            else:
                out.note_unmatched(f"options[{i}].label", opt.get("label"), "no key")

    packs = root.get("packs")
    if isinstance(packs, dict) and isinstance(packs.get("message"), str):
        out.note_unmatched("packs.message", packs["message"], "no key")

    rendered = renderer.flush()
    for idx, node, text_key, path in pending:
        if idx >= len(rendered):
            continue
        value = rendered[idx]
        em = entry_map(node)
        old = em[text_key].value if text_key in em else None
        out.note_change(path, old, value)
        out.set(node, text_key, value)

    return out.apply(), out.changes, out.unmatched


# ---------------------------------------------------------------- node lookup helpers

def child(node: Node, key: str) -> Node | None:
    if node is None or node.kind != "object":
        return None
    for k, _, val in node.entries:
        if k == key:
            return val
    return None


def array_entries(node: Node | None, key: str) -> list[Node]:
    val = child(node, key)
    return val.items if val is not None and val.kind == "array" else []


# ---------------------------------------------------------------- card-text map

def card_text_text(names: dict[str, str]) -> str:
    """Add a name for every passcode a mock draws, so nested args resolve in mock mode (§5.4)."""
    path = MOCK / "card-text.json"
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    missing = {code: name for code, name in names.items() if code not in data}
    if not missing:
        return text
    for code in sorted(missing, key=int):
        data[code] = {"name": missing[code]}
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if a rerun would change a file")
    ap.add_argument("--wording", type=Path, help="write the changed/unmatched list here")
    ap.add_argument("files", nargs="*", help="mock JSON files (default: every web/mock/*.json)")
    args = ap.parse_args()

    global CARD_KINDS
    CARD_KINDS = load_card_kinds()
    files = [Path(f) for f in args.files] or sorted(MOCK.glob("*.json"))
    changes_all = []
    unmatched_all = []
    dirty = []
    outputs = []
    names: dict[str, str] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        try:
            Parser(text).parse()
        except ValueError as exc:
            print(f"{path.name}: invalid JSON: {exc}", file=sys.stderr)
            return 2
        renderer = Renderer()
        new_text, changes, unmatched = rewrite_file(path.name, text, renderer)
        names.update(renderer.cards)
        outputs.append((path, new_text))
        if new_text != text:
            dirty.append(path)
        changes_all.extend((path.name, *c) for c in changes)
        unmatched_all.extend((path.name, *u) for u in unmatched)

    card_text = MOCK / "card-text.json"
    if names and any(p.resolve() == card_text.resolve() for p in files):
        updated = card_text_text(names)
        outputs = [(p, updated if p.resolve() == card_text.resolve() else new) for p, new in outputs]

    missing = [str(p) for p, new in outputs if new != p.read_text(encoding="utf-8")] if args.check else []
    if args.check:
        if missing:
            print("mock_msgs: a rerun would change: " + ", ".join(Path(p).name for p in missing), file=sys.stderr)
            return 1
        print(f"mock_msgs: {len(outputs)} files checked, up to date")
        return 0

    for path, new_text in outputs:
        if new_text != path.read_text(encoding="utf-8"):
            path.write_text(new_text, encoding="utf-8")

    if args.wording:
        lines = [f"# changed English ({len(changes_all)})", "# file\tpath\told -> new"]
        for name, path, old, new in changes_all:
            lines.append(f"{name}\t{path}\t{old!r} -> {new!r}")
        lines.append("")
        lines.append(f"# unmatched / left text-only ({len(unmatched_all)})")
        lines.append("# file\tpath\ttext\treason")
        for name, path, text, reason in unmatched_all:
            lines.append(f"{name}\t{path}\t{text!r}\t{reason}")
        args.wording.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"mock_msgs: {len(outputs)} files, {len(dirty)} changed, "
          f"{len(changes_all)} wording changes, {len(unmatched_all)} unmatched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
