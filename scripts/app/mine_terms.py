"""Mine the official pt-BR rendering of every English game term from aligned card texts.

Plan `docs/plans/i18n.md` §7 and Revision 1 "M9": one term list for translators (DeepSeek drafts the pt-BR
catalogs), the rules glossary (`web/glossary.js`) and the Ask prompt. The pt-BR wording must be what the cards
print, so it is measured, not guessed.

Method (contrastive n-gram mining). The English and Portuguese YGOPRODeck lists are joined on the passcode. A card
is *positive* for a term when its English text contains the term (whole word/phrase; the last word also matches its
regular inflections, so "Special Summon" covers "Special Summoned", "banish" covers "banishes/banished/banishing",
and the glossary aliases are added on top). For every Portuguese n-gram (1..`--max-n` words, hyphenated compounds
kept whole, e.g. "invocação-especial") we compare its document frequency in the positive set with its document
frequency in the rest of the corpus:

    score(g) = log2( (pos(g) + 0.5) / (P + 1) / ((neg(g) + 0.5) / (N + 1)) )

with P and N the sizes of the two sets; +0.5/+1 is add-one smoothing so an unseen n-gram scores finite. The score
is a log-odds lift: high means the phrase is characteristic of the term's cards, not of card text in general.
Candidates are shortlisted by positive count and by positive rate, so both the frequent phrase and the specific
one survive; ties are broken by count, then alphabetically (`--top` each side). `pos` in the report is the support
(the number of cards with the term whose Portuguese text prints the n-gram).

Two corrections keep the evidence clean. Sentences: n-grams never cross a sentence boundary (`. ! ? : ;` or a
newline). Untranslated residue: some pt entries still carry English sentences (measured 2026-12-10: 246 of 10,886
pt texts), so a sentence is mined only when it looks Portuguese (an accented character or a Portuguese function
word); this is why "Pendulum Zone" does not win over "Zona de Pêndulo" for the card text that was translated.

The English term inventory is assembled from three sources, deduplicated in this order: `web/glossary.js` (terms
and aliases; the `term` field when it is a printed phrase, otherwise the printed aliases), the plain labels of
`web/i18n/en/view.json` (phases, zones, positions, deduplicated), and `INVENTORY` below (summon kinds, card frame
words, attributes, the 25 Types, mechanics). `--list` prints it. Only the canonical English term gets a glossary
row: an alias widens the positive set, because a Portuguese noun or verb has one entry and the card text already
shows the inflected forms.

Modes

    uv run python scripts/app/mine_terms.py --lang pt-BR --sheet            # one line per term, curated candidates
    uv run python scripts/app/mine_terms.py --lang pt-BR --report /tmp/x.tsv
    uv run python scripts/app/mine_terms.py --lang pt-BR --term "Chain" --top 20
    uv run python scripts/app/mine_terms.py --lang pt-BR --check "Invocação Especial" --term "Special Summon"
    uv run python scripts/app/mine_terms.py --lang pt-BR --verify web/i18n/glossary/pt-BR.tsv

`--verify` re-mines every row of the glossary, checks the kind against the inventory, and prints the support it
measures, so a hand-written TSV is checked against the cards rather than trusted: a row whose `pt` never occurs in
a positive card, whose counted support differs from `evidence`, or whose `example` does not print the phrase is
reported (exit 1). A row marked "low evidence" is allowed to have none (rules terms such as Spell Speed are not
printed on cards at all).

Data: `data/cache/ygoprodeck/cardinfo-en.json` and `cardinfo-<api>.json` (already cached by
`scripts/app/build_card_text.py`); no network.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "ygoprodeck"
GLOSSARY = ROOT / "web" / "glossary.js"
VIEW = ROOT / "web" / "i18n" / "en" / "view.json"
# App locale tag -> YGOPRODeck `language` parameter, as in scripts/app/build_card_text.py.
API_LANG = {"pt-BR": "pt"}
KINDS = ("phase", "zone", "summon", "position", "card_type", "attribute", "monster_type", "mechanic", "ui")
LOW = "low evidence"
# Terms the English card text prints in upper case; matched case-sensitively so "Wind" prose does not count.
CASE_SENSITIVE = {"DARK", "LIGHT", "EARTH", "WATER", "FIRE", "WIND", "DIVINE", "ATK", "DEF", "LP"}

# `web/glossary.js` id -> kind of term (the glossary has no kind field).
GLOSSARY_KINDS = {
    "chain": "mechanic",
    "chain-link": "mechanic",
    "spell-speed": "mechanic",
    "quick-effect": "mechanic",
    "ignition-effect": "mechanic",
    "trigger-effect": "mechanic",
    "continuous-effect": "mechanic",
    "once-per-turn": "mechanic",
    "damage-step": "phase",
    "battle-phase-steps": "phase",
    "banish": "mechanic",
    "send-to-gy": "mechanic",
    "destroy": "mechanic",
    "negate-activation": "mechanic",
    "negate-effect": "mechanic",
    "tribute": "mechanic",
    "normal-summon": "summon",
    "special-summon": "summon",
    "set": "summon",
    "flip": "summon",
    "extra-deck": "zone",
    "materials": "mechanic",
    "hand-trap": "mechanic",
    "field-spell": "card_type",
    "quick-play-spell": "card_type",
    "counter-trap": "card_type",
    "direct-attack": "mechanic",
    "piercing-damage": "mechanic",
    "cost-vs-effect": "mechanic",
    "if-vs-when": "mechanic",
    "target": "mechanic",
}
# Glossary entries whose `term` is a heading, not a printed phrase: mine the aliases that are printed instead.
GLOSSARY_HEADINGS = {"battle-phase-steps": ["battle step", "end step"],
                     "cost-vs-effect": ["as a cost"],
                     "if-vs-when": ["missing the timing"]}

# Terms the two other sources do not carry, with the kind the glossary table gives them.
INVENTORY: list[tuple[str, str]] = [
    # phases (view.json adds its own)
    ("Battle Step", "phase"), ("End Step", "phase"), ("Start Step", "phase"), ("Damage Calculation", "phase"),
    # zones and places (view.json adds its own)
    ("Side Deck", "zone"), ("Main Deck", "zone"), ("Field", "zone"), ("Graveyard", "zone"),
    ("Extra Monster Zone", "zone"), ("Main Monster Zone", "zone"), ("Field Zone", "zone"),
    # positions (view.json adds its own)
    ("Face-down Defense Position", "position"), ("Face-up Attack Position", "position"),
    ("Face-up Defense Position", "position"),
    # summon kinds
    ("Summon", "summon"), ("Ritual Summon", "summon"), ("Fusion Summon", "summon"), ("Synchro Summon", "summon"),
    ("Xyz Summon", "summon"), ("Link Summon", "summon"), ("Pendulum Summon", "summon"),
    ("Flip Summon", "summon"), ("Tribute Summon", "summon"),
    # card frame words and card types
    ("Normal Monster", "card_type"), ("Effect Monster", "card_type"), ("Ritual Monster", "card_type"),
    ("Fusion Monster", "card_type"), ("Synchro Monster", "card_type"), ("Xyz Monster", "card_type"),
    ("Link Monster", "card_type"), ("Pendulum Monster", "card_type"), ("Tuner", "card_type"),
    ("Flip Monster", "card_type"), ("Toon", "card_type"), ("Spirit", "card_type"), ("Union", "card_type"),
    ("Gemini", "card_type"), ("Token", "card_type"),
    ("Normal Spell", "card_type"), ("Continuous Spell", "card_type"), ("Equip Spell", "card_type"),
    ("Ritual Spell", "card_type"), ("Normal Trap", "card_type"), ("Continuous Trap", "card_type"),
    ("Spell Card", "card_type"), ("Trap Card", "card_type"),
    # attributes (the printed word is upper case: match it case-sensitively)
    ("DARK", "attribute"), ("LIGHT", "attribute"), ("EARTH", "attribute"), ("WATER", "attribute"),
    ("FIRE", "attribute"), ("WIND", "attribute"), ("DIVINE", "attribute"),
    # the 25 Types (Typo/race in the card data); Creator God is a skill-card race, not a monster type
    ("Aqua", "monster_type"), ("Beast", "monster_type"), ("Beast-Warrior", "monster_type"),
    ("Cyberse", "monster_type"), ("Dinosaur", "monster_type"), ("Divine-Beast", "monster_type"),
    ("Dragon", "monster_type"), ("Fairy", "monster_type"), ("Fiend", "monster_type"), ("Fish", "monster_type"),
    ("Illusion", "monster_type"), ("Insect", "monster_type"), ("Machine", "monster_type"),
    ("Plant", "monster_type"), ("Psychic", "monster_type"), ("Pyro", "monster_type"), ("Reptile", "monster_type"),
    ("Rock", "monster_type"), ("Sea Serpent", "monster_type"), ("Spellcaster", "monster_type"),
    ("Thunder", "monster_type"), ("Warrior", "monster_type"), ("Winged Beast", "monster_type"),
    ("Wyrm", "monster_type"), ("Zombie", "monster_type"),
    # mechanics and printed game words
    ("Attack", "mechanic"), ("Battle", "mechanic"), ("Battle Damage", "mechanic"),
    ("Effect Damage", "mechanic"), ("Direct attack", "mechanic"),
    ("Discard", "mechanic"), ("Draw", "mechanic"), ("Shuffle", "mechanic"), ("Return", "mechanic"),
    ("Reveal", "mechanic"), ("Add", "mechanic"), ("Attach", "mechanic"), ("Detach", "mechanic"),
    ("Control", "mechanic"), ("Activate", "mechanic"), ("Activation", "mechanic"), ("Resolve", "mechanic"),
    ("Effect", "mechanic"), ("Monster Effect", "mechanic"), ("Spell Effect", "mechanic"),
    ("Trap Effect", "mechanic"), ("Pendulum Effect", "mechanic"), ("Counter", "mechanic"),
    ("Spell Counter", "mechanic"), ("ATK", "mechanic"), ("DEF", "mechanic"), ("Level", "mechanic"),
    ("Rank", "mechanic"), ("Link Rating", "mechanic"), ("Life Points", "mechanic"), ("Damage", "mechanic"),
    ("Send", "mechanic"), ("Place", "mechanic"), ("Remove", "mechanic"), ("Look", "mechanic"),
    ("Pay", "mechanic"), ("Gain", "mechanic"), ("Inflict", "mechanic"), ("Change", "mechanic"),
    ("Once per Duel", "mechanic"), ("Negate the Summon", "mechanic"), ("Equip", "mechanic"),
    ("Negate", "mechanic"), ("LP", "mechanic"),
]

# Portuguese stopwords: an n-gram made only of these is not a candidate.
STOP = {
    "a", "à", "às", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e", "é", "em", "entre",
    "já", "mas", "mais", "na", "nas", "não", "no", "nos", "o", "os", "ou", "para", "pela", "pelas", "pelo", "pelos",
    "por", "que", "se", "sem", "seu", "seus", "sua", "suas", "um", "uma", "umas", "uns", "isto", "isso", "este",
    "esta", "esse", "essa", "também", "quando", "onde", "sobre", "até", "após",
}
# Sentence boundary; n-grams never cross one.
SENTENCE = re.compile(r"(?<=[.!?:;])\s+|\n+")
TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
PT_MARK = re.compile(
    r"[áàâãéêíóôõúç]|\b(você|não|seu|sua|dos|das|uma|um|que|todos|todas|cada|pelo|pela|pelos|pelas"
    r"|nenhum|nenhuma|outro|outra|monstro|monstros|apenas|também)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Term:
    en: str
    kind: str
    aliases: tuple[str, ...] = ()
    case_sensitive: bool = False


@dataclass
class Pair:
    passcode: int
    en: str
    pt: str


def inflections(word: str) -> set[str]:
    """The English word and its regular inflections for the positive set (irregulars come from the aliases)."""
    forms = {word, word + "s", word + "es", word + "d", word + "ed", word + "ing"}
    if word.endswith("e"):
        forms |= {word[:-1] + "ing", word[:-1] + "ed"}
    if word.endswith("y") and len(word) > 2:
        forms |= {word[:-1] + "ies", word[:-1] + "ied"}
    return forms


def term_pattern(term: Term) -> re.Pattern[str]:
    """Whole-word/phrase regex; for case-insensitive terms the last word also matches regular inflections."""
    words = term.en.split()
    head = re.escape(" ".join(words[:-1])) + (" " if len(words) > 1 else "")
    if term.case_sensitive:
        tail = re.escape(words[-1])
    else:
        forms = sorted(inflections(words[-1].lower()), key=len, reverse=True)
        tail = "(?:" + "|".join(re.escape(f) for f in forms) + ")"
    flags = 0 if term.case_sensitive else re.IGNORECASE
    return re.compile(r"(?<!\w)" + head + tail + r"(?!\w)", flags)


def pt_sentences(text: str) -> list[str]:
    """Sentences that look Portuguese (accented character or a Portuguese function word); English residue is dropped."""
    return [s for s in SENTENCE.split(text) if s.strip() and PT_MARK.search(s)]


def n_grams(text: str, max_n: int) -> set[str]:
    """Normalised 1..max_n word n-grams of one sentence, hyphenated compounds kept whole."""
    tokens = [t for t in TOKEN.findall(text.lower()) if not t.isdigit() and len(t) < 40]
    out: set[str] = set()
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            gram = tokens[i:i + n]
            if all(t in STOP for t in gram):
                continue
            out.add(" ".join(gram))
    return out


def load_pairs(cache: Path, lang: str) -> list[Pair]:
    """Aligned (passcode, English text, Portuguese text) for every card both lists carry with a text."""
    en_path, pt_path = cache / "cardinfo-en.json", cache / f"cardinfo-{API_LANG[lang]}.json"
    en = {c["id"]: c for c in json.loads(en_path.read_text(encoding="utf-8"))["data"]}
    pt = {c["id"]: c for c in json.loads(pt_path.read_text(encoding="utf-8"))["data"]}
    pairs = [
        Pair(cid, en[cid]["desc"], card["desc"])
        for cid, card in pt.items()
        if cid in en and card.get("desc") and en[cid].get("desc")
    ]
    if not pairs:
        sys.exit(f"{cache}: no aligned cards; the cache is empty or has no {lang} text")
    return sorted(pairs, key=lambda p: p.passcode)


def load_glossary(path: Path = GLOSSARY) -> list[Term]:
    """Terms from `web/glossary.js`: its literal array is valid JSON (parsed as text, no JS runtime)."""
    text = path.read_text(encoding="utf-8")
    start = text.index("export const GLOSSARY = ") + len("export const GLOSSARY = ")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                data = json.loads(text[start:i + 1])
                break
    else:
        sys.exit(f"{path}: no GLOSSARY array")
    terms: list[Term] = []
    for entry in data:
        kind = GLOSSARY_KINDS.get(entry["id"])
        if kind is None:
            sys.exit(f"{path}: entry {entry['id']!r} has no kind in GLOSSARY_KINDS")
        aliases = tuple(a for a in entry.get("aliases", []) if a.lower() != entry["term"].lower())
        if entry["id"] in GLOSSARY_HEADINGS:
            for alias in GLOSSARY_HEADINGS[entry["id"]]:
                terms.append(Term(alias[0].upper() + alias[1:], kind))
            continue
        terms.append(Term(entry["term"], kind, aliases))
    return terms


def load_view(path: Path = VIEW) -> list[Term]:
    """Plain labels of `view.json` (phases, zones, positions); ICU templates are skipped, not parsed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    terms: list[Term] = []
    for key, value in sorted(data.items()):
        if "{" in value or "}" in value:
            continue
        if key.startswith("view.phase.") and not key.startswith("view.phase.short."):
            terms.append(Term(value, "phase"))
        elif key.startswith("view.loc.") and key != "view.loc.banished":
            terms.append(Term(value, "zone"))
        elif key in ("view.label.pos_attack", "view.label.pos_defense"):
            terms.append(Term(value, "position"))
    return terms


def inventory() -> list[Term]:
    """The full English term list, deduplicated (glossary, view.json, INVENTORY), first source wins."""
    out: list[Term] = []
    seen: set[str] = set()
    for term in load_glossary() + load_view() + [
        Term(en, kind, case_sensitive=en in CASE_SENSITIVE) for en, kind in INVENTORY
    ]:
        key = term.en.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(term)
    for term in out:
        if term.kind not in KINDS:
            sys.exit(f"term {term.en!r}: kind {term.kind!r} not in {KINDS}")
    return out


@dataclass
class Hit:
    pt: str
    pos: int
    neg: int
    score: float
    examples: tuple[int, ...]


class Miner:
    """Contrastive n-gram counts over one aligned corpus (per-card grams and the gram index are built once)."""

    def __init__(self, pairs: list[Pair], max_n: int = 4, top_shortlist: int = 120):
        self.pairs = pairs
        self.max_n = max_n
        self.top_shortlist = top_shortlist
        # Portuguese sentences per card: the phrase test of --check/--verify never crosses a sentence boundary.
        self.sentences = [pt_sentences(p.pt) for p in pairs]
        self.doc_grams = [
            set().union(*(n_grams(s, max_n) for s in sentences)) if sentences else set()
            for sentences in self.sentences
        ]
        index: dict[str, list[int]] = {}
        for i, grams in enumerate(self.doc_grams):
            for gram in grams:
                index.setdefault(gram, []).append(i)
        self.gram_docs = {g: np.array(ids, dtype=np.int32) for g, ids in index.items()}

    def positives(self, term: Term) -> set[int]:
        pats = [term_pattern(term)] + [
            term_pattern(Term(a, term.kind, case_sensitive=term.case_sensitive)) for a in term.aliases
        ]
        return {i for i, p in enumerate(self.pairs) if any(x.search(p.en) for x in pats)}

    def phrase_docs(self, phrase: str) -> list[int]:
        """Cards whose Portuguese text prints the phrase as whole words (case-insensitive)."""
        pat = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)
        return [i for i, sentences in enumerate(self.sentences) if any(pat.search(s) for s in sentences)]

    def mine(self, term: Term, top: int = 10, min_rate: float = 0.02) -> tuple[int, int, list[Hit]]:
        """(P, N, hits): the positive/negative set sizes and the best candidates, most supported first."""
        pos = self.positives(term)
        n_all = len(self.pairs)
        neg = n_all - len(pos)
        if not pos:
            return 0, neg, []
        counts: Counter[str] = Counter()
        for i in pos:
            counts.update(self.doc_grams[i])
        # Shortlist by support and by positive rate: the frequent phrase and the specific one both survive.
        floor = max(2, math.ceil(min_rate * len(pos)))
        cands = {g for g, c in counts.items() if c >= floor}
        cands |= {g for g, _ in counts.most_common(self.top_shortlist)}
        cands |= {g for g, c in sorted(counts.items(), key=lambda kv: (-kv[1] / len(pos), kv[0]))[:self.top_shortlist]}
        mask = np.zeros(n_all, dtype=bool)
        mask[sorted(pos)] = True
        hits: list[Hit] = []
        for gram in cands:
            p = counts[gram]
            ids = self.gram_docs[gram]
            hits_mask = mask[ids]
            q = int(len(ids) - hits_mask.sum())
            score = math.log2((p + 0.5) / (len(pos) + 1) / ((q + 0.5) / (neg + 1)))
            inside = ids[hits_mask]
            examples = tuple(self.pairs[int(i)].passcode for i in inside[:2])
            hits.append(Hit(gram, p, q, score, examples))
        # A candidate must be associated with the term (lift above 1), not merely frequent in card text.
        hits = [h for h in hits if h.score > 1.0] or hits
        hits.sort(key=lambda h: (-h.score, -h.pos, h.pt))
        best_support = sorted(hits, key=lambda h: (-h.pos, -h.score, h.pt))[:top]
        merged: dict[str, Hit] = {}
        for hit in hits[:top] + best_support:
            merged.setdefault(hit.pt, hit)
        return len(pos), neg, sorted(merged.values(), key=lambda h: (-h.pos, -h.score, h.pt))


def report(miner: Miner, terms: list[Term], top: int, min_rate: float) -> str:
    """TSV: one row per candidate, `pos` = supporting cards, `examples` = up to two passcodes."""
    lines = ["en\tkind\tcandidate\tpos\tneg\tscore\texamples"]
    for term in terms:
        _, n, hits = miner.mine(term, top=top, min_rate=min_rate)
        if not hits:
            lines.append(f"{term.en}\t{term.kind}\t-\t0\t{n}\t\t")
            continue
        for hit in hits:
            lines.append(
                f"{term.en}\t{term.kind}\t{hit.pt}\t{hit.pos}\t{hit.neg}\t{hit.score:.2f}\t"
                + ",".join(str(e) for e in hit.examples)
            )
    return "\n".join(lines) + "\n"


def sheet(miner: Miner, terms: list[Term], min_rate: float, limit: int = 4) -> str:
    """One line per term: the best candidates by support, so a curator can pick and paste into the TSV."""
    lines = ["en\tkind\tP\tcandidates(pos)\texamples"]
    for term in terms:
        p, _, hits = miner.mine(term, top=20, min_rate=min_rate)
        shown = [h for h in hits if h.score > 1.0][:limit] or hits[:1]
        cands = "; ".join(f"{h.pt} ({h.pos})" for h in shown) or "-"
        examples = ",".join(str(e) for e in shown[0].examples) if shown else ""
        lines.append(f"{term.en}\t{term.kind}\t{p}\t{cands}\t{examples}")
    return "\n".join(lines) + "\n"


def check(miner: Miner, phrase: str, term: Term | None) -> str:
    """Document frequency of one Portuguese phrase: corpus-wide, and inside the term's positive set."""
    hits = miner.phrase_docs(phrase)
    lines = [f"{phrase!r}: {len(hits)}/{len(miner.pairs)} cards"]
    if term:
        pos = miner.positives(term)
        inside = [i for i in hits if i in pos]
        lines.append(f"inside {term.en!r}: {len(inside)}/{len(pos)}")
    lines.append("examples: " + ",".join(str(miner.pairs[i].passcode) for i in hits[:4]))
    return "\n".join(lines)


def verify(miner: Miner, terms: dict[str, Term], path: Path, tolerance: int = 0) -> int:
    """Re-measure every TSV row; return the number of rows whose evidence does not hold."""
    bad = 0
    rows = path.read_text(encoding="utf-8").splitlines()
    if not rows or rows[0].split("\t") != ["en", "pt", "kind", "evidence", "example", "note"]:
        sys.exit(f"{path}: header must be en, pt, kind, evidence, example, note")
    for line in rows[1:]:
        if not line.strip():
            continue
        en, pt, kind, evidence, example, note = line.split("\t")
        term = terms.get(en.lower())
        if term is None:
            print(f"FAIL {en!r}: not in the English term inventory")
            bad += 1
            continue
        if kind not in KINDS or kind != term.kind:
            print(f"FAIL {en!r}: kind {kind!r}, inventory says {term.kind!r}")
            bad += 1
            continue
        pos = miner.positives(term)
        inside = [i for i in miner.phrase_docs(pt) if i in pos]
        support = f"{len(inside)}/{len(pos)}"
        claimed = evidence.split("/")[0]
        example_ok = not example or int(example) in {miner.pairs[i].passcode for i in inside}
        if not inside and LOW in note:
            print(f"low  {en!r} -> {pt!r}: {support}  {kind}  (low evidence, no supporting card)")
        elif not inside:
            print(f"FAIL {en!r} -> {pt!r}: no positive card prints it ({support})")
            bad += 1
        elif claimed.isdigit() and abs(int(claimed) - len(inside)) > tolerance:
            print(f"FAIL {en!r} -> {pt!r}: evidence {evidence}, measured {support}")
            bad += 1
        elif not example_ok:
            print(f"FAIL {en!r} -> {pt!r}: example {example} does not print it")
            bad += 1
        else:
            print(f"ok   {en!r} -> {pt!r}: {support}  {kind}  {note}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mine the pt-BR rendering of English game terms from card texts")
    ap.add_argument("--lang", default="pt-BR", choices=sorted(API_LANG))
    ap.add_argument("--cache", type=Path, default=CACHE, help="directory with cardinfo-en.json and cardinfo-<api>.json")
    ap.add_argument("--max-n", type=int, default=4, help="longest Portuguese n-gram, in words")
    ap.add_argument("--top", type=int, default=10, help="candidates reported per term")
    ap.add_argument("--min-rate", type=float, default=0.02, help="positive-rate floor for the shortlist")
    ap.add_argument("--term", help="only this English term (repeatable via commas)")
    ap.add_argument("--report", type=Path, help="write the full candidate TSV here instead of stdout")
    ap.add_argument("--sheet", action="store_true", help="one curated line per term")
    ap.add_argument("--list", action="store_true", help="print the English term inventory and exit")
    ap.add_argument("--check", help="document frequency of one Portuguese phrase")
    ap.add_argument("--verify", type=Path, help="check web/i18n/glossary/<lang>.tsv against the cards")
    args = ap.parse_args(argv)

    terms = inventory()
    if args.list:
        print("\n".join(f"{t.en}\t{t.kind}" for t in terms))
        return 0
    if args.term:
        wanted = {t.strip().lower() for t in args.term.split(",")}
        terms = [t for t in terms if t.en.lower() in wanted]
        if not terms:
            sys.exit(f"--term: none of {sorted(wanted)} is in the inventory")
    miner = Miner(load_pairs(args.cache, args.lang), max_n=args.max_n)
    if args.check:
        print(check(miner, args.check, terms[0] if len(terms) == 1 else None))
        return 0
    if args.verify:
        return 1 if verify(miner, {t.en.lower(): t for t in inventory()}, args.verify) else 0
    text = sheet(miner, terms, args.min_rate) if args.sheet else report(miner, terms, args.top, args.min_rate)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
        print(f"{args.report}: {text.count(chr(10)) - 1} candidate rows for {len(terms)} terms", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
