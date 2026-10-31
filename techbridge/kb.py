"""Concept knowledge base: the deterministic first layer of TechBridge.

Every finalized utterance is matched against the concept cards' aliases before any model
runs, so a reviewed card reaches the recruiter with zero latency and zero invention.
Matching follows interpreter.glossary (whole-word, not inside a hyphenated word), plus
three rules that make one alias cover its spoken forms (see data/aliases.yaml):

  * a trailing plural "s"/"es" is accepted;
  * "-" and " " inside an alias are interchangeable and optional;
  * an ALL-CAPS alias is case-sensitive ("a rag" is not RAG) and also matches the
    spelled-out ASR forms "S.S.O." / "S S O".

Three ways into a card, recorded on the hit as `via`:

  * "alias"   — a synonym: saying it is saying the concept;
  * "related" — a product, protocol or mechanism used only for this concept (pgvector ->
    vector search, Debezium -> CDC). The card is shown labelled as related; it says nothing
    about what the candidate did with it. Multi-purpose brands (Redis, Cloudflare, Okta)
    are not related terms of any card;
  * "weak"    — an everyday word ("backup", "monitoring", "canary") that only fires when one
    of the card's context words is in the same SENTENCE and none of its veto phrases is
    ("database backup" yes, "our backup plan was to hire a contractor" no). Co-occurrence is
    not proof of meaning: a weak hit is a candidate the explainer may drop.

Context and veto words are always case-insensitive.

A hit means the term was SAID, not that the candidate built or used it ("I have never used
RAG" still shows the RAG card); what they claim is the explainer's job.

Mishearings are returned as hints for the model's correction step, never as card
triggers; the caller re-matches the corrected text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

CONCEPTS_PATH = Path(__file__).resolve().parent / "data" / "concepts.jsonl"   # gold-derived, local only
CARDS_PATH = Path(__file__).resolve().parent / "data" / "cards.jsonl"         # own wording, shipped


def app_cards_path() -> Path:
    """The KB the app uses: our own card texts when present, else the local gold-derived file."""
    return CARDS_PATH if CARDS_PATH.exists() else CONCEPTS_PATH

_REQUIRED = ("id", "concept", "kind", "aliases", "mishearings", "plain_definition", "analogy")
_SEP = re.compile(r"[\s-]+")
_ACRONYM = re.compile(r"[A-Z]{2,5}")
_SENTENCE = re.compile(r"[^.!?;]+[.!?;]*")
_VIA_RANK = {"alias": 0, "related": 1, "weak": 2}


@dataclass(frozen=True)
class Card:
    id: str
    concept: str
    kind: str                      # "term" (matchable) | "case" (FDE story, never matched)
    domain: str
    aliases: tuple[str, ...]
    related: tuple[str, ...]                   # single-purpose products / protocols / mechanisms
    weak_aliases: tuple[str, ...]              # need a context word in the same sentence
    context: tuple[str, ...]
    veto: tuple[str, ...]                      # phrases that cancel a weak alias in the sentence
    mishearings: tuple[tuple[str, str], ...]   # (heard, canonical)
    technical: str
    plain_definition: str
    analogy: str
    business_value: str
    risk: str
    acceptance_check: str
    source_url: str
    source: str


@dataclass(frozen=True)
class Hit:
    card: Card
    start: int
    end: int
    text: str                      # the span as it appears in the utterance
    via: str = "alias"             # "alias" | "related" | "weak"


def alias_pattern(alias: str, ignore_case: bool = False) -> re.Pattern[str]:
    if _ACRONYM.fullmatch(alias):
        body = r"[.\s-]?".join(re.escape(ch) for ch in alias) + r"\.?"
    else:
        body = r"[\s-]?".join(re.escape(tok) for tok in _SEP.split(alias.strip()))
    flags = re.IGNORECASE if ignore_case or not alias.isupper() else 0
    return re.compile(r"(?<![\w-])" + body + r"(?:e?s)?(?![\w-])", flags)


def _card(raw: dict, where: str) -> Card:
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"{where}: missing fields {missing}")
    if raw["kind"] not in ("term", "case"):
        raise ValueError(f"{where}: kind must be 'term' or 'case', got {raw['kind']!r}")
    return Card(
        id=raw["id"], concept=raw["concept"], kind=raw["kind"], domain=raw.get("domain", ""),
        aliases=tuple(raw["aliases"]), related=tuple(raw.get("related", ())),
        weak_aliases=tuple(raw.get("weak_aliases", ())), context=tuple(raw.get("context", ())),
        veto=tuple(raw.get("veto", ())), mishearings=tuple(raw["mishearings"].items()),
        technical=raw.get("technical", ""), plain_definition=raw["plain_definition"],
        analogy=raw["analogy"], business_value=raw.get("business_value", ""),
        risk=raw.get("risk", ""), acceptance_check=raw.get("acceptance_check", ""),
        source_url=raw.get("source_url", ""), source=raw.get("source", ""),
    )


def load_cards(path: Path = CONCEPTS_PATH) -> tuple[Card, ...]:
    cards = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{n}: invalid JSON ({e})") from e
        cards.append(_card(raw, f"{path.name}:{n}"))
    ids = [c.id for c in cards]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path.name}: duplicate ids {dupes}")
    return tuple(cards)


class ConceptKB:
    def __init__(self, cards: tuple[Card, ...]):
        self.cards = cards
        self._by_id = {c.id: c for c in cards}
        terms = [c for c in cards if c.kind == "term"]
        self._direct_pats = ([(alias_pattern(a), c, "alias") for c in terms for a in c.aliases]
                             + [(alias_pattern(a), c, "related") for c in terms for a in c.related])
        self._weak_pats = [(alias_pattern(a), c) for c in terms for a in c.weak_aliases]
        self._context_pats = {c.id: [alias_pattern(w, ignore_case=True) for w in c.context]
                              for c in terms if c.context}
        self._veto_pats = {c.id: [alias_pattern(w, ignore_case=True) for w in c.veto]
                           for c in terms if c.veto}
        self._hint_pats = [(alias_pattern(heard), heard, canon, c)
                           for c in cards if c.kind == "term" for heard, canon in c.mishearings]

    @classmethod
    def load(cls, path: Path = CONCEPTS_PATH) -> "ConceptKB":
        return cls(load_cards(path))

    def get(self, card_id: str) -> Card | None:
        return self._by_id.get(card_id)

    def match(self, text: str) -> list[Hit]:
        """Cards mentioned in the text, in order of first mention, one hit per card.

        A hit fully inside a longer hit of another card is dropped ("Kafka Streams" is the
        streaming card, not also the event-bus card); equal spans keep both ("precision and
        recall" is both cards).
        """
        first: dict[str, Hit] = {}

        def keep_first(hit: Hit) -> None:
            cur = first.get(hit.card.id)
            if cur is None or (hit.start, _VIA_RANK[hit.via]) < (cur.start, _VIA_RANK[cur.via]):
                first[hit.card.id] = hit

        for pat, card, via in self._direct_pats:
            m = pat.search(text)
            if m:
                keep_first(Hit(card, m.start(), m.end(), m.group(0), via))
        for sent in _SENTENCE.finditer(text):
            s = sent.group(0)
            for pat, card in self._weak_pats:
                m = pat.search(s)
                if m and self._has(self._context_pats, card.id, s) and not self._has(self._veto_pats, card.id, s):
                    keep_first(Hit(card, sent.start() + m.start(), sent.start() + m.end(), m.group(0), "weak"))
        hits = list(first.values())
        kept = [h for h in hits if not any(
            o.card.id != h.card.id and o.start <= h.start and h.end <= o.end
            and (o.end - o.start) > (h.end - h.start) for o in hits)]
        return sorted(kept, key=lambda h: (h.start, h.card.id))

    @staticmethod
    def _has(pats: dict[str, list[re.Pattern[str]]], card_id: str, sentence: str) -> bool:
        return any(p.search(sentence) for p in pats.get(card_id, ()))

    def mishearing_hints(self, text: str) -> dict[str, str]:
        """{heard span: canonical} for likely ASR mishearings in the text, for the model to
        apply when the context fits. Skipped when the span already is the canonical form."""
        found: dict[str, str] = {}
        for pat, _heard, canonical, _card in self._hint_pats:
            m = pat.search(text)
            if m and m.group(0) != canonical:
                found[m.group(0)] = canonical
        return found
