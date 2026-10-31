"""Reverse direction (P5): what a non-technical customer says -> what it means technically.

For an FDE or candidate facing a customer: "dispatchers just need to know which trucks are
late" -> the need behind it, the technical directions that would serve it (each with why, and
never more than the customer asked for), and the questions to confirm before building. The
style follows the field lessons in the gold workbook's real cases (ask for the final action,
agree on the customer's words first, prefer the smallest thing that solves it); the examples
below are our own, so nothing from the workbook ships.
"""
from __future__ import annotations

from dataclasses import dataclass

from .backends import BackendError, ChatBackend
from .explainer import parse_json
from .kb import ConceptKB

REVERSE_PROMPT = """You help a forward-deployed engineer understand what a NON-technical customer means.
Given what the customer said (and optionally recent dialogue), return one JSON object:
"need": one sentence restating the real need in the customer's own terms (the outcome they want, not a feature).
"directions": 1 to 3 technical directions that would meet that need, smallest first, as [{"term": the technical name, "why": one plain sentence linking it to the need}]. Prefer the simplest thing that works (an alert before a dashboard, a spreadsheet export before a data platform). Never invent requirements the customer did not state.
"questions": 2 or 3 short questions to confirm before building (who acts on it, how often, what happens next, what words they use).
Examples:
Customer: "Our planners keep asking engineering for the same weekly numbers." -> need: "Planners want the weekly figures without waiting on engineering." directions: [{"term": "scheduled report", "why": "the same numbers sent automatically each week"}, {"term": "self-serve dashboard", "why": "planners look the numbers up themselves when they need them"}] questions: ["Which numbers, exactly, and who reads them?", "What decision do the numbers feed?"]
Customer: "When the website is slow we lose orders and nobody notices until Monday." -> need: "Someone should know the site is slow while it is happening." directions: [{"term": "uptime and latency alerting", "why": "the right person is told within minutes"}, {"term": "monitoring dashboard", "why": "the team can see when and how often it happens"}] questions: ["Who should be told, and how (phone, email, chat)?", "How slow counts as a problem for your customers?"]"""


@dataclass(frozen=True)
class Translated:
    said: str
    need: str | None
    directions: tuple[tuple[str, str], ...]     # (technical term, why)
    questions: tuple[str, ...]
    cards: tuple[tuple[str, str], ...]          # (concept, plain definition) for directions the KB knows
    error: str | None = None


def translate(backend: ChatBackend, kb: ConceptKB, said: str,
              history: list[tuple[str, str]] | None = None) -> Translated:
    said = said.strip()
    user = ""
    if history:
        user += "RECENT DIALOGUE:\n" + "\n".join(f"[{w}] {t}" for w, t in history[-6:]) + "\n\n"
    user += f"CUSTOMER SAID:\n<<<\n{said}\n>>>"
    try:
        result = backend.complete([{"role": "system", "content": REVERSE_PROMPT}, {"role": "user", "content": user}],
                                  max_tokens=600)
        out = parse_json(result.text)
    except (BackendError, ValueError) as e:
        return Translated(said=said, need=None, directions=(), questions=(), cards=(), error=str(e))
    directions = tuple((str(d.get("term", "")).strip(), str(d.get("why", "")).strip())
                       for d in out.get("directions") or [] if isinstance(d, dict) and d.get("term"))[:3]
    seen: dict[str, str] = {}
    for term, _ in directions:
        for hit in kb.match(term):
            if hit.via != "weak":
                seen.setdefault(hit.card.concept, hit.card.plain_definition)
    return Translated(said=said, need=str(out.get("need") or "").strip() or None, directions=directions,
                      questions=tuple(str(q).strip() for q in out.get("questions") or [] if str(q).strip())[:3],
                      cards=tuple(seen.items()))
