"""Render a self-contained review page for the LLM-drafted parts of the KB: the aliases /
weak aliases / mishearings in concepts.jsonl and the candidate test set. The reviewer strikes
aliases, marks test rows, and exports the decisions as JSON to paste back.

    .venv/Scripts/python.exe techbridge/tools/review_page.py   ->  techbridge/review/review.html

Changes against the last commit are marked (new / edited rows, removed / added aliases) so a
second review round can look at only what moved.

Only alias data and concept names go into the page, not the gold-workbook definitions.
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from techbridge.kb import ConceptKB  # noqa: E402

OUT = ROOT / "review" / "review.html"
TESTSET = ROOT / "eval" / "candidate_utterances.jsonl"

# Open calls for the reviewer: (term, card, note). Keep it to what is still undecided.
ASSIGNMENT_NOTES = [
    ("Kafka", "event-driven-architecture (related)", "messaging platform entry; Kafka Streams goes to streaming"),
    ("Memcached", "caching (related)", "single-purpose cache product; Redis is multi-purpose, only 'Redis cache'"),
    ("KPI / ROI", "outcome-based-measurement (related)", "business metrics related to the card, not synonyms"),
    ("DDoS", "ddos-protection (alias)", "naming the attack shows the card; it says nothing about protection built"),
    ("~20 cards", "(card text)", "renames and overview cards wait for the card-text rewrite (PLAN §4.1)"),
]


def committed(rel: str) -> str | None:
    """The file as of the last commit (HEAD), or None when git or the file is unavailable."""
    try:
        out = subprocess.run(["git", "show", f"HEAD:techbridge/{rel}"], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


TIERS = ("aliases", "related", "weak_aliases")


def entry_terms(entry: dict) -> dict[str, str]:
    """{term: tier} for one aliases.yaml entry."""
    return {t: tier for tier in TIERS for t in entry.get(tier, [])}


def cards_payload(kb: ConceptKB) -> list[dict]:
    text = committed("data/aliases.yaml")
    before = (yaml.safe_load(text) or {}) if text else {}
    current = yaml.safe_load((ROOT / "data" / "aliases.yaml").read_text(encoding="utf-8")) or {}
    cards = []
    for c in kb.cards:
        if c.kind != "term":
            continue
        old_e, new_e = before.get(c.id, {}), current.get(c.id, {})
        old, now = entry_terms(old_e), entry_terms(new_e)
        moved = sorted(f"{t}: {old[t]} → {now[t]}" for t in old.keys() & now.keys() if old[t] != now[t])
        rules = [k for k in ("context", "veto", "skip_name") if old_e.get(k) != new_e.get(k)]
        cards.append({"id": c.id, "concept": c.concept, "domain": c.domain,
                      "aliases": list(c.aliases), "related": list(c.related), "weak": list(c.weak_aliases),
                      "context": list(c.context), "veto": list(c.veto),
                      "mishearings": [list(m) for m in c.mishearings],
                      "removed": sorted(old.keys() - now.keys()), "added": sorted(now.keys() - old.keys()),
                      "moved": moved, "rules_changed": rules})
    return cards


def mark_row_changes(rows: list[dict]) -> list[dict]:
    text = committed("eval/candidate_utterances.jsonl")
    old = {r["id"]: r for r in map(json.loads, text.splitlines())} if text else {}
    return [{**r, "change": "new" if r["id"] not in old else ("edited" if old[r["id"]] != r else "")}
            for r in rows]


def main() -> None:
    kb = ConceptKB.load()
    rows = mark_row_changes([json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines()
                             if line.strip()])
    data = {"cards": cards_payload(kb), "rows": rows, "assign": ASSIGNMENT_NOTES}
    template = (Path(__file__).with_name("review_template.html")).read_text(encoding="utf-8")
    OUT.parent.mkdir(exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"wrote {OUT} ({len(data['cards'])} cards, {len(rows)} rows)")


if __name__ == "__main__":
    main()
