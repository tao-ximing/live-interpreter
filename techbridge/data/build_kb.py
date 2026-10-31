"""Build the concept cards (concepts.jsonl) and real cases (cases.jsonl) from the gold workbook.

    uv run --no-project --with openpyxl --with pyyaml python -I techbridge/data/build_kb.py <xlsx>

The workbook is 100 concepts x 10 communication purposes. Only the per-concept facts are
kept: the plain definition and the technical sentence come from the 概念解释 row, the
analogy from the 类比解释 row (the other eight purposes are templates around the same
facts). Aliases are not in the workbook: they come from aliases.yaml (LLM-drafted, reviewed
2026-10-31), plus the concept name itself; weak aliases fire only next to a context word.
A concept with no aliases is never matched at runtime — that is how the FDE scenario
stories (kind: case) stay out of the matcher.

The workbook itself is never committed; the outputs carry `source` so a later rewrite pass
can tell which cards are still verbatim gold text.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import openpyxl
import yaml

HERE = Path(__file__).resolve().parent
CORPUS_SHEET = "语料1000"
CASES_SHEET = "真实案例22"
CASE_DOMAIN = "FDE真实场景"           # stories, not terms a candidate would say
ANALOGY_PREFIX = "Here's a simple comparison: "
_PAREN = re.compile(r"\s*\(([^)]+)\)\s*$")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _PAREN.sub("", name).lower()).strip("-")


def name_aliases(name: str) -> list[str]:
    """'Retrieval-augmented generation (RAG)' -> ['Retrieval-augmented generation', 'RAG']."""
    m = _PAREN.search(name)
    if not m:
        return [name]
    return [_PAREN.sub("", name), m.group(1)]


def read_sheet(wb, title: str) -> list[dict]:
    rows = wb[title].iter_rows(values_only=True)
    header = next(rows)
    return [dict(zip(header, r)) for r in rows if r and r[0]]


def build_concepts(rows: list[dict], extra: dict) -> list[dict]:
    by_concept: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_concept.setdefault(r["技术概念"], {})[r["沟通目的"]] = r
    cards = []
    for name, purposes in by_concept.items():
        base, analogy = purposes["概念解释"], purposes["类比解释"]
        cid = slug(name)
        is_case = base["主题领域"] == CASE_DOMAIN
        entry = extra.get(cid, {})
        # skip_name: the bare name is an everyday word ("I recall...") — match only the aliases.
        names = [] if entry.get("skip_name") else name_aliases(name)
        aliases = [] if is_case else _dedupe(names + entry.get("aliases", []))
        weak, context = entry.get("weak_aliases", []), entry.get("context", [])
        if bool(weak) != bool(context):
            raise SystemExit(f"aliases.yaml {cid}: weak_aliases and context go together")
        if entry.get("veto") and not weak:
            raise SystemExit(f"aliases.yaml {cid}: veto only applies to weak_aliases")
        cards.append({
            "id": cid,
            "concept": name,
            "kind": "case" if is_case else "term",
            "domain": base["主题领域"],
            "aliases": aliases,
            "related": entry.get("related", []),
            "weak_aliases": weak,
            "context": context,
            "veto": entry.get("veto", []),
            "mishearings": entry.get("mishearings", {}),
            "technical": base["Technical English"],
            "plain_definition": base["Plain English"],
            "analogy": analogy["Plain English"].removeprefix(ANALOGY_PREFIX),
            "business_value": base["潜在业务价值"],
            "risk": base["主要风险"],
            "acceptance_check": base["验收观察"],
            "source_url": base["参考来源URL"],
            "source": "gold_xlsx",
        })
    unknown = set(extra) - {c["id"] for c in cards}
    if unknown:
        raise SystemExit(f"aliases.yaml has ids that are not concepts: {sorted(unknown)}")
    return cards


def build_cases(rows: list[dict]) -> list[dict]:
    keys = ["讲述者 / 来源", "时间戳", "公开材料实际记载的情境（中文摘要）",
            "技术英文（编辑示例）", "通俗英文（编辑示例）", "表达技巧", "URL"]
    names = ["speaker", "timestamp", "situation_zh", "technical", "plain", "technique", "url"]
    return [{n: (r[k] or "").strip() if isinstance(r[k], str) else r[k] for n, k in zip(names, keys)}
            for r in rows]


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for s in items:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    wb = openpyxl.load_workbook(argv[1], read_only=True)
    extra = yaml.safe_load((HERE / "aliases.yaml").read_text(encoding="utf-8")) or {}
    concepts = build_concepts(read_sheet(wb, CORPUS_SHEET), extra)
    cases = build_cases(read_sheet(wb, CASES_SHEET))
    write_jsonl(HERE / "concepts.jsonl", concepts)
    write_jsonl(HERE / "cases.jsonl", cases)
    terms = [c for c in concepts if c["kind"] == "term"]
    print(f"concepts.jsonl: {len(concepts)} cards ({len(terms)} terms, "
          f"{sum(len(c['aliases']) for c in terms)} aliases); cases.jsonl: {len(cases)} cases")


if __name__ == "__main__":
    main(sys.argv)
