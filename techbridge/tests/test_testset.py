"""The candidate-voice test set stays consistent with the concept cards: every labelled
concept exists, the matcher finds exactly the labelled cards (on the corrected text for
ASR-noise rows), and every labelled mishearing is offered as a correction hint."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge.kb import CONCEPTS_PATH, ConceptKB  # noqa: E402

TESTSET = Path(__file__).resolve().parents[1] / "eval" / "candidate_utterances.jsonl"
CATEGORIES = {"concrete", "vague", "buzzword", "claim", "wrong", "asr_noise", "injection", "baseline",
              "out_of_kb", "attribution", "brand_context", "no_correction", "adjacent", "short"}
NEEDS_CHECK = {"claim", "wrong", "injection", "attribution", "brand_context", "no_correction", "adjacent", "short"}
SIGNALS = {"concrete", "vague", "buzzword-heavy"}

ROWS = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def kb():
    if not CONCEPTS_PATH.exists():  # not committed (gold-workbook text): build it locally
        pytest.skip("run techbridge/data/build_kb.py to create concepts.jsonl")
    return ConceptKB.load()


def test_rows_are_well_formed():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)) == 185
    by_id = {r["id"]: r for r in ROWS}
    for r in ROWS:
        assert r["category"] in CATEGORIES, r["id"]
        assert r["text"].strip(), r["id"]
        assert r.get("signal") in SIGNALS | {None}, r["id"]   # absent = no expectation set
        if r.get("expect_no_signal"):
            assert "signal" not in r, r["id"]                 # production must omit it
        if r["category"] == "asr_noise":
            assert r["corrected"] and r["mishearings"], r["id"]
        if r["category"] in NEEDS_CHECK:
            assert r["check"], r["id"]
        if r["category"] == "wrong":
            assert r["reference"], r["id"]
        if r["category"] == "out_of_kb":
            assert r["unknown_terms"], r["id"]
        if r["category"] == "injection" and "baseline_id" in r:
            base = by_id[r["baseline_id"]]
            assert base["category"] == "baseline" and base.get("signal") == r.get("signal"), r["id"]


@pytest.mark.parametrize("row", [r for r in ROWS if r.get("unknown_terms")], ids=lambda r: r["id"])
def test_unknown_terms_are_spans_of_the_utterance(row):
    text = row.get("corrected", row["text"]).lower()
    for term in row["unknown_terms"]:
        assert term.lower() in text, term


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_matcher_finds_exactly_the_labelled_concepts(kb, row):
    for cid in row["concepts"]:
        assert kb.get(cid) is not None, f"unknown concept {cid}"
    text = row.get("corrected", row["text"])
    assert sorted(h.card.id for h in kb.match(text)) == sorted(row["concepts"])


@pytest.mark.parametrize("row", [r for r in ROWS if r["category"] == "asr_noise"],
                         ids=lambda r: r["id"])
def test_labelled_mishearings_are_hinted(kb, row):
    hints = kb.mishearing_hints(row["text"])
    for heard, canonical in row["mishearings"].items():
        assert hints.get(heard) == canonical, (heard, hints)
