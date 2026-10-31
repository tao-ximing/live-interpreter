"""The shipped card file (data/cards.jsonl, own wording) is well formed, does not copy the gold
workbook's wording, and gives every matchable term exactly one owner card."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge.data.draft_cards import NEW_CARDS, _shared_phrase  # noqa: E402
from techbridge.kb import CARDS_PATH, CONCEPTS_PATH, ConceptKB  # noqa: E402

pytestmark = pytest.mark.skipif(not CARDS_PATH.exists(), reason="data/cards.jsonl not drafted yet")


@pytest.fixture(scope="module")
def cards():
    return [json.loads(ln) for ln in CARDS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_cards_load_and_cover_every_term_plus_the_new_cards(cards):
    kb = ConceptKB.load(CARDS_PATH)
    assert len(kb.cards) == len(cards)
    ids = {c["id"] for c in cards}
    assert {cid for cid, *_ in NEW_CARDS} <= ids
    assert all(c["plain_definition"] and c["analogy"] for c in cards)
    assert all(c["source"] in ("llm-draft", "reviewed") for c in cards)


def test_each_term_has_one_owner(cards):
    owners: dict[str, set[str]] = {}
    for c in cards:
        for t in c["aliases"] + c.get("related", []) + c.get("weak_aliases", []):
            owners.setdefault(t.lower(), set()).add(c["id"])
    shared = {t: o for t, o in owners.items() if len(o) > 1}
    assert shared == {"precision and recall": {"precision", "recall"}}


@pytest.mark.skipif(not CONCEPTS_PATH.exists(), reason="gold-derived concepts.jsonl not built")
def test_no_card_copies_the_gold_wording(cards):
    gold = {c["id"]: c for c in map(json.loads, CONCEPTS_PATH.read_text(encoding="utf-8").splitlines()) if c}
    copied = [c["id"] for c in cards if c["id"] in gold
              and (_shared_phrase(c["plain_definition"], gold[c["id"]]["plain_definition"])
                   or c["analogy"] == gold[c["id"]]["analogy"])]
    assert copied == []


def test_new_cards_take_over_the_split_out_terms():
    kb = ConceptKB.load(CARDS_PATH)
    ids = lambda text: [h.card.id for h in kb.match(text)]  # noqa: E731
    assert ids("we fine-tuned a model with LoRA adapters") == ["fine-tuning"]
    assert ids("we used Redis Streams for the queue") == ["redis"]
    assert ids("I deployed it on Kubernetes with Terraform") == ["kubernetes", "infrastructure-as-code"]
    assert ids("an SLA of 99.9 percent") == ["sla-sli"]
