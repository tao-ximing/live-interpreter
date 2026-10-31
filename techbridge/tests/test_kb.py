"""ConceptKB: alias matching rules on synthetic cards, then the shipped concepts.jsonl
(real-world positives and everyday-English false positives)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge.kb import CONCEPTS_PATH, ConceptKB, load_cards  # noqa: E402


def _raw(cid, aliases, mishearings=None, kind="term"):
    return {"id": cid, "concept": cid, "kind": kind, "aliases": aliases,
            "mishearings": mishearings or {}, "plain_definition": "p", "analogy": "a"}


def _kb(tmp_path, *raws):
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in raws), encoding="utf-8")
    return ConceptKB.load(path)


def ids(kb, text):
    return [h.card.id for h in kb.match(text)]


# -- matching rules -------------------------------------------------------------

def test_plural_and_separator_variants(tmp_path):
    kb = _kb(tmp_path, _raw("hook", ["web-hook"]), _raw("scale", ["auto-scaling"]))
    for text in ("we used webhooks", "a web hook fired", "the web-hooks", "Webhook"):
        assert ids(kb, text) == ["hook"], text
    for text in ("autoscaling", "auto scaling", "Auto-Scaling"):
        assert ids(kb, text) == ["scale"], text


def test_whole_word_only(tmp_path):
    kb = _kb(tmp_path, _raw("loop", ["loop"]), _raw("cache", ["cache"]))
    assert ids(kb, "human-in-the-loop review") == []
    assert ids(kb, "cachet and cacheable") == []


def test_acronym_is_case_sensitive_and_matches_spelled_out_forms(tmp_path):
    kb = _kb(tmp_path, _raw("rag", ["RAG"]), _raw("sso", ["SSO"]))
    assert ids(kb, "wipe it with a rag") == []
    assert ids(kb, "a RAG pipeline") == ["rag"]
    for text in ("we set up S.S.O. with Okta", "S S O", "S-S-O for staff", "SSOs"):
        assert ids(kb, text) == ["sso"], text


def test_one_hit_per_card_in_first_mention_order(tmp_path):
    kb = _kb(tmp_path, _raw("a", ["alpha", "al"]), _raw("b", ["beta"]))
    hits = kb.match("beta then alpha then al then beta")
    assert [(h.card.id, h.text) for h in hits] == [("b", "beta"), ("a", "alpha")]


def test_contained_hit_of_other_card_is_dropped_equal_span_kept(tmp_path):
    kb = _kb(tmp_path, _raw("stream", ["Kafka Streams"]), _raw("bus", ["Kafka"]),
             _raw("p", ["precision and recall"]), _raw("r", ["precision and recall"]))
    assert ids(kb, "we used Kafka Streams") == ["stream"]
    assert ids(kb, "Kafka Streams, and Kafka for events") == ["stream"]  # first mention wins
    assert ids(kb, "precision and recall") == ["p", "r"]


def test_case_cards_are_never_matched(tmp_path):
    kb = _kb(tmp_path, _raw("story", ["dashboard"], kind="case"))
    assert ids(kb, "the dashboard") == []
    assert kb.get("story").kind == "case"


def test_mishearings_are_hints_not_triggers(tmp_path):
    kb = _kb(tmp_path, _raw("idem", ["idempotent"], {"item potent": "idempotent"}),
             _raw("rag", ["RAG"], {"rag": "RAG"}))
    text = "we made the consumer item potent"
    assert ids(kb, text) == []
    assert kb.mishearing_hints(text) == {"item potent": "idempotent"}
    assert kb.mishearing_hints("a RAG pipeline") == {}      # already canonical
    assert kb.mishearing_hints("a rag pipeline") == {"rag": "RAG"}


@pytest.mark.parametrize("bad, msg", [
    ("{not json", "invalid JSON"),
    (json.dumps({"id": "x"}), "missing fields"),
    (json.dumps(_raw("x", [], kind="story")), "kind must be"),
    (json.dumps(_raw("x", [])) + "\n" + json.dumps(_raw("x", [])), "duplicate ids"),
])
def test_load_rejects_bad_files(tmp_path, bad, msg):
    path = tmp_path / "bad.jsonl"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        load_cards(path)


# -- shipped concept cards --------------------------------------------------------

@pytest.fixture(scope="module")
def kb():
    if not CONCEPTS_PATH.exists():  # not committed (gold-workbook text): build it locally
        pytest.skip("run techbridge/data/build_kb.py to create concepts.jsonl")
    return ConceptKB.load()


def test_shipped_cards_shape(kb):
    terms = [c for c in kb.cards if c.kind == "term"]
    assert len(kb.cards) == 100 and len(terms) == 90
    assert all(c.aliases for c in terms)
    assert all(not c.aliases for c in kb.cards if c.kind == "case")


def test_no_alias_claimed_by_two_cards_unless_intended(kb):
    owners: dict[str, set[str]] = {}
    for c in kb.cards:
        for a in c.aliases:
            owners.setdefault(a.lower(), set()).add(c.id)
    shared = {a: o for a, o in owners.items() if len(o) > 1}
    assert shared == {"precision and recall": {"precision", "recall"}}


@pytest.mark.parametrize("text, expected", [
    ("So I built a RAG pipeline on pgvector with a reranker",
     ["retrieval-augmented-generation", "embedding-search"]),
    ("we moved the monolith to micro services and set up autoscaling",
     ["microservices", "autoscaling"]),
    ("I made the Kafka consumers idempotent so replays wouldn't double charge",
     ["event-driven-architecture", "idempotent-requests"]),
    ("we did S.S.O. through Okta and RBAC on top", ["single-sign-on", "role-based-access-control"]),
    ("our p99 latency dropped after we added Redis", ["network-latency", "caching"]),
    ("we tracked precision and recall on a golden set",
     ["precision", "recall", "evaluation-dataset"]),
    ("canary releases behind feature flags, then rollbacks if the SLO burned",
     ["staged-rollout", "deployment-rollback", "service-level-objectives"]),
])
def test_shipped_positives(kb, text, expected):
    assert ids(kb, text) == expected


@pytest.mark.parametrize("text", [
    "I recall that my manager wanted it done by Friday",
    "I wiped the desk with a rag",
    "we shipped from the warehouse in Sydney",
    "it took a big chunk of the quarter",
    "I was on call and got paged twice",
])
def test_shipped_everyday_english_is_not_a_term(kb, text):
    assert ids(kb, text) == []
