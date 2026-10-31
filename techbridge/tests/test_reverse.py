"""Reverse direction on a fake backend: parsing, caps, KB cards for known directions, errors."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge.backends import BackendError, ChatResult  # noqa: E402
from techbridge.kb import ConceptKB  # noqa: E402
from techbridge.reverse import translate  # noqa: E402


class Fake:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.user = reply, error, None

    def complete(self, messages, on_delta=None, json_mode=True, max_tokens=None):
        self.user = messages[1]["content"]
        if self.error:
            raise self.error
        return ChatResult(text=json.dumps(self.reply), ttft_s=0, total_s=0, usage={})


def kb(tmp_path):
    card = {"id": "obs", "concept": "Observability", "kind": "term", "aliases": ["alerting"], "related": [],
            "weak_aliases": [], "context": [], "veto": [], "mishearings": {}, "plain_definition": "seeing inside",
            "analogy": "a"}
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(card), encoding="utf-8")
    return ConceptKB.load(p)


def test_translate_parses_caps_and_links_known_cards(tmp_path):
    reply = {"need": "Know when the site is slow.",
             "directions": [{"term": "alerting", "why": "tells someone"}, {"term": "dashboard", "why": "see it"},
                            {"term": "x", "why": "y"}, {"term": "too many", "why": "dropped"}, {"why": "no term"}],
             "questions": ["Who?", "How slow?", "How often?", "Fourth is dropped"]}
    fake = Fake(reply)
    out = translate(fake, kb(tmp_path), "  The site gets slow and nobody notices.  ",
                    history=[("CANDIDATE", "earlier context")])
    assert out.said == "The site gets slow and nobody notices."
    assert [t for t, _ in out.directions] == ["alerting", "dashboard", "x"]
    assert len(out.questions) == 3
    assert out.cards == (("Observability", "seeing inside"),)
    assert "<<<\nThe site gets slow and nobody notices.\n>>>" in fake.user and "earlier context" in fake.user


def test_translate_reports_backend_errors(tmp_path):
    out = translate(Fake(error=BackendError("offline")), kb(tmp_path), "anything")
    assert out.error == "offline" and out.need is None and out.directions == ()
