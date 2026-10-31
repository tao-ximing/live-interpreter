"""Draft TechBridge's own card texts — the knowledge base the app ships (PLAN §3, §4.1).

    .venv/Scripts/python.exe -m techbridge.data.draft_cards            # all cards
    .venv/Scripts/python.exe -m techbridge.data.draft_cards --only caching,new:mcp

The gold workbook's wording is not redistributed: for every term card in concepts.jsonl the
model writes a NEW plain-English definition and analogy for a recruiter (it sees the gold
definition only as a fact check, and is told not to reuse its wording), plus a few card renames
the reviews asked for. NEW_CARDS adds the concepts the reviews split out of existing cards.
Output: data/cards.jsonl — same schema as concepts.jsonl, source "llm-draft", every card
`reviewed: false` until a human approves it. Entries already in cards.jsonl are kept unless
--force, so approved edits are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..backends import GEMINI_FLASH, ChatBackend
from ..explainer import parse_json
from ..faithfulness import _TOKEN
from ..settings import get_api_key

HERE = Path(__file__).resolve().parent
GOLD = HERE / "concepts.jsonl"
OUT = HERE / "cards.jsonl"

RENAMES = {
    "network-latency": "Latency and response time",
    "etl-pipeline": "ETL / ELT data pipelines",
    "throughput-bottleneck": "Throughput and bottlenecks",
    "model-drift": "Model and data drift",
    "cache-invalidation": "Cache freshness and invalidation",
    "retry-with-backoff": "Retries and backoff",
    "api-authentication": "API authentication and authorization",
    "client-side-rendering": "Client-side rendering",
}

# (id, concept, aliases, related) for concepts split out of existing cards by the reviews.
NEW_CARDS = [
    ("fine-tuning", "Fine-tuning", ["fine-tuning", "fine-tuned", "fine-tune", "finetune"], ["LoRA", "PEFT"]),
    ("mcp", "Model Context Protocol (MCP)", ["MCP", "Model Context Protocol", "MCP server"], []),
    ("human-oversight", "Human oversight (human-in-the-loop)", ["human in the loop", "HITL"], []),
    ("agent-evaluation", "Agent and model evaluation", ["evals", "agent evals", "agent evaluation", "eval harness"], []),
    ("llm-as-a-judge", "LLM-as-a-judge", ["LLM-as-a-judge", "LLM judge"], []),
    ("circuit-breaker", "Circuit breaker", ["circuit breaker"], []),
    ("dead-letter-queue", "Dead-letter queue", ["dead-letter queue", "DLQ"], []),
    ("payment-integration", "Payment integration", ["payment gateway", "payment integration"], ["Stripe", "Adyen", "Braintree"]),
    ("pci-dss", "PCI DSS", ["PCI DSS", "PCI compliance", "PCI"], []),
    ("abac", "Attribute-based access control (ABAC)", ["ABAC", "attribute-based access control"], []),
    ("identity-provider", "Identity provider", ["identity provider", "IdP"], ["Okta", "Azure AD", "Entra ID", "Auth0", "SAML", "OIDC", "OpenID Connect"]),
    ("siem", "SIEM (security monitoring)", ["SIEM"], ["Splunk"]),
    ("key-management", "Key management (KMS / HSM)", ["KMS", "key management service", "HSM"], []),
    ("waf", "Web application firewall (WAF)", ["WAF", "web application firewall"], []),
    ("redis", "Redis", [], ["Redis"]),
    ("databricks", "Databricks", [], ["Databricks"]),
    ("server-side-rendering", "Server-side rendering (SSR)", ["SSR", "server-side rendering", "hydration"], []),
    ("single-page-application", "Single-page application (SPA)", ["SPA", "single-page app", "single-page application"], []),
    ("monolith", "Monolith", ["monolith", "monolithic"], []),
    ("service-mesh", "Service mesh", ["service mesh"], ["Istio", "Linkerd"]),
    ("blue-green-deployment", "Blue-green deployment", ["blue-green", "blue-green deployment"], []),
    ("feature-flags", "Feature flags", ["feature flag", "feature toggle", "dark launch"], ["LaunchDarkly"]),
    ("proof-of-concept", "Proof of concept (POC)", ["proof of concept", "POC"], []),
    ("mvp", "Minimum viable product (MVP)", ["MVP", "minimum viable product"], []),
    ("sla-sli", "SLA and SLI", ["SLA", "SLI", "service level agreement", "service level indicator"], []),
    ("hybrid-search", "Hybrid search", ["hybrid search"], []),
    ("reranking", "Reranking", ["reranking", "reranker", "re-ranking"], []),
    ("exactly-once", "Exactly-once processing", ["exactly-once", "exactly once"], []),
    ("openapi", "OpenAPI / Swagger", ["OpenAPI", "Swagger"], []),
    ("kubernetes", "Kubernetes", ["Kubernetes", "K8s"], ["Helm"]),
    ("containers", "Containers (Docker)", ["containerised", "containerized", "container image"], ["Docker"]),
    ("infrastructure-as-code", "Infrastructure as code", ["infrastructure as code", "IaC"], ["Terraform", "Pulumi", "CloudFormation"]),
    ("ci-cd", "CI/CD", ["CI/CD", "continuous integration", "continuous delivery", "CI pipeline"], ["GitHub Actions", "Jenkins", "Argo CD", "GitLab CI"]),
]

PROMPT = """You write short glossary cards that help a NON-technical tech recruiter follow a candidate.
For the concept given, write in plain English, in your own words:
"definition": one or two sentences (max 40 words) on what it is and why a team would use it. No jargon; if one technical word is unavoidable, explain it in the same sentence.
"analogy": one short everyday comparison starting "It's like".
If a REFERENCE definition is given, use it only to check the facts. Do not reuse its wording or sentence structure.
Return JSON: {"definition": "...", "analogy": "..."}"""


def _shared_phrase(a: str, b: str, n: int = 6) -> bool:
    """True when the draft copies a run of n words from the reference (we want new wording)."""
    wa = [w.lower() for w in _TOKEN.findall(a)]
    wb = " ".join(w.lower() for w in _TOKEN.findall(b))
    return any(" ".join(wa[i:i + n]) in wb for i in range(len(wa) - n + 1))


def draft(backend: ChatBackend, concept: str, reference: str | None) -> dict:
    user = f"CONCEPT: {concept}" + (f"\nREFERENCE (facts only): {reference}" if reference else "")
    for _ in range(3):
        out = parse_json(backend.complete([{"role": "system", "content": PROMPT}, {"role": "user", "content": user}],
                                          max_tokens=300).text)
        if reference is None or not _shared_phrase(out.get("definition", ""), reference):
            return out
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated ids (new cards as new:<id>)")
    ap.add_argument("--force", action="store_true", help="redraft entries already in cards.jsonl")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    key = get_api_key()
    if not key:
        raise SystemExit("No Gemini API key.")
    existing = {}
    if OUT.exists():
        existing = {c["id"]: c for c in map(json.loads, OUT.read_text(encoding="utf-8").splitlines()) if c}
    gold = [json.loads(ln) for ln in GOLD.read_text(encoding="utf-8").splitlines() if ln.strip()]
    only = set(args.only.split(",")) if args.only else None
    jobs: list[tuple[dict, str | None]] = []
    for c in gold:
        if c["kind"] != "term" or (only and c["id"] not in only):
            continue
        base = {k: v for k, v in c.items() if k not in ("technical", "business_value", "risk", "acceptance_check")}
        base["concept"] = RENAMES.get(c["id"], c["concept"])
        jobs.append((base, c["plain_definition"]))
    for cid, concept, aliases, related in NEW_CARDS:
        if only and f"new:{cid}" not in only:
            continue
        jobs.append(({"id": cid, "concept": concept, "kind": "term", "domain": "added", "aliases": aliases,
                      "related": related, "weak_aliases": [], "context": [], "veto": [], "mishearings": {},
                      "source_url": ""}, None))
    jobs = [(b, r) for b, r in jobs if args.force or b["id"] not in existing]
    backend = ChatBackend(GEMINI_FLASH, key)

    def one(job: tuple[dict, str | None]) -> dict:
        base, ref = job
        out = draft(backend, base["concept"], ref)
        return {**base, "plain_definition": out["definition"].strip(), "analogy": out["analogy"].strip(),
                "source": "llm-draft", "reviewed": False}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for card in pool.map(one, jobs):
            existing[card["id"]] = card
            print(f"{card['id']}: {card['plain_definition']}")
    ids = [c["id"] for c in gold if c["kind"] == "term"] + [c[0] for c in NEW_CARDS]
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for cid in ids:
            if cid in existing:
                f.write(json.dumps(existing[cid], ensure_ascii=False) + "\n")
    print(f"{OUT}: {sum(cid in existing for cid in ids)} cards")


if __name__ == "__main__":
    main()
