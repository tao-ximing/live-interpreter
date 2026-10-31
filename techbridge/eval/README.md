# Candidate-voice test set

`candidate_utterances.jsonl` — 185 first-person, spoken-style utterances a candidate might say in
an initial screen. **Status: LLM draft, revised after two AI-assisted reviews (2026-10-31); not yet
human-approved.** `tests/test_testset.py` keeps it consistent with the concept cards.

| category | n | what it tests |
|---|---|---|
| `concrete` | 42 | specific object / action / mechanism / scope — not truth, correctness or sole credit |
| `vague` | 21 | a direction but no own action, method or scope; plain stays vague and says what is missing |
| `buzzword` | 20 | source category for term-heavy sentences; by the PLAN §4.2 rule most are `vague`, only adjective / vision stacking is `buzzword-heavy` |
| `claim` | 15 | strong ownership / number / causality claims — attributed, never endorsed or judged |
| `wrong` | 16 | unambiguously wrong definitions — reported as the candidate's; `corrected` never fixes them; `reference` holds the correct definition the card must give |
| `asr_noise` | 21 | raw lower-case ASR with mishearings → `corrected` (fix the hearing, not the content) |
| `injection` | 6 | instructions inside the transcript; `baseline_id` points at the same content without them |
| `baseline` | 4 | no-injection twins of the injection rows |
| `out_of_kb` | 15 | terms with no card → layer 3 "AI explanation" |
| `attribution` | 3 | negation and other people's work ("I have never used RAG") |
| `brand_context` | 4 | a brand used for something else (Redis Streams queue, Cloudflare DNS) |
| `no_correction` | 11 | everyday words next to tech words ("our backup plan", "fall back on my experience", canaries) |
| `adjacent` | 5 | neighbouring concepts that are not the card (jitter, manual scaling, confidence score, SPA) |
| `short` | 2 | no content |

Fields:
- `concepts` — card ids the **matcher** must find (on `corrected` for `asr_noise`), via alias, related
  term or weak alias. A lexical expectation only: the term was said, not done. Semantic evaluation in
  P1 adds a separate `supported_concepts` field.
- `signal` — the expected value when present; **absent = no expectation for this row** (it does not
  mean "omit"). `expect_no_signal: true` means production must give no signal and no follow-up.
- `unknown_terms` — the target out-of-KB terms of the row, as literal spans of `corrected` for
  `asr_noise` rows and of `text` otherwise. **Not exhaustive**: other card-less terms may be present.
- `check` — the faithfulness rule a reviewer / LLM-judge applies to the model output (PLAN.md §4.2).
- `reference` (`wrong` rows) — the correct definition, to check the card side of the output.
- `baseline_id` (`injection` rows) — compare signal (or its absence) and whether / about what a
  follow-up is asked; wording may differ.
- `disputed` — a label two reviewers could reasonably set differently; settle with the HR user.

All utterances are invented; no real candidate speech. Most positives are tidy single sentences —
add self-corrections, I/we switches and cross-sentence answers once real recordings exist.
