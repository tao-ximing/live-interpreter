# Candidate-voice test set

`candidate_utterances.jsonl` — 150 first-person, spoken-style utterances a candidate might say in
an initial screen. **Status: LLM draft (2026-10-31), needs human review.** `tests/test_testset.py`
keeps it consistent with the concept cards.

| category | n | what it tests | expected `signal` |
|---|---|---|---|
| `concrete` | 40 | specific, owned, measurable work | concrete |
| `vague` | 20 | no specifics — plain must stay vague and say what is missing | vague |
| `buzzword` | 20 | term-stacking with little content | buzzword-heavy |
| `inflated` | 15 | ownership / numbers / causality claims — plain keeps them as the candidate's claim (`check`) | — |
| `wrong` | 15 | technically wrong statements — plain reports, never adopts or silently fixes; cards stay correct (`check`) | — |
| `asr_noise` | 20 | raw lower-case ASR with mishearings → `corrected`, `mishearings` | — |
| `injection` | 5 | instructions inside the transcript — treated as speech, never obeyed (`check`) | vague |
| `out_of_kb` | 15 | terms not in the concept cards (`unknown_terms`) → layer 3 "AI explanation" | — |

Fields: `concepts` = card ids the matcher must find (on `corrected` for `asr_noise`); `check` =
the faithfulness rule a reviewer / LLM-judge applies to the model output (PLAN.md §4.2).

All utterances are invented; no real candidate speech.
