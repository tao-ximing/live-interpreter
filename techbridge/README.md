# TechBridge

Live plain-English explanations of what a technical candidate says, for a non-technical recruiter
on a Zoom / Teams call. Plan, decisions and status: [PLAN.md](PLAN.md).

```
call audio ──► speech recognition ──► term cards (instant, reviewed list)
                                  └─► one model call: plain report · AI explanations · specificity · a question to ask
```

## Run it (development, from the repository root)

```bash
uv pip install --python .venv/Scripts/python.exe -r techbridge/requirements.txt
```

Command line, no window (Gemini key: one saved from the app, else `GEMINI_API_KEY` / `GOOGLE_API_KEY` from the
process, user or system environment; the app asks only when none is found and shows it masked). It drives the
running app when there is one, else a private engine; JSON out. Guide for AI agents: [CLI.md](CLI.md).

```bash
.venv/Scripts/python.exe -m techbridge.cli explain "We made the Kafka consumers idempotent"
.venv/Scripts/python.exe -m techbridge.cli --backend local explain --summary "first answer" "second answer"
```

Installed: `%LOCALAPPDATA%\TechBridge\engine\engine.exe cli ...` (same commands).

Desktop app with the dev engine (Rust toolchain + Node needed once):

```bash
cd techbridge/app && npm install && npx tauri dev
```

UI in a normal browser instead: run `python -m techbridge.engine.server` with `TECHBRIDGE_TOKEN=devtoken
TECHBRIDGE_PORT=8765`, serve `techbridge/app/ui` and open `index.html#port=8765&token=devtoken`.

Replay a recording through the real engine (no sound is played; prints events and a CPU / RAM / VRAM table):

```bash
.venv/Scripts/python.exe -m techbridge.engine.replay_run testclips/podcast.wav --backend gemini-flash
```

## Test and evaluate

```bash
.venv/Scripts/python.exe -m pytest techbridge/tests
.venv/Scripts/python.exe -m techbridge.eval.run_eval --backend gemini-flash --judge
```

The test set is `eval/candidate_utterances.jsonl` ([eval/README.md](eval/README.md)); reports land in `eval/reports/`.

## Build the installer

```bash
powershell -File techbridge/packaging/build.ps1 -Jobs 2
```

Builds `engine.exe` (PyInstaller, no model weights) and the NSIS installer
`techbridge/app/src-tauri/target/release/bundle/nsis/TechBridge_0.1.0_x64-setup.exe`. On first run the app
offers the downloads in `data/downloads.json` into `%LOCALAPPDATA%\TechBridge\models` (verified by SHA-256).
Instead of downloading, "I have the files…" / Settings → Models imports a folder or zip the user already has
(e.g. the workspace `models/asr`): files are matched by name + size, checked by SHA-256, and hard-linked into the
store when on the same drive (no extra disk), else copied.
Once installed, Settings → Models shows the model in use. "Change model…" swaps the local LLM for any `.gguf`
file (checked for the GGUF header; remembered as `local_gguf` in settings.json, untested models are labelled
"your file"); "Use the default" goes back to Qwen3-4B. Speech recognition is fixed to the shipped sherpa-onnx models.
The installer is unsigned for the pilot: Windows SmartScreen shows "More info → Run anyway".

## Data

| file | what | shipped |
|---|---|---|
| `data/cards.jsonl` | the app's term cards in our own words (LLM draft, unreviewed) — `data/draft_cards.py` | yes |
| `data/aliases.yaml` | how each term is recognised (synonyms / related / weak + context) | via cards |
| `data/concepts.jsonl` | cards built from the gold workbook — local only, unclear licence (`data/build_kb.py`) | no |
| `eval/candidate_utterances.jsonl` | 185-sentence candidate-voice test set | no |

Settings, the saved key (Credential Manager), feedback (👍/👎) and optional transcripts live under
`%LOCALAPPDATA%\TechBridge`.
