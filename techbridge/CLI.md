# TechBridge CLI — guide for AI agents

Drive TechBridge without the window: explain what a candidate said, run a call, get the summary,
change settings. Every command prints **JSON, one object per line** on stdout, and the exit code says
what happened. Read this page once; `--help` on any command has the same options.

## Run it

| Where | Command prefix |
|---|---|
| Installed app | `"%LOCALAPPDATA%\TechBridge\engine\engine.exe" cli` (the installer's default folder) |
| This repository | `.venv\Scripts\python.exe -m techbridge.cli` (from the repository root) |

Below, `tb` stands for either prefix. `tb docs` prints this guide (it also sits next to `engine.exe` as
`CLI.md`); it is the only command whose output is not JSON, and it needs no engine.

## Which engine it talks to

- **The running app**, when there is one. Anything you do shows up in the user's window (an `explain`
  appears as a turn in the feed; `start`/`stop` flip its button). The app writes
  `%LOCALAPPDATA%\TechBridge\engine.json` with its port and token; the CLI reads it. Never print or
  copy the token.
- **A private engine** otherwise: started for this one command and shut down after it. It uses the
  saved settings (backend, job description) but no window sees it, and it remembers nothing between
  commands. Put lines that belong to one conversation in **one** `explain` call.

`--engine auto` (default) picks the app if it answers, else private. `--engine app` refuses to run
without the app; `--engine private` never touches it. `--backend gemini|local` (before the command)
forces a private engine with that model, without saving the choice — use it to compare models.

## Commands

| Command | What it does | Prints |
|---|---|---|
| `status` | state of the engine | `state` (+ `"engine": "app"\|"private"`) |
| `explain TEXT...` | treat each argument as a finished candidate utterance; wait for its explanation | one `explained` or `skipped` per line |
| `explain --summary TEXT...` | the same, then the call summary | ... then `summary` |
| `explain --speaker recruiter TEXT` | recruiter line, kept as context for later turns | `skipped` |
| `summary` | notes for the hiring manager from everything said so far | `summary` |
| `reverse TEXT` | customer mode: what a non-technical request means for engineers | `reversed` |
| `start` / `stop` | listen to the call audio / stop (**app only**) | `status` lines, then `state` |
| `watch` | stream live events (**app only**); `--types final,explained`, `--seconds 60`, `--count N` | events |
| `set ...` | change saved settings (the app uses them too) | `state` |
| `model PATH` | use another local `.gguf` (`model default` goes back) | `state` |
| `devices` | audio devices with their numbers | `devices` |
| `send JSON --wait TYPES` | raw protocol command (see `engine/server.py`), for anything not above | the reply |

`explain` reads stdin, one utterance per line, when no text is given. `set` options:
`--backend gemini|local`, `--jd TEXT` (`--jd ""` clears), `--jd-file PATH`, `--mic on|off`,
`--transcript on|off`, `--call-device N|default`, `--mic-device N|default`.

## Output you will see

- `explained`: `plain` (the plain-English version — the main product), `cards` (reviewed term cards:
  `concept`, `definition`), `new_terms` (`[term, AI explanation]` pairs not in the reviewed list),
  `follow_up` (a question the recruiter could ask), `signal` (`concrete`/`vague`/`buzzword-heavy`, Gemini
  only; `null` on the local model), `corrected` (speech-recognition fixes), `instant_cards` (cards shown
  before the model answered), `queue_s`, `session_tokens`. `plain` can be empty when the faithfulness
  check held the rewrite back (`faithfulness.ok` is false).
- `skipped`: the line was too short or small talk (`"reason"`), or a recruiter line. It still counts
  as context.
- `summary`: `markdown` with `##` sections (Experience described, Technologies mentioned, Not covered /
  worth asking).
- `state`: `running`, `backend`, `has_key` / `key_source` / `key_hint` (the key itself is never
  shown), `local_available`, `local_model`, `speech_ready`, `settings` (incl. `job_description`).
- `error`: `{"type": "error", "text": ...}` — the text is meant for a person; pass it on as is.

## Exit codes

| Code | Meaning | What to do |
|---|---|---|
| 0 | done | — |
| 1 | the engine answered with an `error` | read `text` (e.g. no API key, no model, bad setting) |
| 2 | bad arguments, or an app-only command without the app | fix the command |
| 3 | no engine: app not running (`--engine app`) or a private engine failed to start | open the app, or see `%LOCALAPPDATA%\TechBridge\cli-engine.log` |
| 4 | timed out waiting for the model | retry with `--timeout`; a cold local model can take a minute |

## Recipes

```bat
:: Is it set up? (key, local model, speech model)
tb status

:: Explain two answers from one interview, then summarise them together
tb explain --summary "I built a RAG bot for support" "We chunked policy docs into a vector store"

:: Same, on the local model, without changing the user's saved backend
tb --backend local explain "We made the Kafka consumers idempotent"

:: Prepare a call in the app, then follow it
tb set --jd-file job.md
tb --engine app start
tb watch --types explained --seconds 600
tb --engine app stop
tb summary
```

## Rules for agents

- `start` listens to the user's real call audio. Only start or stop a call when the user asked for it.
- `set` and `model` change the user's saved settings. Say what you changed. To try a different model
  without changing anything, use `--backend` instead.
- The CLI cannot set or show the API key. TechBridge finds it in `GEMINI_API_KEY` / `GOOGLE_API_KEY`, or
  the user saves one in the app.
- Explanations describe what the candidate *said*; they are not a judgement of the candidate. Keep that
  framing when you report them.
