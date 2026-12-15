# Live interpreter: data flow and boundaries

One process (`gui.py` or the console `app.py`) runs one `InterpreterPipeline`
session at a time. Model servers are separate processes the app starts and
owns. `techbridge/` is a separate product that reuses the capture code and the
ASR factory; it is not described here.

## Stages

```text
system audio (WASAPI loopback) ─► AEC ─► AutoGain ─┬► preview ASR (CPU nemo-80ms) ─► live English line
                                                   └► final ASR (Confucius) ─► final ─┬► correct + translate (local LLM) ─► Chinese line, TTS
                                                                                       ├► meeting assistant (local LLM) ─► verdict
                                                                                       └► interview lane ─► cloud answer
microphone ─► AutoGain ─► final ASR (Confucius) ─► final ─► correct + translate ─► "me" line, context for both lanes
```

| Stage | Input | Output | Runs on |
|---|---|---|---|
| Capture | audio device | `AudioChunk(seq, captured_at, samples)`, 100 ms, ~3 s queue per lane; oldest dropped when full | PortAudio callback |
| ASR lane (one per side) | chunks | partials (live line) and finals with a `segment_id`; a gap in `seq` resets the utterance | one worker thread per lane |
| Final ASR | utterance audio (energy endpoint: 0.9 s of chunks quieter than max(0.004 RMS, 3× the quietest chunk of the last 5 s); 18 s cap). Decoded only once Silero VAD v5 (CPU, every chunk) has heard speech in it; an utterance without speech is dropped undecoded | text; partial re-decodes every ≥0.6 s of audio, a fresh whole-window decode at the end | Confucius on our llama-server (default), or Cohere Transcribe 2 in our transcribe.cpp worker process |
| Interpretation | final text + both sides' recent finals + glossary + background | `{corrected, translation}` (JSON mode); provisional translations of partials when `speculative` | local LLM on our llama-server |
| Meeting assistant | finals of the other side, batched | intent + reply hints, or 【无需回应】 | local LLM |
| Interview lane | other-side finals the assistant did not mark 【无需回应】 (or the local judge's YES without the assistant) | a streamed 3–6 line answer + Chinese note | cloud model (`ekb/runtime/direct*`), experience files as the prompt prefix |
| TTS | translations | speech on the output device; dropped when older than 6 s | Kokoro, CPU |
| Meeting log | every final, translation, verdict, answer, status | `logs/meeting-*.log`, one line per event | caller's thread, flushed per line |

Every model request has an output cap and a timeout. The local LLM has two
slots, so one speculative request cannot hold up a final one.

## Sessions and servers

- `start()` opens a session; every worker belongs to it. Callbacks from a
  worker of a finished session are dropped, and its model clients cannot start
  or reach servers of the next session (`owned_procs.generation()`).
- A `start()` that fails part-way stops what it had started and re-raises; the
  GUI then also ends the model servers.
- `stop()` waits 3 s in total for workers, then abandons stuck ones. The GUI's
  Stop then ends every server the app started (`owned_procs.stop_owned()`).
- Servers are started only by `bootstrap.ensure_server()`: one per model, on a
  random local port, loaded once even when both lanes ask at the same time, and
  killed if it does not come up. A Windows job object ends them with the app,
  also on a crash.
- The Cohere engine is a worker process too (`interpreter.transcribe_worker`,
  one per weight file, shared by both lanes, pipes instead of a port): it is
  owned the same way and also ends when the last recognizer closes, which
  `stop()` does. transcribe.cpp does not free all GPU memory when a model is
  closed inside a process. A crashed worker is restarted once; one that does
  not answer in 15 s is ended and the window dropped.
- The loopback pause is counted (`pipeline.Hold`): every player that must not
  be heard as the other side holds it, and it lifts when the last one lets go.
- The ASR recognizer warms up with one request before capture starts. A lost
  connection is retried once after restarting the server; a timeout is not.

## Safety nets

- Idle stop: when the other side has not finished a sentence for
  `idle_stop_min` (10 min), the front-end stops the session (GUI) or exits
  (console). Only the other side counts: the mic also hears the room.
- A final in which the recognizer is looping (≥20 words, ≤25 % distinct) is
  dropped and logged.
- 诊断 lines in the meeting log: an ASR call over 1.5 s, a lane reading audio
  more than 2 s after capture (and when it catches up), the first final of each
  lane, failed provisional work. The screen never shows them.

## Front-ends

Both front-ends take the pipeline's callbacks; worker threads call them, so the
GUI only queues `(kind, args)` and a 50 ms Tk tick applies them (`_ev_<kind>`;
a failing handler is logged to `logs/gui-errors.log` and the tick goes on).

| GUI part | Fed by | Shows |
|---|---|---|
| Header | Start/Stop, session state | state, session clock, four switches in three groups — 对方: 朗读译文; 我: 识别我说的话; 辅助: 会议助手, 面试 — each with a hover note, locked while running; 设置 |
| Timeline (`ui/timeline.py`) | finals, translations, partials, provisional translations of both lanes | one block per final in the order spoken: speaker and time, source, `原:` raw ASR when corrected, translation with latency; my lines indented. Translations attach by `segment_id`; unfinished speech is a live block per lane at the bottom |
| Answer panel (`ui/answer_panel.py`) | interview `answer_start/delta/answer`, assistant analyses | only while assistant or interview is on; page 回答 (question, outline, note, model and timings; header cue "对方在问你" while streaming) and page 分析 |
| Settings window (`ui/settings.py`) | user | devices, ASR/preview/mic ASR models, translation model, interview model and material, the user's name; glossary, background and material folder |

Settings and switches are saved to `config/gui-settings.json` (one JSON
object, the fields of `ui.settings.Settings`). A saved value that is no longer
offered falls back to the default; a broken file is ignored. The console
front-end prints finals and translations only.

## Boundaries

- Audio never leaves the machine. Text leaves it only in interview mode: the
  question, recent dialogue and the experience files go to the chosen cloud
  model.
- Model weights are addressed by registry key (`C:\Users\46025\work\models`);
  `config/models.yaml` lists what this project uses.
