# Changelog

Data formats, behaviour, and decisions that were reversed. Routine refactors
and small fixes are in `git log`.

## Unreleased

### Behaviour
- An utterance in which Silero VAD v5 hears no voice is no longer decoded.
  Confucius used to answer noise (breathing, typing, hiss) with invented
  sentences, most often "The first two were the first two to be released."
  (25 times in the logs since 2026-11-05). On 320 human-transcribed clips 314
  still pass; the 6 lost are 0.6–1.8 s backchannels. Without the model file
  (`silero-vad`, setup.ps1 fetches it) a lane falls back to energy alone and
  says so.
- 替我说 (my speech to the meeting in English, in my cloned voice, via
  Voicemeeter) was built and removed the same day: the whole sentence + ~1.6 s
  of delay, and ~4% of sentences in another voice. Why, and when it could come
  back: `docs/experiments/2026-12-15-speak-for-me.md`.
- English → Chinese only: the ZH → EN and auto-direction modes are gone
  (`AppConfig.lang_mode`, `AppConfig.asr`, the console's `--lang`). The
  console version, which defaulted to auto, now runs English → Chinese like
  the GUI. A Chinese sentence on the other side's lane is always dropped as
  TTS echo. The mic lane still translates Chinese into English.
- Recognition choices are confucius, cohere-2b, parakeet-semi (CPU) and the
  nemo-80ms preview. Removed, all measured worse: zipformer-2023,
  nemo-480/1040ms, nemotron3.5 320/560/1120ms, whisper-semi (and the
  faster-whisper dependency), parakeet-semi-fp32, the bilingual paraformer. A
  saved GUI choice of a removed engine falls back to the default; an unknown
  engine name now stops Start with a message instead of silently using
  zipformer.
- A sentence now ends over background noise. The endpointer counted a chunk as
  silence only below a fixed 0.004 RMS; AutoGain lifts room noise above that,
  and then the sentence ran to the 18 s cap. A chunk is now silence below
  max(0.004, 3× the quietest chunk of the last 5 s). Replayed as one session
  per set (320 clips): sentences never closed 28 → 4, steady noise heard as
  speech 7/8 → 0/6 clips (clicks and a chime still are). A steady sound is no
  longer speech, even a loud one.
- Cohere Transcribe 2 (2B) is selectable for both lanes (`cohere-2b`). It runs in
  its own worker process; Confucius stays the default. See
  `docs/experiments/2026-12-15-new-models.md`.
- New GUI. One timeline holds both sides in the order spoken (it was one column
  per side); the translation is the large line. The answer outline and the
  assistant's analysis share a right-hand panel on two pages, shown only while
  one of those modes is on, and the panel says when a question is for the
  user. Devices and models moved from two toolbar rows into a settings window.
  Mode switches cannot change during a session (they used to apply at the next
  Start without saying so on screen).
- GUI settings and switches are remembered between runs.
- Hy-MT3-1.8B is selectable as the translation model. It is not the default:
  on 97 lines of a real interview it made 10 meaning errors against the 4B's
  5, because it cannot fix recognition errors from context (2026-12-15 tests,
  `docs/experiments/2026-12-15-new-models.md`).
- The app stops by itself when the other side has said nothing for 10 minutes
  (`idle_stop_min`; the GUI stops the session and frees the GPU, the console
  exits). After one interview the app ran on for 27 minutes and transcribed
  videos into the log.
- The ASR server is always one the app started itself, on a random port. A
  server already running on 8091 is no longer used, and `AsrConfig.server_port`
  is gone. Both lanes wait for the same load instead of racing to start one.
- The ASR warms up with one request before capture starts (the first request
  pays for the resampler and GPU graph setup).
- An ASR request times out after 15 s instead of 60 s and is not retried; only
  a lost connection is retried once.
- A final in which the recognizer is looping is dropped (seen live: 320 words,
  4 distinct).
- After Stop and Start, a worker left over from the earlier session can no
  longer start a model server.
- A failed Start stops what it had started; the GUI also ends the model
  servers.
- Stop waits 3 s in total, not 3 s per worker.
- Slow partial decodes are now spaced out for Confucius too (its own `_decode`
  bypassed the throttle).
- Interview mode: the dialogue history sent to the cloud model holds what the
  user actually said after each question (mic lane), not the suggested answer;
  the suggestion is used only when the mic heard nothing. At most 6 exchanges
  are kept.
- Interview mode with the meeting assistant on no longer warms up the unused
  local judge.
- Stop closes the interview provider (Gemini deletes its prompt cache).
- The console version no longer runs provisional translation or analysis,
  which it never printed.

### Data formats
- Meeting log: new `面试` lines (question, answer, note, model, time to first
  word and to the end), new `诊断` lines (timings and recognition faults), and
  `助手` lines end with the analysis latency, e.g. `(0.5s)`.
- Provisional-work failures moved from `状态` to `诊断`.
- New file `config/gui-settings.json`: the GUI's settings and switches, one
  JSON object with the fields of `ui.settings.Settings`. Not in git.

## v0: 2026-12-02 baseline

The state after the move to llama-server; everything before is in `git log`.

- Local LLM (translation, meeting assistant, interview judge) runs on the app's
  own llama-server, one per model, random port, two slots, 12288 tokens of
  context, `-cram 0`, `-ngl auto`. Ollama is no longer used by the interpreter.
  Measured against Ollama on the same 40 lines: start 3.8 s vs 9.3 s, median
  final translation 0.22 s vs 0.38 s, translations near-identical.
- Every LLM call has an output cap: one uncapped speculative request once
  blocked everything for 30 s.
- `-cram 0` on both servers: llama-server otherwise kept up to 8 GB of old
  prompts in RAM (LLM 8.1 → 2.9 GB, ASR 4.6 → 2.3 GB, same speed and text).
- Interview answers: the experience files go straight to a cloud model, which
  answers in 3–6 spoken lines. The earlier retrieve/plan/generate path in
  `ekb/runtime` is no longer used live.
- The 4B local model is good enough for translation and fixing ASR errors, not
  for deciding whether a question is for the user (14/14 questions caught, but
  8–10 of 34 non-questions too).
