# Live Interpreter — real-time speech translation for system audio

**English** | [中文](README.zh-CN.md)

Captures whatever your computer is playing (WASAPI loopback) and interprets it
in real time — English speech in, live subtitles + Chinese translation out,
optionally spoken aloud via TTS.

Fully local. No cloud APIs, no WSL, no PyTorch, zero compilation on Windows.

## Architecture

```
System audio (speaker loopback, PyAudioWPatch, auto-gain)
   → ASR: Confucius4-R2T2 finals (llama.cpp, GPU) + sherpa-onnx streaming preview (dual-engine, see below)
   → Translation (local LLM on llama-server, glossary-aware, fixes ASR errors)
   → Bilingual TTS (sherpa-onnx kokoro-multi-lang-v1_1) → speakers
```

- **English → Chinese.** The other side is always taken to speak English (the
  ZH → EN and auto-direction modes were removed on 2026-12-15). Your own mic
  lane still detects its language per sentence: say it in Chinese and it is
  translated into English.
- **Switchable ASR models** (GUI settings, "识别对方"). Benchmarked on real YouTube
  clips (`bench_asr.py`, removed 2026-12-15, see git history; pseudo-reference = offline Parakeet-TDT-0.6B-v3):

  | Model | Avg WER on real clips | Caption update interval | Role |
  |---|---|---|---|
  | confucius | **best of every engine on human-truth speech**: 9.4% WER on 320 ESB meeting/call/podcast/read utterances vs 12.1% for the parakeet-semi lane (see the shoot-out below); punctuated, cased, numerals | ~0.5s append-only partials, ~0.2s per final | **Default** finals engine for both lanes since 2026-09-26. Youdao Confucius4-R2T2 (2B, Q8_0 GGUF) through an auto-started llama-server; needs an NVIDIA GPU (~2.5GB VRAM) |
  | cohere-2b | Cohere Transcribe 2 (2B, Q8_0): 7.8% WER on the same 320 ESB utterances vs 9.6% for Confucius in the 2026-12-15 rerun (meetings 7.9% vs 13.1%); keeps disfluencies and backchannels Confucius drops; no output on non-speech | partials re-decode the window, ~0.3s per 18s window | **Optional** for either lane. transcribe.cpp (Vulkan) in its own worker process, ended on Stop; registry key `cohere-transcribe-2.0-q8_0-gguf`. See `docs/experiments/2026-12-15-new-models.md` |
  | parakeet-semi | best of the CPU engines (LibriSpeech 0%/2.1%; heavy accents ~4x better than any streaming engine) | ~850ms whole-sentence revisions | CPU fallback finals engine (no GPU needed); RTF ≈0.4 |
  | nemo-80ms | ≈37% | **~330ms** | Word-by-word feel |

  Removed on 2026-12-15, all measured worse (their code is in git history):
  nemotron3.5 320/560/1120ms (≈23–31%), nemo-480/1040ms (≈28–39%),
  zipformer-2023 (≈41%), whisper-semi (can't hold real time on the CPU,
  hallucinates on silence), Parakeet fp32 (no fix for int8's empty outputs),
  and the zh/en bilingual paraformer.

- **Dual-engine ASR (on by default)**: a fast *preview* engine (nemo-80ms,
  ~240ms word-by-word updates) drives only the gray live-caption line, while
  the *final* engine (confucius) produces the accurate, punctuated segments
  that feed translation. No single streaming model is both fast and
  accurate — the pair gets you both. The GUI setting "实时预览" switches or
  disables the preview engine.

- **Switchable translation models** (GUI setting "翻译模型" lists the
  installed models from `config.LLM_MODELS`; compare with `bench_translate.py`, which includes
  noisy ASR-style inputs). Verdicts from our bench:

  | Model | Size | Role |
  |---|---|---|
  | qwen3-4b-instruct-gguf | 2.5G | **Default**: best quality/speed/size balance; fixes ASR errors (clod→Claude) |
  | qwen3-14b-gguf | 9.3G | Highest quality (numbers, names, terms all correct) if you have the VRAM |
  | hy-mt2-1.8b-gguf | 1.9G | Translation-specialized (Tencent Hy-MT2); best pick for low-RAM machines |
  | qwen3-8b-gguf | 5.2G | Unreliable numbers ("four billion" mistranslated twice) — not recommended |
  | hy-mt1.5-7b-gguf | 4.6G | Previous-gen MT model, superseded by 4b-instruct / Hy-MT2 |

  Hunyuan/HY-MT models automatically get their official translation prompt and
  terminology-intervention format (detected by model name in `dialogue.py`).
  Warning: the HY-MT1.5-**1.8B** GGUFs produced corrupted output when tested under
  Ollama (template echo / hallucination) — use Hy-MT2 for a small MT model.

- **Speculative translation** (inspired by GPT-Live's speculative/authoritative
  dual view): while a sentence is still being spoken, the growing partial is
  provisionally translated and shown as a dim blue line that revises in place;
  the authoritative translation replaces it once the segment finalizes. Set
  `TranslatorConfig.spec_model` to a smaller model (e.g.
  `hy-mt2-1.8b-gguf`) for a two-tier draft+final setup. The model is
  pre-warmed at session start, so the first segment translates fast.

- **Meeting assistant (on by default)**: built for non-native speakers who
  need more than a literal translation. Each finalized segment is sent to the
  LLM together with a rolling window of recent transcript; a side panel shows:
  - **【意图】 (intent)** — what the speaker is actually driving at, including
    subtext, stance and tone;
  - **【提示】 (reply hints)** — when the segment invites a response
    (a question, a call-out, a request for opinion), 1-3 genuinely different
    high-level directions (agree & push forward / raise a concern / clarify
    first), each fully bilingual: the direction as a Chinese phrase plus its
    simple English wording, then 2-4 keywords each glossed in Chinese (e.g.
    `risk 风险`) — deliberately not full sentences, and vocabulary capped at
    everyday words the speaker can't misread or mispronounce; you compose
    your own reply around the keywords;
  - **【无需回应】 (no reply needed)** — when the speaker is just stating
    facts or clearly addressing someone else.

  **Speculative hints** (same idea as speculative translation): while the
  question is still being asked, the growing partial transcript is already
  being analyzed — a dim italic provisional hint revises in place, so the
  directions are usually on screen by the time the speaker stops talking;
  the authoritative analysis replaces it 2-4s later.

  Fill in "别人怎么称呼你" in the settings with the name colleagues call you (e.g.
  `Ximing`) so the assistant can tell a question aimed at *you* apart from
  one aimed at someone else.

  **Background file** (GUI settings "背景资料" button / `background.txt` in the repo
  root): before the meeting — or at any point during it — jot down the
  agenda, who's who, project state, and what you want out of this meeting.
  Saved edits apply from the next analyzed segment (same hot-reload
  mechanism as the glossary; `#` lines are comments). The assistant reads
  intent against this background and bends reply directions toward your
  stated goals — in testing, writing "avoid committing to a date" flipped
  all suggested replies from agreeing to risk-assessment-first.

  When the LLM falls behind the meeting, pending
  segments are coalesced into one analysis, so it always tracks the live
  discussion. Reuses the translation model by default (no extra VRAM);
  point `AssistantConfig.model` at a stronger model (e.g. `qwen3-14b-gguf`) for
  sharper intent reading. Switch off the "会议助手" chip in the header for pure interpreting;
  `--no-assist` in the console version.

- **Own-microphone lane (on by default)**: your lines join the other side's in
  one timeline, in the order spoken, indented and in violet. Your own speech
  goes through its own ASR instance; the corrected English plus its
  translation appear there, so
  you can glance at it to check you actually said what you meant. It is also written into the assistant's context tagged `[我]`, so
  when the other side speaks next the assistant reads it as a follow-up to
  *your* answer rather than a fresh question. The settings window picks
  the mic device and its ASR model (default confucius: it shares the one
  llama-server with the other side's lane, and only one side talks at a
  time, so the second instance is nearly free; pick parakeet-semi on a
  machine without a GPU). The mic is muted while TTS plays
  so your own synthetic voice is never transcribed. **Wear a headset**: an
  open mic also hears the speakers and would duplicate the other side into
  your own lines. Console: `--no-mic` / `--mic-device N`.

- **Speak for me (替我说)** was built and dropped: sentence-level delay of ~1.6 s
  after every sentence, and ~4% of sentences in the wrong voice. See
  `docs/experiments/2026-12-15-speak-for-me.md`.

- **Speech check**: a finals engine decodes an utterance only once Silero VAD
  v5 (2.3 MB, CPU) has heard a voice in it. Without it Confucius turns
  breathing, typing and hiss into invented sentences ("The first two were the
  first two to be released."). It costs the shortest backchannels: 6 of 320
  human clips, all 0.6–1.8 s.

- **Meeting log**: every session writes `logs/meeting-<start time>.log` —
  both lanes' finals, each translation (with the corrected source when the
  interpreter changed it), the assistant's verdicts and the status lines, one
  tab-separated event per line with wall-clock time and offset — so a meeting
  can be reviewed afterwards (the GUI runs under `pythonw` and would
  otherwise leave nothing behind). Partials are not logged.
  `AppConfig.meeting_log_dir = ""` turns it off.

- **Dialogue-level interpreter (`DialogueInterpreter`)**: the two audio
  lanes no longer run a sentence translator each; they share one
  speaker-labelled conversation context:

  ```
  [OTHER] How would you handle an out-of-date SWMS?
  [ME]    for the swims I would first check who signed it off   <- raw ASR
  ```

  One inference per finalized utterance returns both the **corrected
  source** and the **translation** as strict JSON (llama-server's JSON mode
  constrains the decoder — no regex splitting). What ASR mishears most is
  exactly the proper nouns, acronyms and terms the other side just
  introduced; `swims -> SWMS` above is only recoverable because the
  previous turn is in view (measured 0.8s). Pronoun references and
  dropped subjects benefit the same way. Whether a correction happened is
  decided in code (case/punctuation-insensitive compare), not by the
  model; when it did, the raw ASR stays as a dim "原: ..." audit line.
  Fillers (um/uh) are stripped in code too. The meeting background file
  is fed to the interpreter as well, so in a construction interview
  "live site" is a building site, not a production server. The window is
  bounded by turns and characters (default 8 / 1500); the lock covers
  only inference + history append, and speculative partials read a
  snapshot and infer outside it. MT-only models (HY-MT) can't correct,
  so they fall back to plain translation. The meeting assistant keeps its
  own independent context and prompt.

- **Glossary** (GUI settings "词表" button / `glossary.txt`): two kinds of line. `term = 译文` forces terminology in translations (rule: keep proper nouns and acronyms in English and let the Chinese gloss them, e.g. `RAG = RAG（检索增强生成）`). `heard -> canonical` (e.g. `steak holder -> stakeholder`, `post grass -> PostgreSQL`, `rack -> RAG`) lists ASR mishearings; matches are handed to the dialogue interpreter's correction step as *likely* fixes for the model to apply in context — never a blind replace, so a server rack stays a rack. This layer is often worth more than the translation table: the usual failure is not that Qwen doesn't know a word, it's that ASR broke it first. Matching is whole-word and case-insensitive (`log` no longer fires inside "technology"); only entries present in the segment are injected. Ships with an FDE / AI-engineering interview glossary (stakeholder comms, discovery, integration, RAG/agents/MCP, cloud, Microsoft, construction terms); deliberately omits generic single words (state / image / table / log) that would get forced into their technical sense. Original notes: one `source = target`
  entry per line; saving takes effect on the next segment, no restart. Spot a
  mistranslated term → add a line. General LLMs get it via prompt injection,
  HY-MT models via their official terminology format. Only entries matched in
  the current segment are injected, so translation stays fast. Tip: add common
  ASR mishearings (`clod = Claude`) to force corrections even with MT models.

- **Anti-feedback via digital AEC (default)**: instead of muting capture
  while TTS speaks (losing the programme audio underneath), the app
  subtracts its own known TTS waveform from the loopback capture —
  cross-correlation alignment + adaptive single-tap gain, ~-10dB residual,
  plus a pure-echo gate and a language filter as backstops. Only ~1s is lost
  per utterance (the alignment window) versus the whole utterance with
  gating. Verified: programme speech is transcribed *while* the interpreter
  talks over it. Disable with `--no-echo-cancel` (falls back to gating);
  AEC auto-disables when TTS plays on a separate device (`--tts-device`).

- **Audio-LLM one-step translation (experimented, archived)**: feeding audio
  slices straight into an omni model. Two rounds of evidence:
  llama.cpp b10437 (`bench_omni.py`, in git history) — audio path broken (Qwen2.5-Omni GGUF
  hears fragments, gemma-4-E4B crashes at init); transformers
  (`bench_omni_torch.py`, in git history; Qwen2.5-Omni-3B bf16) — hearing is fine, but 3B
  chat-contaminates transcripts, the refine mode parrots, and latency is a
  hardware-level dealbreaker: 1.5-13s per 15s slice on an RTX 5070 Ti, true
  for any ≤10B omni. Archived for live use; the cascade wins.

## ASR shoot-out: Youdao Confucius4-R2T2 vs the production lane (2026-09-26)

[Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2) is NetEase
Youdao's true-streaming ASR (a Qwen3-ASR-1.7B fine-tune with append-only
"longest stable prefix" output). Its streaming mode is vLLM-only (Linux), but
the official GGUF runs offline on Windows through llama.cpp — and unlike the
Omni models, llama.cpp's audio path for the Qwen3-ASR family is intact.

**Test set** (`esb_sample.py`): 320 human-transcribed utterances, 35 min, from
the Open ASR Leaderboard test sets — AMI meetings, Earnings-22 calls,
GigaSpeech, LibriSpeech-clean (80 each, sampled across the duration
distribution, capped per recording). Every lane gets the same AGC-conditioned
audio the live pipeline produces. **Verbatim** WER uses the Whisper English
normaliser on both sides; **fluent** WER additionally collapses repeats and
fillers on both sides (verbatim references keep "or or", "you know").

| corpus WER % | Confucius (alone) | Parakeet offline | Parakeet + 4B correction | **Production lane** (semi-streaming + AGC + correction) |
|---|---|---|---|---|
| AMI meetings | **12.1** | 13.3 | 15.3 | 20.0 |
| Earnings-22 | **14.2** | 15.3 | 14.8 | 17.0 |
| GigaSpeech | **10.7** | 10.9 | 11.0 | 11.3 |
| LibriSpeech-clean | **1.3** | 3.0 | 3.2 | 3.8 |
| **ALL (verbatim)** | **9.4** | 10.4 | 10.6 | 12.1 |
| **ALL (fluent)** | **8.1** | 9.7 | 9.9 | 11.1 |

Confucius vs production: 95% cluster-bootstrap CI on ALL is [−4.3, −1.2]
(significant), also significant on AMI and LibriSpeech. Q8_0 GGUF scores
within 0.2 pt of f16. Compute: Confucius 0.03 s per audio second on the GPU
(whole-utterance), production semi-streaming 0.31 s/s on CPU.

Findings:
1. **Confucius alone beats the current ASR + LLM-correction lane on every
   subset**, by the most on meeting speech, and its output is already
   punctuated, cased and number-normalised.
2. **The 4B correction step fixes ≈0 real errors** on general speech and costs
   1–2 pt on meetings (rewrites, de-duplication penalised by verbatim
   references). Its designed value — cross-channel term context — is not
   measurable on isolated utterances.
3. **Production-lane defect**: the semi-streaming Parakeet path is ~2 pt worse
   than whole-utterance Parakeet (6.6 pt on AMI) and produced *no final at all*
   on 8 short, perfectly clear utterances. Root cause: Parakeet int8 returns an
   empty string on certain input waveforms (reproducible; ×4 gain or a
   different window cures it); the semi-streaming windows (pre-roll + zero
   padding) hit that mode more often. The pipeline's AGC is what keeps the
   rest working.

Reproduce: `esb_sample.py` (writes `testclips/esb/`), then
`bench_confucius.py [--quant f16|Q8_0] [--skip-llm]`; per-utterance output in
`testclips/esb/results_<quant>.jsonl`. Model files are registry keys
`confucius4-r2t2-{f16,q8_0,mmproj}-gguf`; llama-server is expected at
`<workspace>\shared\llama.cpp-b11193`.

**Outcome — in production since 2026-09-26.** `confucius` is the default
finals engine for both lanes (`interpreter/asr_confucius.py`). R2T2's native
streaming ("longest stable prefix": the transcript only ever grows) exists
only in its vLLM backend, so it is emulated over llama-server: every ~0.5 s
the utterance audio so far is re-sent with the committed transcript as an
assistant prefill and a 12-token budget; all but the last word of the reply
are committed (the edge word is often cut mid-way and closed with a spurious
period). Finals are a fresh whole-utterance decode (~0.2 s on the GPU), the
same path the numbers above measured; the language is forced through the
prefill (`language English<asr_text>`). The app starts its own llama-server
on demand (a random local port, never one it didn't start; `-np 2`: one slot
per lane, ~2.5 GB VRAM), warms it up with one request before capture starts,
and ends it on Stop or exit. Endpointing, the 18 s window cap and the empty-final rescue
cascade are shared with the Parakeet semi-streaming engine.

## Fresh install (after cloning)

Requirements: Windows 10/11, Python 3.10+ (3.13 verified). Zero compilation,
no PyTorch/WSL required.

```bat
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script creates `.venv` and installs dependencies, downloads the
sherpa-onnx ASR/TTS models (~2GB, incl. the parakeet-semi CPU fallback), the
llama.cpp CUDA build (~0.5GB, into `..\shared\llama.cpp-b11193` when a
`..\shared` workspace exists, else `libs\llama.cpp`), the Confucius4-R2T2
Q8_0 GGUF + audio projector (~2.4GB)
and the default translation model Qwen3-4B-Instruct (~2.5GB GGUF). Other
candidate models from the tables above can be downloaded on demand. Machines
without an NVIDIA GPU: pick `parakeet-semi` as 识别对方 in the settings (and as 识别我
for the mic lane).

## Usage

GUI — the two commands are equivalent (both auto-attach the `.venv`
dependencies and start the local models when needed):

```bat
run_gui.bat          :: double-click, no console window
python gui.py        :: bare system python works too
```

One dark window. The header holds the state and session clock, four
switches (spoken translation, my microphone, meeting assistant, interview)
and Start/Stop; devices, models, interview material and your name are in
设置 (settings), remembered in `config/gui-settings.json`. Below is one
timeline of both sides: who and when, the source line, and the translation
in large blue type with its latency; unfinished speech shows at the bottom in
gray italics. With the assistant or interview mode on, a right-hand panel
shows the answer outline (it turns amber with "对方在问你" when a question is
for you) and the assistant's analysis, on two pages. Stop also ends the model
servers this app started, freeing the GPU; the next start reloads them.

CLI:

```bat
run.bat                 :: full mode (subtitles + speech)
run.bat --no-tts        :: subtitles only (lowest latency, never interrupts)
run.bat --list-devices  :: list capture/playback devices
run.bat --capture-device 5 --tts-device 8   :: pick devices manually
run.bat --model qwen3-14b-gguf              :: switch translation model
```

The translation model loads in the background after start (a few seconds);
after that, expect a translation ~1–2s after each sentence ends.

## Layout

```
gui.py             Tkinter GUI (no extra dependencies)
app.py             CLI entry point
interpreter/       modules: pipeline / capture / ASR / translation / TTS / display
models/            ASR, TTS and LLM models (when there is no shared model store)
libs/llama.cpp/    llama-server for Confucius4-R2T2 and the local LLM (or ..\shared\llama.cpp-b<N>)
selftest.py        offline self-test (ASR on bundled wavs + TTS synthesis)
bench_translate.py translation shootout (every installed model in config.LLM_MODELS)
make_refs.py       pseudo-references for testclips/ via offline Parakeet
testclips/         real YouTube test audio (fetched with yt-dlp, 16k mono)
```

## Tuning

`interpreter/config.py`:

- Endpointing sensitivity: `rule2_min_trailing_silence` (default 0.9s; lower
  = faster segments but choppier sentences)
- TTS voices: `en_speaker_id` / `zh_speaker_id` (kokoro v1.1 has 103 voices)
- TTS speed: `speed` (default 1.1 — slightly faster than source is standard
  practice for interpretation)
- Translation context depth: `history_size`
