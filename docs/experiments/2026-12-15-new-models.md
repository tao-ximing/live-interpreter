# 2026-12-15: Cohere Transcribe 2, SAVA, Hy-MT3-1.8B

Three models released in Nov–Dec 2026, measured against what the app runs now.
Nothing in the live pipeline changed because of these runs; Hy-MT3 was only
added to the translation model list.

Weights are in the model store under registry keys `cohere-transcribe-2.0-q8_0-gguf`,
`cohere-transcribe-2.0-nano-q8_0-gguf`, `sava-f16-gguf` and `hy-mt3-1.8b-gguf`.
Cohere and SAVA run on transcribe.cpp (`pip install transcribe-cpp`, Vulkan
backend on the RTX 5070 Ti), not llama-server.

## Recognition: Cohere Transcribe 2 vs Confucius (`bench_cohere.py`)

320 human-transcribed ESB clips (80 each of AMI meetings, Earnings-22,
GigaSpeech, LibriSpeech clean), all three fed the same AutoGain-conditioned
audio as the live lane. WER %, lower is better; CI = cluster bootstrap over
recordings of Cohere minus Confucius.

| | Cohere 2B | Cohere Nano | Confucius Q8_0 (now) |
|---|---:|---:|---:|
| all, verbatim | **7.82** (CI −2.88…−0.60) | 16.83 (one looping clip) | 9.56 |
| all, fluent | **7.21** (CI −1.72…−0.26) | 7.52 | 8.19 |
| AMI meetings, verbatim | **7.87** (CI −9.69…−1.72) | 66.70 | 13.11 |
| compute s per audio s | 0.014 | 0.008 | 0.021 |
| slowest clip | 0.62 s | 0.30 s | 0.40 s |
| load | 1.4 s | 0.3 s | 4.0 s |
| output on 8 non-speech clips | 0/8 | 1/8 (digital silence → "the, the, the …") | 0/8 |
| decoder looped to the cap | 0 | 1 | — |

Confucius drops whole stretches of speech ("I don't know, it's just it's um I
don't know, it's it's like…" → "I know it's like…") and invents words for
backchannels ("Mm-hmm" → "like a shell"); Cohere 2B keeps them. Nano matches 2B
on fluent WER but loops on silence and on one AMI clip: not safe without a guard.

### In the app (`cohere-2b`), replayed through the real pipeline

24 clips (12 AMI, 12 Earnings-22) played as one 337 s meeting with 1.5 s gaps,
in real time, through `InterpreterPipeline` (AutoGain, endpointer, nemo-80ms
preview, local 4B translation; mic lane on the same engine, fed silence).

| | Cohere 2B | Confucius |
|---|---:|---:|
| WER verbatim / fluent | 12.0 / 10.2 % | 12.3 / 9.3 % |
| AMI / Earnings-22 (verbatim) | 10.1 / 13.4 % | 9.8 / 14.1 % |
| start (models loaded) | 2.7 s | 3.2 s |
| GPU memory while running (whole card, with the 4B) | 9.48 GB | 9.73 GB |
| after Stop | back to the start (±5 MB) | back to the start (+50 MB) |
| final after the clip ends, median | 1.07 s | 1.14 s |
| translation latency, median | 0.29 s | 0.28 s |

On this sample the two are level; the clip-level advantage of the bench above
did not show up through the pipeline's segmentation. 24 clips are too few to
tell either way. Cohere first ran inside the app's process: after Stop that
process still held 1.1 GB (a second load and close in one process left
0.5 GB). It now runs in a worker process that Stop ends.

Open: Chinese (mic lane) and a real meeting.

## Turn detection: SAVA vs the energy endpointer (`bench_sava.py`)

Same clips, fed live-style: AutoGain, 0.1 s chunks, −60 dBFS noise floor.
SAVA uses Inworld's reference policy; the energy rule is the app's (RMS 0.004,
0.9 s of silence). "Closed" = the sentence is handed to the recognizer.

| | energy (now) | SAVA 0.9 | SAVA 0.98 |
|---|---|---|---|
| close after the last word, median (LibriSpeech, whole sentences) | 1.10 s | 0.26 s | 0.38 s |
| close after the last word, median (all) | 1.08 s | 0.34 s | 1.68 s |
| never closed within 2 s of silence | **60/320** (AMI 53/80) | 33 | 16 |
| closed before the last word | 9/320 | 101 | 40 |
| closed inside an inserted 1.2 s thinking pause | 179/206 | 88 | 59 |
| opens a sentence on 8 non-speech clips | 7/8 | 0/8 | 0/8 |
| CPU s per audio s | — | 0.023 | 0.023 |

The energy rule never closes 60 of 320 clips because AutoGain lifts the noise
floor above the silence threshold: a live defect, independent of SAVA. SAVA's
speech probability is the clear win (no false starts on noise); its
end-of-turn probability ends whole sentences 0.7–0.8 s sooner but splits more,
so it needs tuning together with a silence fallback before it can replace the
endpointer.

### Fix: the silence threshold follows the noise floor

A chunk is now silence below max(0.004 RMS, 3× the quietest chunk of the last
5 s) (`asr_semi.EnergyGate`). The table above gave every clip a fresh AutoGain,
which spends its first 1.4 s ramping up; the quiet low-gain chunks of that
ramp then set the floor for the whole 5–6 s clip. Live, one AutoGain runs for
the whole session, so the bench now replays each subset as one session (one
AutoGain, one gate):

| 320 clips, one session per subset | fixed 0.004 (before) | follows the floor (now) | SAVA 0.9 |
|---|---|---|---|
| never closed | 28 (AMI 28/80) | **4** (AMI 3/80) | 29 |
| close after the last word, median / p90 | 1.06 / 1.22 s | 1.04 / 1.10 s | 0.46 / 1.78 s |
| closed inside an inserted 1.2 s pause | 186/206 | 205/206 | 69/206 |
| closed before the last word | 15 | 27 | 84 |
| steady noise heard as speech (after 5 s) | 7/8 | 0/6 (clicks and chime still do) | 0/8 |

"Before the last word" rose because 0.9 s pauses inside a clip are now heard;
ending there is the rule. Cost: a steady sound, however loud, is no longer
speech.

## Translation: Hy-MT3-1.8B vs Qwen3-4B (`bench_mt_log.py`)

97 lines: the 87 finals of the 2026-12-01 interview before +11:00 plus the 10
stress lines of `bench_translate.py`, each model through the app's
`DialogueInterpreter` (4B: context + correction JSON; Hy-MT: plain MT prompt
with glossary). Judged blind by one rater (Claude), letters shuffled per line.

| | Qwen3-4B (now) | Hy-MT3-1.8B | Hy-MT2-1.8B |
|---|---:|---:|---:|
| lines with a meaning error | **5** | 10 | 13 |
| lines clearly the best | **11** | 3 | 1 |
| median / p90 latency | 0.18 / 0.55 s | 0.06 / 0.17 s | 0.05 / 0.16 s |

The 4B wins where context fixes the recognizer: "two or two seven" → 2027,
"clod" → Claude, "sparphone" → smartphone, and it keeps "Distinction". Hy-MT3
is better than Hy-MT2 and 3× faster than the 4B, but the 4B is already fast
enough. Keep the 4B.
