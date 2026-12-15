"""Central configuration for the live interpreter pipeline."""
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

TTS_MODEL_DIR = MODELS_DIR / "kokoro-multi-lang-v1_1"


@dataclass(frozen=True)
class AsrConfig:
    # "nemo_transducer" (sherpa-onnx streaming), "offline_transducer"
    # (Parakeet re-decoding a window), "confucius" (llama-server) or
    # "transcribe_cpp" (worker process).
    kind: str = ""
    encoder: str = ""   # sherpa-onnx engines: model files
    decoder: str = ""
    joiner: str = ""
    tokens: str = ""
    num_threads: int = 4
    sample_rate: int = 16000
    # Endpoint rules (seconds of trailing silence that finalize a segment)
    rule1_min_trailing_silence: float = 2.4   # silence with no decoded text
    rule2_min_trailing_silence: float = 0.9   # silence after some decoded text
    rule3_min_utterance_length: float = 18.0  # hard cap on utterance length
    # kind="confucius" (llama-server backed): registry keys of the text GGUF
    # and the audio projector, forced language; the app starts its own server
    # on a random port (bootstrap.ensure_server). kind="transcribe_cpp": the
    # model's registry key and language (asr_transcribe, a worker process).
    model_key: str = ""
    mmproj_key: str = ""
    language: str = ""


def _sherpa(dirname: str, kind: str, suffix: str = "") -> AsrConfig:
    d = MODELS_DIR / dirname
    return AsrConfig(
        kind=kind,
        encoder=str(d / f"encoder{suffix}.onnx"),
        decoder=str(d / f"decoder{suffix}.onnx"),
        joiner=str(d / f"joiner{suffix}.onnx"),
        tokens=str(d / "tokens.txt"),
    )


# English recognizers, selectable in the GUI settings. Engines measured worse
# (zipformer-2023, nemo-480/1040ms, nemotron-3.5, whisper-semi, Parakeet fp32)
# and the zh/en bilingual paraformer were removed on 2026-12-15; their
# benchmarks are in README and git history.
EN_ASR_MODELS: dict[str, AsrConfig] = {
    # Live partial line (preview engine, CPU): word-by-word, 80 ms chunks.
    "nemo-80ms": _sherpa("sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms", "nemo_transducer"),
    # Semi-streaming: offline Parakeet re-decoding a rolling window. The CPU
    # fallback for finals (no NVIDIA GPU), and TechBridge's packaged engine.
    "parakeet-semi": _sherpa("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "offline_transducer", ".int8"),
    # Youdao Confucius4-R2T2 over llama-server (GPU): best accuracy of every
    # engine on human-truth meeting/call speech (bench 2026-09-26: ALL 9.4%
    # vs 12.1% for the Parakeet production lane), punctuated + cased output,
    # append-only streaming partials, ~0.2 s per final. Q8_0 == f16 quality.
    "confucius": AsrConfig(
        kind="confucius",
        model_key="confucius4-r2t2-q8_0-gguf",
        mmproj_key="confucius4-r2t2-mmproj-gguf",
        language="English",
    ),
    # Cohere Transcribe 2 (2B, Q8_0) on transcribe.cpp in a worker process, GPU
    # (Vulkan). Bench 2026-12-15: 7.8 % WER vs Confucius 9.6 % on the same 320
    # human-transcribed clips, 7.9 % vs 13.1 % on meetings; faster per final.
    # Optional until it has run live (docs/experiments/2026-12-15-new-models.md).
    "cohere-2b": AsrConfig(
        kind="transcribe_cpp",
        model_key="cohere-transcribe-2.0-q8_0-gguf",
        language="en",
    ),
}


# Local LLMs offered in the GUI (registry keys); only the installed ones are listed.
LLM_MODELS = (
    "qwen3-4b-instruct-gguf", "qwen3-1.7b-gguf", "qwen3-8b-gguf", "qwen3-14b-gguf",
    "hy-mt1.5-7b-gguf", "hy-mt2-1.8b-gguf", "hy-mt3-1.8b-gguf",
)


@dataclass(frozen=True)
class TranslatorConfig:
    # Registry key of a GGUF run on our own llama-server (bootstrap.ensure_llm).
    # bench_translate.py verdict: best quality/size/speed balance; fixes ASR
    # errors (clod->Claude). qwen3-14b-gguf = higher quality; hy-mt2-1.8b-gguf
    # = low memory.
    model: str = "qwen3-4b-instruct-gguf"
    # Speculative (provisional) translation of unfinished partials. Empty
    # string = use `model`. Point this at a smaller model (e.g.
    # "hy-mt2-1.8b-gguf"; it gets its own server) for a two-tier draft+final setup.
    spec_model: str = ""
    temperature: float = 0.2
    timeout_s: float = 30.0
    # DialogueInterpreter window: speaker-labelled turns from BOTH sides,
    # bounded by turn count and total characters (a cheap token budget).
    history_turns: int = 8
    history_chars: int = 1500


@dataclass(frozen=True)
class AssistantConfig:
    """Meeting-assistant mode: intent analysis + reply-direction hints."""

    # Empty string = follow the translator model (already loaded, so
    # the assistant adds no extra model load). Point at a larger model (e.g.
    # "qwen3-14b-gguf") for sharper intent reading if you have the VRAM.
    model: str = ""
    # The participant's name(s) as others say it in the meeting (e.g.
    # "Ximing"). Lets the assistant tell "a question for you" apart from "a
    # question aimed at someone else". Empty = treat any direct question as
    # possibly aimed at you.
    user_name: str = ""
    # Low temperature: the needs-reply / no-reply boundary call must be
    # consistent; hint variety matters less than judgment stability.
    temperature: float = 0.2
    timeout_s: float = 60.0
    context_segments: int = 12  # rolling transcript window given as context
    min_chars: int = 12         # skip segments too short to carry intent


@dataclass(frozen=True)
class InterviewConfig:
    """Interview mode: answer the other side's questions directly from the experience
    files (ekb/experience/*.md + recent dialogue -> model). No retrieval or validator;
    the reader judges the answer, helped by the Chinese note under it."""

    # "gemini-3.5-flash" (~1.6 s to first word, explicit prefix cache) or
    # "deepseek-flash" (~0.9 s to first word, automatic prefix cache, thinking off).
    model: str = "deepseek-flash"
    # Optional file with the job description / company for this interview; goes into
    # the cached prefix so the model leans towards the relevant experiences.
    session_file: str = ""
    # Local model (registry key) that decides "is this a question for me" with a single
    # YES/NO token; "" = the translator model, which is already resident.
    judge_model: str = ""
    # The judge returns 1.0 / 0.0; kept as a threshold so a probabilistic judge
    # can be swapped in without touching the lane.
    question_min_p: float = 0.6
    min_chars: int = 15         # too short to be an interview question
    context_segments: int = 6   # recent other-side turns shown to the question detector


@dataclass(frozen=True)
class TtsConfig:
    model: str = str(TTS_MODEL_DIR / "model.onnx")
    voices: str = str(TTS_MODEL_DIR / "voices.bin")
    tokens: str = str(TTS_MODEL_DIR / "tokens.txt")
    data_dir: str = str(TTS_MODEL_DIR / "espeak-ng-data")
    dict_dir: str = str(TTS_MODEL_DIR / "dict")
    lexicon: str = ",".join([
        str(TTS_MODEL_DIR / "lexicon-us-en.txt"),
        str(TTS_MODEL_DIR / "lexicon-zh.txt"),
    ])
    num_threads: int = 4
    en_speaker_id: int = 0   # af_maple (English female)
    zh_speaker_id: int = 3   # first Chinese female voice
    speed: float = 1.1


@dataclass(frozen=True)
class AppConfig:
    # The other side speaks English and is translated into Chinese (the
    # zh->en and auto-direction modes were removed on 2026-12-15). The mic
    # lane still detects its language per sentence: Chinese -> English.
    # Default (2026-09-26): Confucius4-R2T2 finals over llama-server (GPU;
    # beat the Parakeet lane on every human-truth subset) + nemo-80ms fast
    # preview + speculative LLM translation. CPU fallback: parakeet-semi.
    en_asr_model: str = "confucius"
    # Dual-engine: a second fast ASR renders the live partial line (word-by-
    # word feel) while en_asr_model produces the accurate finals that feed
    # translation. Empty string disables the preview engine.
    en_asr_fast_model: str = "nemo-80ms"
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    interview: InterviewConfig = field(default_factory=InterviewConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    # Interview mode: each finalized question from the other side is answered
    # by a cloud model from the experience files (ekb/experience/*.md, via
    # ekb.runtime.direct) and shown in the answer panel. Off by default: it is
    # a different situation from a meeting, and it sends text to the cloud.
    enable_interview: bool = False
    # Meeting-assistant mode: per finalized segment, explain the speaker's
    # intent in Chinese and suggest reply directions when a response is
    # expected. Runs alongside translation (same LLM by default).
    enable_assistant: bool = True
    enable_tts: bool = True
    mute_capture_during_tts: bool = True
    # Drop mic frames while our TTS plays (an open mic hears the speakers).
    # Turn off with a headset: then the mic never hears the TTS and muting it
    # only loses whatever you say while the interpreter talks.
    mute_mic_during_tts: bool = True
    # A translation that reaches the TTS lane later than this after its
    # utterance was finalized is shown as subtitle only, never spoken: the
    # listener needs what is being said now, not three sentences ago.
    tts_max_age_s: float = 6.0
    # Seconds of audio buffered between capture and ASR per lane. When the
    # ASR falls further behind, the OLDEST audio is dropped and the ASR
    # state reset (live captions want the newest audio, not all of it).
    audio_queue_s: float = 3.0
    # Subtract our own TTS from the capture (digital AEC) instead of gating
    # it. Falls back to a mute equivalent when alignment fails. Only applies
    # when TTS plays on the captured (default) device.
    echo_cancel: bool = True
    min_chars_to_translate: int = 2
    capture_device_index: int | None = None  # None = default speakers loopback
    # Microphone lane: transcribe + translate the user's OWN speech into a
    # separate pane, and feed it to the assistant as "[我]" context so it
    # knows what you just answered. Use a headset: an open mic also hears
    # the speakers and would duplicate the other side.
    enable_mic: bool = True
    mic_device_index: int | None = None  # None = default WASAPI input
    # Own ASR instance for the mic (any EN_ASR_MODELS key). "confucius"
    # shares the one llama-server (-np 2 slots) with the system-audio lane;
    # in a meeting only one side talks at a time. CPU fallback: parakeet-semi.
    mic_asr_model: str = "confucius"
    tts_output_device_index: int | None = None  # None = default output
    # Per-session transcript for post-meeting review (finals of both lanes,
    # translations, assistant verdicts, status), one file per start() under
    # <project>/<dir>/meeting-<start time>.log. "" disables it.
    meeting_log_dir: str = "logs"
    # Stop by itself when the other side has said nothing for this long: the
    # call is over and the app was left running (it once went on for 27
    # minutes, transcribing videos into the log). Only the other side counts:
    # the mic also hears the room. 0 disables it.
    idle_stop_min: float = 10.0
