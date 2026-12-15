"""Console front-end for the live interpreter (English system audio -> Chinese).

Pipeline: WASAPI loopback capture -> streaming bilingual ASR (sherpa-onnx)
-> local LLM translation (llama-server) -> bilingual TTS playback (Kokoro).
"""
import argparse
import dataclasses
import sys
import threading

from interpreter.bootstrap import ensure_deps

ensure_deps()  # allow running with bare system python (deps live in .venv)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from interpreter.audio_capture import list_devices
from interpreter.config import EN_ASR_MODELS, AppConfig, TranslatorConfig
from interpreter.display import ConsoleDisplay
from interpreter.pipeline import InterpreterPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time English -> Chinese interpreter for system audio")
    p.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    p.add_argument("--no-tts", action="store_true", help="subtitles only, no spoken output")
    p.add_argument("--capture-device", type=int, default=None, help="loopback device index")
    p.add_argument("--tts-device", type=int, default=None, help="output device index for TTS")
    p.add_argument("--model", type=str, default=None, help="local LLM, a registry key (see config.LLM_MODELS)")
    p.add_argument("--asr", choices=list(EN_ASR_MODELS), default=None, help="finals engine (default: config)")
    p.add_argument("--no-mic", action="store_true", help="don't transcribe your own microphone")
    p.add_argument("--mic-device", type=int, default=None, help="WASAPI input device index")
    p.add_argument(
        "--no-assist", action="store_true",
        help="disable the meeting assistant (intent analysis + reply hints)",
    )
    p.add_argument(
        "--interview", action="store_true",
        help="interview mode: answer the other side's questions from ekb/experience via Gemini/DeepSeek",
    )
    p.add_argument(
        "--interview-model", default=None,
        help="model for interview answers, e.g. gemini-3.5-flash or deepseek-flash (default: config)",
    )
    p.add_argument(
        "--no-mute-during-tts", action="store_true",
        help="keep capturing while TTS speaks (use when TTS plays on another device)",
    )
    p.add_argument(
        "--no-echo-cancel", action="store_true",
        help="disable AEC and gate (mute) capture while TTS speaks instead",
    )
    return p.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig(
        en_asr_model=args.asr or AppConfig.en_asr_model,
        enable_tts=not args.no_tts,
        enable_assistant=not args.no_assist,
        enable_interview=args.interview,
        enable_mic=not args.no_mic,
        mic_device_index=args.mic_device,
        mute_capture_during_tts=not args.no_mute_during_tts,
        echo_cancel=not args.no_echo_cancel,
        capture_device_index=args.capture_device,
        tts_output_device_index=args.tts_device,
    )
    if args.model:
        cfg = dataclasses.replace(
            cfg, translator=dataclasses.replace(TranslatorConfig(), model=args.model)
        )
    if args.interview_model:
        cfg = dataclasses.replace(
            cfg, interview=dataclasses.replace(cfg.interview, model=args.interview_model)
        )
    return cfg


def main() -> None:
    args = parse_args()
    if args.list_devices:
        print(list_devices())
        return

    cfg = build_config(args)
    display = ConsoleDisplay()
    done = threading.Event()

    pipeline = InterpreterPipeline(
        cfg,
        on_partial=display.partial,
        on_final=display.final_source,
        on_translation=display.translation,
        on_mic_final=display.mic_final,
        on_mic_translation=display.mic_translation,
        # Console has a single partial line (used by ASR); finals only here.
        on_assist=lambda t, s, is_final: display.assist(t, s) if is_final else None,
        on_answer=display.answer,
        on_status=lambda msg: display.info(f"[info] {msg}"),
        on_idle=lambda s: done.set(),  # the call is over: exit, freeing the GPU
        speculative=False,  # provisional translations/analysis are never printed
    )
    error = pipeline.check_backend()
    if error:
        display.info(f"[error] {error}")
        return

    pipeline.start()
    display.info("[ready] interpreting live audio — Ctrl+C to quit\n")
    try:
        done.wait()  # workers do everything; wait for Ctrl+C or the idle stop
    except KeyboardInterrupt:
        display.info("\n[exit] shutting down ...")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
