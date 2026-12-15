"""Compare translation models (en->zh) side by side, through the app's interpreter.

Usage: .venv\\Scripts\\python bench_translate.py [key1] [key2] ...
Keys are registry keys; defaults to every installed model in config.LLM_MODELS.
"""
import dataclasses
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from interpreter import owned_procs
from interpreter.bootstrap import llm_problem
from interpreter.config import LLM_MODELS, TranslatorConfig
from interpreter.dialogue import OTHER, DialogueInterpreter

# Mix of casual speech, tech jargon / new terms, idioms, and ASR-style
# unpunctuated run-on text — the real diet of this pipeline.
SENTENCES = [
    "the new model uses speculative decoding and kv cache quantization to "
    "cut inference latency by forty percent",
    "they raised a two hundred million series b at a four billion valuation "
    "which honestly feels a bit frothy",
    "if you look at the attention heads in the transformer you can see they "
    "specialize in different syntactic patterns",
    "we will ship the mvp first then iterate based on user feedback instead "
    "of boiling the ocean",
    # New-term stress tests: product names the base models may not know.
    "anthropic just shipped claude with a bigger context window and it "
    "absolutely crushes the benchmarks",
    "i asked claude to refactor the code and copilot to review it and "
    "honestly claude nailed it",
    "openai's sora can generate a full minute of video from a single prompt",
    # Noisy ASR-style input (verbatim from our streaming ASR on real clips):
    # unpunctuated, misrecognized words, truncations — the pipeline's real diet.
    "well this is him michailo federoff who has been sacked as defense "
    "minister by president selenski in his latest reshuffle",
    "there's a lot of elements about that interface that makes it increly "
    "pleasant that's fundamental to the experience of using a sparphone",
    "anthropic just shipped clod with a bigger context window and it "
    "absolutely crushes the benchmarks",
]


def main() -> None:
    models = sys.argv[1:] or [key for key in LLM_MODELS if llm_problem(key) is None]
    if not models:
        print("no models to compare; pass names as arguments")
        return

    # One model at a time: its server is stopped before the next one loads.
    results: dict[str, list[tuple[str, float]]] = {}
    for name in models:
        owned_procs.allow_start()
        tr = DialogueInterpreter(
            dataclasses.replace(TranslatorConfig(), model=name, timeout_s=180)
        )
        tr.warm_up()
        results[name] = []
        for sentence in SENTENCES:
            t0 = time.monotonic()
            try:
                out = tr.interpret(sentence, OTHER).translation
            except Exception as e:  # noqa: BLE001
                out = f"<failed: {e}>"
            results[name].append((out, time.monotonic() - t0))
        owned_procs.stop_owned()

    for i, sentence in enumerate(SENTENCES):
        print(f"\n[en] {sentence}")
        for name in models:
            out, dt = results[name][i]
            print(f"  {name:<44} ({dt:.1f}s) {out}")


if __name__ == "__main__":
    main()
