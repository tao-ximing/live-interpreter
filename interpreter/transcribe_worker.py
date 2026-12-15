"""A transcribe.cpp model in its own process (started by asr_transcribe).

    python -m interpreter.transcribe_worker <model.gguf>

Its own process because transcribe.cpp (Vulkan) does not give all GPU memory
back when a model is closed: a second load and close in one process left
0.5 GB, a live session 1.1 GB (2026-12-15). Ending the process always does.

Protocol, stdin/stdout:
  out, once: {"ready": true} after the model is loaded and warmed up, or {"error": "..."}
  in:  one JSON line {"n": <samples>, "language": "en"}, then n float32 samples
       (16 kHz mono, little-endian)
  out: one JSON line {"text": "...", "truncated": false} or {"error": "..."}
"""
import json
import os
import sys

import numpy as np

MODEL_RATE = 16000


def _read_exact(stream, n: int) -> bytes | None:
    chunks, left = [], n
    while left:
        b = stream.read(left)
        if not b:
            return None
        chunks.append(b)
        left -= len(b)
    return b"".join(chunks)


def _decode(session, errors, audio: np.ndarray, language: str) -> dict:
    try:
        return {"text": session.run(audio, language=language).text.strip(), "truncated": False}
    except errors.OutputTruncated as e:
        partial = getattr(e, "partial_result", None)
        return {"text": (partial.text if partial is not None else "").strip(), "truncated": True}
    except Exception as e:  # noqa: BLE001 - reported to the client, the worker goes on
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> None:
    # The protocol gets a private copy of stdout; anything native code prints
    # to fd 1 goes to stderr instead of corrupting it.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: dict) -> None:
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")

    try:
        import transcribe_cpp

        model = transcribe_cpp.Model(sys.argv[1])
        session = model.session()
        session.run(np.zeros(MODEL_RATE, dtype=np.float32), language="en")  # graph setup
    except Exception as e:  # noqa: BLE001 - the client shows it
        send({"error": f"load failed: {type(e).__name__}: {e}"})
        return
    send({"ready": True})

    inp = sys.stdin.buffer
    while True:
        line = inp.readline()
        if not line:
            break  # client closed stdin: done
        req = json.loads(line)
        raw = _read_exact(inp, int(req["n"]) * 4)
        if raw is None:
            break
        audio = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        send(_decode(session, transcribe_cpp.errors, audio, req.get("language", "en")))
    session.close()
    model.close()


if __name__ == "__main__":
    main()
