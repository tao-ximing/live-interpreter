"""TechBridge from the command line - for AI agents, scripts and people who prefer a terminal.

Every command prints JSON, one object per line. It drives the running app when there is one (what
it does shows up in the window), else starts a private engine for the command. Guide: techbridge/CLI.md.

    python -m techbridge.cli docs           (the full guide - read it first)
    python -m techbridge.cli status
    python -m techbridge.cli explain "We made the Kafka consumers idempotent"
    engine.exe cli explain --summary "first answer" "second answer"      (installed app)

Exit codes: 0 ok · 1 the engine answered with an error · 2 bad arguments · 3 no engine · 4 timed out
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .backends import BACKENDS, ChatBackend
from .local_llm import local_backend
from .settings import get_api_key

OK, ENGINE_ERROR, USAGE, NO_ENGINE, TIMED_OUT = 0, 1, 2, 3, 4
QUICK_S = 30.0          # commands that only touch settings
MODEL_S = 180.0         # commands that wait for a model (a cold local model loads first)


def make_backend(name: str) -> ChatBackend:
    """A chat backend by BACKENDS name, outside the engine (eval and replay tools)."""
    if name == "local":                      # our own llama-server on a private port
        backend, err = local_backend()
        if backend is None:
            raise SystemExit(err)
        return backend
    cfg = BACKENDS[name]
    key = get_api_key() if cfg.base_url.startswith("https://") else None
    if cfg.base_url.startswith("https://") and not key:
        raise SystemExit("No Gemini API key: set GEMINI_API_KEY or store one from the app settings.")
    return ChatBackend(cfg, key)


# ---------------------------------------------------------------- output

def out(msg: dict) -> None:
    print(json.dumps(msg, ensure_ascii=False, default=str), flush=True)


def fail(text: str, code: int) -> int:
    out({"type": "error", "text": text})
    return code


def finish(reply: dict) -> int:
    out(reply)
    return ENGINE_ERROR if reply.get("type") == "error" else OK


# ---------------------------------------------------------------- commands

def cmd_status(client, args) -> int:
    reply = client.request({"cmd": "get_state"}, {"state"}, QUICK_S)
    return finish({**reply, "engine": client.source})


def cmd_start(client, args) -> int:
    """Start returns once the audio is open; print the status lines on the way (device, mic)."""
    client.send({"cmd": "start"})
    for msg in client.events(MODEL_S):
        kind = msg.get("type")
        if kind == "status":
            out(msg)
        elif kind in ("state", "error"):
            return finish(msg)
    return fail(f"the engine did not start listening within {MODEL_S:.0f} s", TIMED_OUT)


def cmd_stop(client, args) -> int:
    return finish(client.request({"cmd": "stop"}, {"state"}, QUICK_S))


def explain_one(client, text: str, speaker: str, timeout: float) -> int:
    """Submit one line; print its explanation (or why there is none)."""
    sub = client.request({"cmd": "submit_text", "text": text, "speaker": speaker}, {"submitted"}, QUICK_S)
    if sub.get("type") == "error":
        return finish(sub)
    seg, cards = sub["id"], []
    if not sub["explaining"]:
        for msg in client.events(1.0):          # the instant cards, if any, arrive right away
            if msg.get("type") == "cards" and msg.get("id") == seg:
                cards = msg["cards"]
                break
        why = "recruiter lines are context only" if speaker == "RECRUITER" else "too short to explain; kept as context"
        return finish({"type": "skipped", "id": seg, "text": text, "reason": why, "cards": cards})
    for msg in client.events(timeout):
        kind = msg.get("type")
        if kind == "cards" and msg.get("id") == seg:
            cards = msg["cards"]
        elif kind == "explained" and seg in msg.get("ids", []):
            return finish({**msg, "instant_cards": cards})
        elif kind == "error":
            return finish(msg)
    return fail(f"no explanation within {timeout:.0f} s", TIMED_OUT)


def cmd_explain(client, args) -> int:
    lines = args.text or [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    if not lines:
        return fail("nothing to explain: pass text or pipe lines on stdin", USAGE)
    speaker = args.speaker.upper()
    code = OK
    for line in lines:
        code = max(code, explain_one(client, line, speaker, args.timeout))
    if args.summary:
        code = max(code, finish(client.request({"cmd": "summary"}, {"summary"}, args.timeout)))
    return code


def cmd_summary(client, args) -> int:
    return finish(client.request({"cmd": "summary"}, {"summary"}, args.timeout))


def cmd_reverse(client, args) -> int:
    text = " ".join(args.text).strip() or sys.stdin.read().strip()
    return finish(client.request({"cmd": "reverse_text", "text": text}, {"reversed"}, args.timeout))


def cmd_set(client, args) -> int:
    msg: dict = {"cmd": "set_settings"}
    if args.set_backend:
        msg["backend"] = args.set_backend
    if args.jd is not None:
        msg["job_description"] = args.jd
    if args.jd_file:
        try:
            msg["job_description"] = Path(args.jd_file).read_text(encoding="utf-8")
        except OSError as e:
            return fail(f"cannot read {args.jd_file}: {e}", USAGE)
    for flag, key in (("mic", "enable_mic"), ("transcript", "save_transcript")):
        value = getattr(args, flag)
        if value is not None:
            msg[key] = value == "on"
    for flag, key in (("call_device", "loopback_device"), ("mic_device", "mic_device")):
        value = getattr(args, flag)
        if value is not None:
            msg[key] = None if value == "default" else int(value)
    if len(msg) == 1:
        return fail("nothing to change: see `set --help`", USAGE)
    return finish(client.request(msg, {"state"}, MODEL_S))


def cmd_model(client, args) -> int:
    path = "" if args.path == "default" else str(Path(args.path).resolve())
    return finish(client.request({"cmd": "set_local_model", "path": path}, {"state"}, MODEL_S))


def cmd_devices(client, args) -> int:
    return finish(client.request({"cmd": "list_devices"}, {"devices"}, QUICK_S))


def cmd_watch(client, args) -> int:
    kinds = set(args.types.split(",")) if args.types else None
    seen = 0
    for msg in client.events(args.seconds):
        if kinds is None or msg.get("type") in kinds:
            out(msg)
            seen += 1
            if args.count and seen >= args.count:
                break
    return OK


def cmd_send(client, args) -> int:
    try:
        msg = json.loads(args.json)
    except ValueError as e:
        return fail(f"not JSON: {e}", USAGE)
    if not isinstance(msg, dict) or "cmd" not in msg:
        return fail('send takes a JSON object with "cmd", e.g. {"cmd": "get_state"}', USAGE)
    if not args.wait:
        client.send(msg)
        return OK
    return finish(client.request(msg, set(args.wait.split(",")), args.timeout))


# ---------------------------------------------------------------- arguments

APP_ONLY = {"start", "stop", "watch"}        # meaningless on a private engine that exits with the command
GUIDE = Path(__file__).with_name("CLI.md")   # bundled with engine.exe too (packaging/engine.spec)


def cmd_docs() -> int:
    """The guide for AI agents, as plain Markdown (the one command that is not JSON and needs no engine)."""
    try:
        print(GUIDE.read_text(encoding="utf-8"), end="", flush=True)
    except OSError as e:
        return fail(f"cannot read the guide {GUIDE}: {e}", ENGINE_ERROR)
    return OK


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="techbridge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=("auto", "app", "private"), default="auto",
                    help="auto: the running app, else a private engine (default) · app: only the running app · "
                         "private: always a fresh engine that ends with the command")
    ap.add_argument("--backend", choices=("gemini", "local"),
                    help="model for a private engine, not saved (implies --engine private)")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub.add_parser("docs", help="print the guide for AI agents (Markdown; read it first)")
    sub.add_parser("status", help="engine state: running, backend, key, models, settings")
    sub.add_parser("start", help="start listening to the call (app only)")
    sub.add_parser("stop", help="stop listening (app only)")

    p = sub.add_parser("explain", help="explain what a candidate said, as if they had just said it")
    p.add_argument("text", nargs="*", help="one line per argument (default: one per line on stdin)")
    p.add_argument("--speaker", choices=("candidate", "recruiter"), default="candidate",
                   help="recruiter lines are kept as context, not explained")
    p.add_argument("--summary", action="store_true", help="also print the call summary afterwards")
    p.add_argument("--timeout", type=float, default=MODEL_S, help="seconds to wait per line (default 180)")

    p = sub.add_parser("summary", help="notes for the hiring manager from everything said so far")
    p.add_argument("--timeout", type=float, default=MODEL_S)
    p = sub.add_parser("reverse", help="customer mode: what a non-technical request means for engineers")
    p.add_argument("text", nargs="*")
    p.add_argument("--timeout", type=float, default=MODEL_S)

    p = sub.add_parser("set", help="change settings (saved, the app uses them too)")
    p.add_argument("--backend", dest="set_backend", choices=("gemini", "local"), help="saved model choice")
    p.add_argument("--jd", help="job description text ('' clears it)")
    p.add_argument("--jd-file", help="job description from a UTF-8 text file")
    p.add_argument("--mic", choices=("on", "off"), help="use the microphone as context")
    p.add_argument("--transcript", choices=("on", "off"), help="save a transcript of each call")
    p.add_argument("--call-device", help="call audio device number from `devices`, or 'default'")
    p.add_argument("--mic-device", help="microphone device number from `devices`, or 'default'")
    p = sub.add_parser("model", help="use another local .gguf model ('default' = the bundled one)")
    p.add_argument("path")
    sub.add_parser("devices", help="audio devices: call audio (loopback) and microphones")

    p = sub.add_parser("watch", help="print engine events as they happen (app only)")
    p.add_argument("--seconds", type=float, default=60.0, help="how long to watch (default 60)")
    p.add_argument("--types", help="only these event types, comma-separated (e.g. final,explained)")
    p.add_argument("--count", type=int, default=0, help="stop after this many events")

    p = sub.add_parser("send", help='raw protocol command, e.g. \'{"cmd":"get_state"}\' (engine/server.py)')
    p.add_argument("json")
    p.add_argument("--wait", help="reply types to wait for, comma-separated (default: do not wait)")
    p.add_argument("--timeout", type=float, default=MODEL_S)
    return ap


COMMANDS = {"status": cmd_status, "start": cmd_start, "stop": cmd_stop, "explain": cmd_explain,
            "summary": cmd_summary, "reverse": cmd_reverse, "set": cmd_set, "model": cmd_model,
            "devices": cmd_devices, "watch": cmd_watch, "send": cmd_send}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    args = parser().parse_args(argv)
    if args.command == "docs":
        return cmd_docs()
    from .client import EngineError, connect  # noqa: PLC0415 - keeps `--help` fast

    engine_backend = args.backend          # a private engine's model; `set --backend` is the saved one
    mode = "private" if engine_backend else args.engine
    if args.command in APP_ONLY and mode == "private":
        return fail(f"`{args.command}` needs the running app, not a private engine", USAGE)
    if args.command in APP_ONLY:
        mode = "app"
    try:
        client = connect(mode, engine_backend)
    except EngineError as e:
        return fail(str(e), e.code)
    try:
        return COMMANDS[args.command](client, args)
    except EngineError as e:
        return fail(str(e), e.code)
    except KeyboardInterrupt:
        return fail("interrupted", ENGINE_ERROR)
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
