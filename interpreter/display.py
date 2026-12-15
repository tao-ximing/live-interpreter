"""Console output: live partial line + finalized bilingual segments."""
import sys
import threading


class ConsoleDisplay:
    """Thread-safe console renderer with an in-place updating partial line."""

    def __init__(self):
        self._lock = threading.Lock()
        self._partial_shown = False

    def _clear_partial(self) -> None:
        if self._partial_shown:
            sys.stdout.write("\r" + " " * 100 + "\r")
            self._partial_shown = False

    def partial(self, text: str) -> None:
        with self._lock:
            line = f"  … {text}"
            sys.stdout.write("\r" + " " * 100 + "\r" + line[:98])
            sys.stdout.flush()
            self._partial_shown = True

    def final_source(self, text: str, lang: str, seg_id: int = 0) -> None:
        with self._lock:
            self._clear_partial()
            print(f"[{lang}] {text}")
            sys.stdout.flush()

    def translation(
        self, text: str, lang: str, latency_s: float, corrected: str = "", raw: str = "",
        seg_id: int = 0,
    ) -> None:
        with self._lock:
            self._clear_partial()
            if raw and corrected and corrected != raw:
                print(f"  ✎ {corrected}")
            print(f"  -> [{lang}] {text}   ({latency_s:.1f}s)")
            sys.stdout.flush()

    def mic_final(self, text: str, lang: str, seg_id: int = 0) -> None:
        with self._lock:
            self._clear_partial()
            print(f"[me/{lang}] {text}")
            sys.stdout.flush()

    def mic_translation(
        self, text: str, lang: str, latency_s: float, corrected: str = "", raw: str = "",
        seg_id: int = 0,
    ) -> None:
        with self._lock:
            self._clear_partial()
            if raw and corrected and corrected != raw:
                print(f"  ✎ {corrected}")
            print(f"  => [{lang}] {text}   ({latency_s:.1f}s)")
            sys.stdout.flush()

    def assist(self, text: str, latency_s: float) -> None:
        """Meeting-assistant block: speaker intent + reply-direction hints."""
        with self._lock:
            self._clear_partial()
            for line in text.splitlines():
                if line.strip():
                    print(f"  💡 {line.strip()}")
            print(f"     ({latency_s:.1f}s)")
            sys.stdout.flush()

    def answer(self, reply) -> None:
        """Interview mode: the complete answer to the other side's question (console shows finals only)."""
        with self._lock:
            self._clear_partial()
            print(f"  🎯 Q: {reply.question}")
            print(f"     {reply.answer}")
            if reply.notes:
                print(f"     ⚠ {reply.notes}")
            print(f"     ({reply.model} · first word {reply.ttft:.1f}s · done {reply.seconds:.1f}s)")
            sys.stdout.flush()

    def info(self, msg: str) -> None:
        with self._lock:
            self._clear_partial()
            print(msg)
            sys.stdout.flush()
