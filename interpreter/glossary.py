"""User-maintained glossary: forced terminology + ASR canonicalisation hints.

File format (glossary.txt, one entry per line, '#' for comments):

    attention head = 注意力头            translation term (must follow)
    RAG = RAG（检索增强生成）              keep the English, gloss in Chinese
    steak holder -> stakeholder          ASR mishearing -> canonical spelling

`=` entries are injected into the translation prompt; `->` entries are
injected into the interpreter's correction step as *likely* mishearings for
the model to apply when they fit the context (never a blind regex replace —
"rack" is still a server rack when the sentence is about a server room).

Matching is whole-word and case-insensitive, so `log = 日志` no longer fires
inside "technology". Only entries present in the current segment are
injected, so a large file stays cheap. Edits take effect on the next
segment — the file is reloaded when its modification time changes.
"""
import re
from pathlib import Path

GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "glossary.txt"


def _pattern(term: str) -> re.Pattern[str]:
    # Whole-word: not preceded/followed by a word char or hyphen, so "loop"
    # does not match inside "human-in-the-loop" and "rack" not in "track".
    return re.compile(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", re.IGNORECASE)


class Glossary:
    def __init__(self, path: Path = GLOSSARY_PATH):
        self._path = path
        self._mtime = -1.0
        self._terms: list[tuple[re.Pattern[str], str, str]] = []    # (pat, src, dst)
        self._aliases: list[tuple[re.Pattern[str], str, str]] = []  # (pat, heard, canonical)

    def _reload_if_changed(self) -> None:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            self._terms, self._aliases = [], []
            return
        if mtime == self._mtime:
            return
        terms: list[tuple[re.Pattern[str], str, str]] = []
        aliases: list[tuple[re.Pattern[str], str, str]] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "->" in line:
                src, dst = (s.strip() for s in line.split("->", 1))
                if src and dst:
                    aliases.append((_pattern(src), src, dst))
            elif "=" in line:
                src, dst = (s.strip() for s in line.split("=", 1))
                if src and dst:
                    terms.append((_pattern(src), src, dst))
        self._terms, self._aliases = terms, aliases
        self._mtime = mtime

    def matches(self, text: str) -> dict[str, str]:
        """Translation entries whose source term occurs in the text."""
        self._reload_if_changed()
        return {src: dst for pat, src, dst in self._terms if pat.search(text)}

    def alias_matches(self, text: str) -> dict[str, str]:
        """{heard span: canonical} for mishearing entries present in the text.

        An entry is skipped when the text already has the canonical spelling
        (e.g. `rag -> RAG` on a segment that says "RAG"), so the hint list
        only ever contains things that may actually need fixing.
        """
        self._reload_if_changed()
        found: dict[str, str] = {}
        for pat, _src, canonical in self._aliases:
            m = pat.search(text)
            if m and m.group(0) != canonical:
                found[m.group(0)] = canonical
        return found
