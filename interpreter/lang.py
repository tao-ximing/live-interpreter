"""Language detection shared by the translation and TTS lanes."""
import re

_CJK_RE = re.compile(r"[一-鿿]")


def detect_lang(text: str) -> str:
    """Return 'zh' or 'en' based on CJK character ratio."""
    cjk = len(_CJK_RE.findall(text))
    return "zh" if cjk >= max(1, len(text) * 0.2) else "en"
