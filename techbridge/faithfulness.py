"""Deterministic faithfulness check for the plain-English rewrite (PLAN.md §4.2 rule 5).

The model is told not to add facts; this module does not trust it. Every number and every
distinctive name in `plain` must be traceable to what the candidate said (raw ASR or the
corrected utterance). If one is not, the rewrite is dropped and only the cards are shown.

  * numbers: digits and number words are reduced to values, so "forty percent" in the
    transcript supports "40%" in the rewrite and vice versa;
  * names: tokens that look like product / tech names (inner capitals, digits, ALL CAPS,
    capitalised mid-sentence) must appear in the transcript, or be a name of a concept card
    shown for this utterance (the rewrite may say "vector search" when the card is shown).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split())
         if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_NUMBER_WORD = re.compile(r"\b(?:" + "|".join(list(_UNITS) + list(_TENS) + list(_SCALES)) +
                          r")(?:[\s-]+(?:and[\s-]+)?(?:" + "|".join(list(_UNITS) + list(_TENS) + list(_SCALES)) +
                          r"))*\b", re.I)
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_TOKEN = re.compile(r"[A-Za-z][\w.+#/-]*[\w+#]|[A-Za-z]")
# Words the rewrite may use although the candidate did not: framing and plain-English glue.
_ALLOWED = {"i", "the", "candidate", "they", "their", "a", "an", "ai", "it"}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    unsupported_numbers: tuple[str, ...]
    unsupported_names: tuple[str, ...]


def _words_to_number(phrase: str) -> int:
    total, current = 0, 0
    for w in re.split(r"[\s-]+", phrase.lower()):
        if w == "and" or not w:
            continue
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _SCALES:
            total += max(current, 1) * _SCALES[w]
            current = 0
    return total + current


def numbers_in(text: str) -> set[float]:
    values: set[float] = set()
    for m in _DIGITS.finditer(text):
        values.add(float(m.group(0).replace(",", "")))
    for m in _NUMBER_WORD.finditer(text):
        values.add(float(_words_to_number(m.group(0))))
    # "two fifty" / "ninety nine point nine": also accept the digit-by-group readings
    for m in re.finditer(r"\b(one|two|three|four|five|six|seven|eight|nine)\s+"
                         r"(ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b", text, re.I):
        values.add(float(_UNITS[m.group(1).lower()] * 100 + _TENS.get(m.group(2).lower(), 10)))
    for m in re.finditer(r"([a-z-]+(?:\s+[a-z-]+)?)\s+point\s+([a-z]+)", text, re.I):
        whole, frac = _words_to_number(m.group(1)), _UNITS.get(m.group(2).lower())
        if frac is not None and whole:
            values.add(float(f"{whole}.{frac}"))
    return values


def _backing_numbers(said: str) -> set[float]:
    """Numbers in what was said, plus those its articles imply: "a warehouse" / "a single domain"
    back "one ...", "a couple of features" backs "two features". Never applied to the rewrite."""
    values = numbers_in(said)
    if re.search(r"\b(?:a|an|single)\b", said, re.I):
        values.add(1.0)
    if re.search(r"\bcouple\b", said, re.I):
        values.add(2.0)
    return values


# A rate the candidate never gave turns "one fifty" into a monthly or hourly figure.
_PERIOD = re.compile(r"\b(?:per|a|an|each|every)\s+(hour|day|week|month|year|annum)\b"
                     r"|\b(hourly|daily|weekly|monthly|yearly|annually|annual)\b", re.I)
_PERIOD_WORD = {"hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month", "yearly": "year",
                "annually": "year", "annual": "year", "annum": "year"}


def periods_in(text: str) -> set[str]:
    """Rates such as "per month" / "annually", normalised to the unit: {"month", "year"}."""
    out = set()
    for m in _PERIOD.finditer(text):
        word = (m.group(1) or m.group(2)).lower()
        out.add(_PERIOD_WORD.get(word, word))
    return out


def _looks_like_name(token: str, sentence_start: bool) -> bool:
    if token.lower() in _ALLOWED:
        return False
    if any(c.isdigit() for c in token) or (len(token) > 1 and token.isupper()):
        return True
    if any(c.isupper() for c in token[1:]):            # pgVector, OAuth, CloudFront
        return True
    return token[0].isupper() and not sentence_start


def names_in(text: str) -> list[str]:
    names = []
    for sentence in re.split(r"(?<=[.!?:;])\s+", text):
        for i, m in enumerate(_TOKEN.finditer(sentence)):
            if _looks_like_name(m.group(0), sentence_start=(i == 0)):
                names.append(m.group(0))
    return names


def mentions(text_l: str, term: str) -> bool:
    """Whole-word, case-insensitive containment: "go" is not in "going", "C" is not in "CDC"."""
    t = term.strip().lower()
    return bool(t) and re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", text_l) is not None


def _same_family(name: str, text_l: str) -> bool:
    """A one-word name backed by a word of the same family: "Australia" by "Australian",
    "Kubernetes" by "Kubernetes'". Five letters at least, at most three letters apart."""
    n = name.lower()
    if len(n) < 5 or not n.isalpha():
        return False
    for w in re.findall(r"[a-z]+", text_l):
        short, long_ = sorted((n, w), key=len)
        if len(short) >= 5 and long_.startswith(short) and len(long_) - len(short) <= 3:
            return True
    return False


def check(plain: str, said: list[str], card_names: Sequence[str] = ()) -> Verdict:
    """Is everything specific in `plain` backed by `said` (raw + corrected) or a shown card?"""
    source = " ".join(said)
    source_l = source.lower()
    allowed_names = " ".join(card_names).lower()
    numbers = numbers_in(plain)
    missing_numbers = sorted(str(n).removesuffix(".0") for n in numbers - _backing_numbers(source))
    missing_numbers += sorted(f"per {p}" for p in periods_in(plain) - periods_in(source))
    # "DevOps-related" is backed by "DevOps-y": hyphenated names are checked on their stem
    missing_names = sorted({n for n in names_in(plain)
                            if not any(mentions(source_l, k) or mentions(allowed_names, k)
                                       for k in {n.lower(), re.split(r"[-/]", n.lower())[0]} if k)
                            and not _same_family(n, source_l)})
    return Verdict(ok=not missing_numbers and not missing_names,
                   unsupported_numbers=tuple(missing_numbers), unsupported_names=tuple(missing_names))
