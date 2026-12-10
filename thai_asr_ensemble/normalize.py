"""Text normalization so that outputs from different engines can be compared.

Engines disagree on surface form, not only on content: one writes numbers as
digits, another as Thai words; one keeps mai yamok, another repeats the word.
If we vote on raw text, those style differences look like errors. Everything
is brought to one canonical form before alignment.

Canonical form used for voting:
- Unicode NFC, zero-width characters removed
- Thai digits -> Arabic digits -> Thai number words ("2570" -> "สองพันห้าร้อยเจ็ดสิบ")
- mai yamok expanded ("ต่างๆ" -> "ต่างต่าง")
- Latin text lowercased
- punctuation removed, whitespace collapsed
"""

from __future__ import annotations

import re
import unicodedata

from pythainlp.tokenize import syllable_tokenize, word_tokenize
from pythainlp.util import num_to_thaiword

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_ZERO_WIDTH = re.compile(r"[​‌‍⁠﻿]")
_PUNCT = re.compile(r"[\"'“”‘’.,!?;:()\[\]{}<>…\-–—/\\|*_~^`#@%&+=]+")
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_THAI_RUN = re.compile(r"[฀-๿]+")
_UNIT = re.compile(r"[฀-๿]+|[a-z0-9]+")
_LATIN = re.compile(r"^[a-z0-9]+$")


def _number_to_words(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        words = num_to_thaiword(int(whole)) + "จุด"
        words += "".join(num_to_thaiword(int(d)) for d in frac)
        return f" {words} "
    return f" {num_to_thaiword(int(raw))} "


def expand_mai_yamok(text: str) -> str:
    """Replace ๆ with a repeat of the word before it."""
    if "ๆ" not in text:
        return text
    out: list[str] = []
    for tok in word_tokenize(text, keep_whitespace=True):
        if "ๆ" not in tok:
            out.append(tok)
            continue
        base = tok.replace("ๆ", "").strip()
        if base:
            out.extend([base, base])
            continue
        # a lone ๆ: repeat the last real word already emitted
        for prev in reversed(out):
            if prev.strip():
                out.append(prev)
                break
    return "".join(out)


def normalize_for_vote(text: str) -> str:
    """Canonical form for comparing and voting. Not meant for display."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.translate(_THAI_DIGITS)
    text = text.lower()
    text = _NUMBER.sub(_number_to_words, text)
    text = expand_mai_yamok(text)
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_units(text: str) -> list[str]:
    """Split normalized text into voting units: Thai syllables, Latin words.

    Thai has no spaces between words and engines place spaces differently,
    so spaces are ignored: they never become units.
    """
    units: list[str] = []
    for run in _UNIT.findall(text):
        if _THAI_RUN.fullmatch(run):
            units.extend(s for s in syllable_tokenize(run) if s.strip())
        else:
            units.append(run)
    return units


def detokenize(units: list[str]) -> str:
    """Join units back to readable text: Thai syllables touch, Latin words get spaces."""
    out = ""
    prev_latin = False
    for u in units:
        latin = bool(_LATIN.match(u))
        if out and (latin or prev_latin):
            out += " "
        out += u
        prev_latin = latin
    return out
