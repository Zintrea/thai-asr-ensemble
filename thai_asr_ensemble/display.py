"""Turn the canonical voting form back into text people expect to read.

Voting uses a flat canonical form (numbers as words, ๆ expanded, lowercase
Latin). For the transcript we undo that:
- numbers of 10 or more back to digits ("สองพันห้าร้อยเจ็ดสิบ" -> "2570");
  small counts stay as words ("สองตัว"), as usually written in Thai
- a word written twice in a row back to ๆ ("ต่างต่าง" -> "ต่างๆ")
- Latin words get the casing the engines used ("gpu" -> "GPU")
"""

from __future__ import annotations

import re
from collections import Counter

from pythainlp.tokenize import word_tokenize
from pythainlp.util import words_to_num

_NUM_WORD = re.compile(
    r"(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ยี่|เอ็ด|ร้อย|พัน|หมื่น|แสน|ล้าน)+")
_THAI = re.compile(r"^[฀-๿]+$")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_DIGIT_EDGE = re.compile(r"(?<=[฀-๿])(?=\d)|(?<=\d)(?=[฀-๿])")


def casing_map(raw_texts: list[str]) -> dict[str, str]:
    """lowercase -> most frequent original spelling, earlier texts win ties."""
    seen: dict[str, Counter] = {}
    order: dict[str, int] = {}
    for rank, text in enumerate(raw_texts):
        for w in _LATIN_WORD.findall(text or ""):
            seen.setdefault(w.lower(), Counter())[w] += 1
            order.setdefault(w, rank)
    return {k: max(c, key=lambda w: (c[w], -order[w])) for k, c in seen.items()}


def pretty(text: str, casing: dict[str, str] | None = None,
           digits_from: int = 10) -> str:
    if not text:
        return text
    toks = word_tokenize(text, keep_whitespace=True)
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        # numbers
        if _NUM_WORD.fullmatch(t):
            j = i
            while j < len(toks) and _NUM_WORD.fullmatch(toks[j]):
                j += 1
            words = "".join(toks[i:j])
            try:
                value = words_to_num(words)
            except Exception:
                value = None
            if isinstance(value, (int, float)) and value >= digits_from:
                out.append(str(int(value)) if float(value).is_integer() else str(value))
            else:
                out.append(words)
            i = j
            continue
        # Latin casing
        if casing and t.lower() in casing:
            t = casing[t.lower()]
        # repeated Thai word -> ๆ
        if _THAI.match(t) and out and out[-1] == t:
            out[-1] = t + "ๆ"
            i += 1
            continue
        out.append(t)
        i += 1
    # Thai text puts a space between words and digits: "ปี 2570"
    return _DIGIT_EDGE.sub(" ", "".join(out))
