"""Character error rate (CER), the metric Thai ASR papers report.

Both reference and hypothesis go through the same normalization used for
voting, then spaces are removed, so the score measures content, not style.
The ensemble is worth keeping only if its CER beats the best single engine
on your own gold transcript.
"""

from __future__ import annotations

from .normalize import normalize_for_vote


def _edits(a: str, b: str) -> int:
    try:  # fast C implementation if installed (needed for 30-minute references)
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_vote(reference).replace(" ", "")
    hyp = normalize_for_vote(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edits(ref, hyp) / len(ref)


def compare(reference: str, systems: dict[str, str]) -> list[tuple[str, float]]:
    """Return [(system, CER)] sorted best first."""
    return sorted(((name, cer(reference, text)) for name, text in systems.items()),
                  key=lambda x: x[1])
