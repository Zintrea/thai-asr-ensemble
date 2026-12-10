"""ROVER-style combination of several hypotheses.

1. Progressive alignment: the first engine's units form a confusion network
   (one slot per unit). Each next engine is aligned to the network with edit
   distance; matches/substitutions fill an existing slot, deletions leave the
   engine empty (None) in that slot, insertions add a new slot.
2. Voting: in every slot each engine votes for its unit (None = "nothing
   here"). Highest weight wins; ties go to the engine listed first.
3. Every slot gets a level:
   - green  : all engines agree
   - yellow : a strict majority agrees (e.g. 2 of 3)
   - red    : no majority -> goes to the LLM, then to a human if still unsure
"""

from __future__ import annotations

from dataclasses import dataclass, field

GREEN, YELLOW, RED = "green", "yellow", "red"


@dataclass
class Slot:
    cands: dict[str, str | None] = field(default_factory=dict)

    def tokens(self) -> set[str]:
        return {t for t in self.cands.values() if t is not None}


@dataclass
class VotedSlot:
    winner: str | None
    confidence: float
    level: str
    cands: dict[str, str | None]


@dataclass
class Span:
    """A run of consecutive red slots, with each engine's version of it."""
    start: int  # index into the voted slot list (inclusive)
    end: int    # exclusive
    variants: dict[str, str]          # engine -> its text for this span
    options: list[str]                # unique candidate texts, priority order
    left_context: str = ""
    right_context: str = ""
    decision: str | None = None       # chosen text, None = undecided
    decided_by: str = "vote"          # vote | llm:<model> | claude | human
    needs_human: bool = True


def _char_dist(a: str, b: str) -> float:
    """Normalized Levenshtein distance between two units, 0..1."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[lb] / max(la, lb)


def _sub_cost(slot: Slot, tok: str) -> float:
    toks = slot.tokens()
    if tok in toks:
        return 0.0
    if not toks:
        return 1.0
    # similar-looking syllables align more cheaply than unrelated ones
    return 0.5 + 0.5 * min(_char_dist(tok, t) for t in toks)


def align(hyps: dict[str, list[str]], order: list[str]) -> list[Slot]:
    """Build a confusion network from engine -> unit list, in priority order."""
    engines = [e for e in order if e in hyps]
    if not engines:
        return []
    first = engines[0]
    net = [Slot({first: t}) for t in hyps[first]]
    done = [first]
    for eng in engines[1:]:
        toks = hyps[eng]
        n, m = len(net), len(toks)
        INS = DEL = 1.0
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i * DEL
        for j in range(1, m + 1):
            dp[0][j] = j * INS
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i][j] = min(dp[i - 1][j - 1] + _sub_cost(net[i - 1], toks[j - 1]),
                               dp[i - 1][j] + DEL,
                               dp[i][j - 1] + INS)
        # backtrace, preferring the diagonal
        i, j = n, m
        new: list[Slot] = []
        while i > 0 or j > 0:
            if i > 0 and j > 0 and abs(dp[i][j] - (dp[i - 1][j - 1] + _sub_cost(net[i - 1], toks[j - 1]))) < 1e-9:
                s = net[i - 1]
                s.cands[eng] = toks[j - 1]
                new.append(s)
                i, j = i - 1, j - 1
            elif i > 0 and abs(dp[i][j] - (dp[i - 1][j] + DEL)) < 1e-9:
                s = net[i - 1]
                s.cands[eng] = None
                new.append(s)
                i -= 1
            else:
                s = Slot({e: None for e in done})
                s.cands[eng] = toks[j - 1]
                new.append(s)
                j -= 1
        net = list(reversed(new))
        done.append(eng)
    return net


def vote(net: list[Slot], order: list[str],
         weights: dict[str, float] | None = None) -> list[VotedSlot]:
    weights = weights or {}
    out: list[VotedSlot] = []
    for slot in net:
        engines = [e for e in order if e in slot.cands]
        tally: dict[str | None, float] = {}
        first_seen: dict[str | None, int] = {}
        for rank, e in enumerate(engines):
            v = slot.cands[e]
            tally[v] = tally.get(v, 0.0) + weights.get(e, 1.0)
            first_seen.setdefault(v, rank)
        total = sum(weights.get(e, 1.0) for e in engines) or 1.0
        winner = max(tally, key=lambda v: (tally[v], -first_seen[v]))
        conf = tally[winner] / total
        if len(tally) == 1:
            level = GREEN
        elif conf > 0.5:
            level = YELLOW
        else:
            level = RED
        out.append(VotedSlot(winner, conf, level, dict(slot.cands)))
    return out


def find_spans(voted: list[VotedSlot], order: list[str],
               context: int = 20) -> list[Span]:
    """Group consecutive red slots and collect each engine's text for them."""
    from .normalize import detokenize

    def text_of(slots: list[VotedSlot]) -> str:
        return detokenize([s.winner for s in slots if s.winner is not None])

    spans: list[Span] = []
    i = 0
    while i < len(voted):
        if voted[i].level != RED:
            i += 1
            continue
        j = i
        while j < len(voted) and voted[j].level == RED:
            j += 1
        engines = [e for e in order if any(e in s.cands for s in voted[i:j])]
        variants = {
            e: detokenize([s.cands.get(e) for s in voted[i:j] if s.cands.get(e)])
            for e in engines
        }
        options: list[str] = []
        for e in engines:
            if variants[e] not in options:
                options.append(variants[e])
        spans.append(Span(
            start=i, end=j, variants=variants, options=options,
            left_context=text_of(voted[max(0, i - context):i]),
            right_context=text_of(voted[j:j + context]),
        ))
        i = j
    return spans
