"""Glue: segments with one hypothesis per engine -> voted, adjudicated result."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import DEFAULT_ENGINES
from .adjudicate import Adjudicator, adjudicate
from .align import GREEN, RED, YELLOW, align, find_spans, vote
from .display import casing_map, pretty
from .normalize import detokenize, normalize_for_vote, tokenize_units


def _latin_edge(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def join_pieces(texts: list[str]) -> str:
    """Thai pieces touch; a Latin word next to anything gets a space."""
    out = ""
    for t in texts:
        if not t:
            continue
        if out and (_latin_edge(out[-1]) or _latin_edge(t[0])):
            out += " "
        out += t
    return out


@dataclass
class Segment:
    id: int
    start: float
    end: float
    hyps: dict[str, str] = field(default_factory=dict)  # engine -> raw text
    speaker: str | None = None


def combine_segment(seg: Segment, order: list[str] | None = None,
                    weights: dict[str, float] | None = None,
                    adjudicator: Adjudicator | None = None,
                    glossary: list[str] | None = None) -> dict:
    if order is None:       # best engines first, then any other engine that was run
        order = DEFAULT_ENGINES + [e for e in seg.hyps if e not in DEFAULT_ENGINES]
    order = [e for e in order if e in seg.hyps]
    norm = {e: normalize_for_vote(seg.hyps[e]) for e in order}
    units = {e: tokenize_units(norm[e]) for e in order}
    voted = vote(align(units, order), order, weights)
    spans = find_spans(voted, order)
    adjudicate(spans, adjudicator, glossary)

    # Build display pieces: runs of units tagged with their level.
    pieces: list[dict] = []
    span_at = {sp.start: (k, sp) for k, sp in enumerate(spans)}
    i = 0
    while i < len(voted):
        if i in span_at:
            k, sp = span_at[i]
            text = sp.decision if sp.decision is not None else detokenize(
                [s.winner for s in voted[sp.start:sp.end] if s.winner])
            pieces.append({"text": text,
                           "level": "human" if sp.needs_human else "llm",
                           "span": k})
            i = sp.end
            continue
        s = voted[i]
        if s.winner is not None:
            if pieces and pieces[-1].get("span") is None and pieces[-1]["level"] == s.level:
                pieces[-1]["units"].append(s.winner)
            else:
                pieces.append({"units": [s.winner], "level": s.level, "span": None})
        i += 1
    casing = casing_map([seg.hyps[e] for e in order])
    for p in pieces:
        if "units" in p:
            p["text"] = detokenize(p.pop("units"))
        p["text"] = pretty(p["text"], casing)

    final_text = join_pieces([p["text"] for p in pieces])

    counts = {GREEN: 0, YELLOW: 0, RED: 0}
    for s in voted:
        counts[s.level] += 1
    return {
        "id": seg.id, "start": seg.start, "end": seg.end, "speaker": seg.speaker,
        "text": final_text,
        "pieces": pieces,
        "spans": [asdict(sp) for sp in spans],
        "slot_levels": counts,
        "engines": order,
        "raw": dict(seg.hyps),
        "normalized": norm,
        "casing": casing,
    }


def combine_all(segments: list[Segment], order: list[str] | None = None,
                weights: dict[str, float] | None = None,
                adjudicator: Adjudicator | None = None,
                glossary: list[str] | None = None) -> list[dict]:
    return [combine_segment(s, order, weights, adjudicator, glossary) for s in segments]


def apply_decisions(results: list[dict], decisions: dict) -> int:
    """Apply choices written by Claude Code into an exported decisions file.

    Returns the number of spans settled. Choice 0/None keeps the span for a human.
    """
    by_seg = {r["id"]: r for r in results}
    settled = 0
    for item in decisions.get("items", []):
        r = by_seg.get(item["segment_id"])
        if r is None:
            continue
        k = item["span_index"]
        sp = r["spans"][k]
        choice = item.get("choice")
        if isinstance(choice, int) and 1 <= choice <= len(sp["options"]):
            sp["decision"] = sp["options"][choice - 1]
            sp["decided_by"] = "claude"
            sp["needs_human"] = False
            settled += 1
            for p in r["pieces"]:
                if p.get("span") == k:
                    p["text"], p["level"] = pretty(sp["decision"], r.get("casing")), "llm"
        r["text"] = join_pieces([p["text"] for p in r["pieces"]])
    return settled


def review_items(results: list[dict]) -> list[dict]:
    """Everything a human still has to listen to, with timestamps."""
    out = []
    for r in results:
        for k, sp in enumerate(r["spans"]):
            if sp["needs_human"]:
                out.append({"segment_id": r["id"], "start": r["start"],
                            "end": r["end"], "span_index": k,
                            "options": sp["options"],
                            "context": f'...{sp["left_context"]} [?] {sp["right_context"]}...'})
    return out
