"""Audio preparation with ffmpeg only (no ML): convert, find pauses, cut clips.

Why cut at pauses: OpenThai2.1 ASR's model card says long recordings decoded
as one stream drop speech after quiet pauses and recommends cutting first;
Whisper-type models read 30 s windows. Every engine gets the same clips, so
their outputs line up segment by segment.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

_SIL_START = re.compile(r"silence_start:\s*([\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*([\d.]+)")
_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):([\d.]+)")


def to_wav16k(src: str, dst: str) -> str:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   check=True)
    return dst


def find_speech(wav: str, noise_db: float = -35.0, min_silence: float = 0.4
                ) -> tuple[list[tuple[float, float]], float]:
    """Return speech regions [(start, end)] and total duration in seconds."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", wav, "-af",
         f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True)
    log = proc.stderr
    m = _DURATION.search(log)
    duration = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0.0
    starts = [float(x) for x in _SIL_START.findall(log)]
    ends = [float(x) for x in _SIL_END.findall(log)]
    silences = list(zip(starts, ends + [duration] * (len(starts) - len(ends))))
    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in silences:
        if s > cursor:
            speech.append((cursor, s))
        cursor = e
    if cursor < duration:
        speech.append((cursor, duration))
    return [(a, b) for a, b in speech if b - a > 0.05], duration


def plan_segments(speech: list[tuple[float, float]], max_len: float = 28.0,
                  min_len: float = 2.0, pad: float = 0.15,
                  duration: float | None = None, cut_at=None) -> list[tuple[float, float]]:
    """Merge short regions (engines return empty text under ~1-2 s) and split
    long ones so no clip exceeds max_len. cut_at(lo, hi) picks the split time
    inside a window; without it the split is at exactly max_len."""
    merged: list[list[float]] = []
    for a, b in speech:
        if merged and (b - merged[-1][0] <= max_len) and (
                merged[-1][1] - merged[-1][0] < min_len or b - a < min_len or a - merged[-1][1] < 0.3):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out: list[tuple[float, float]] = []
    for a, b in merged:
        while b - a > max_len:
            c = cut_at(a + 0.6 * max_len, a + max_len) if cut_at else a + max_len
            out.append((a, c))
            a = c
        out.append((a, b))
    end_cap = duration if duration else float("inf")
    # pad into the silence only, at most half the gap: overlapping clips repeat a syllable
    lead = [0.0] + [b for _, b in out[:-1]]
    tail = [a for a, _ in out[1:]] + [end_cap]
    return [(max(0.0, a - pad, (a + p) / 2 if k else 0.0),
             min(end_cap, b + pad, (b + n) / 2 if k < len(out) - 1 else end_cap))
            for k, ((a, b), p, n) in enumerate(zip(out, lead, tail))]


def quietest_cut(wav: str):
    """Return cut_at(lo, hi): the middle of the quietest 0.2 s between lo and hi,
    so a long stretch of speech is not cut inside a word."""
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(wav, dtype="float32")
    hop = sr // 100
    energy = (x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1)   # one value per 10 ms

    def cut_at(lo: float, hi: float) -> float:
        w = energy[int(lo * 100):int(hi * 100)]
        if len(w) < 20:
            return hi
        return lo + (int(np.convolve(w, np.ones(20), mode="valid").argmin()) + 10) / 100
    return cut_at


def cut_clips(wav: str, segments: list[tuple[float, float]], out_dir: str) -> list[dict]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    clips = []
    for k, (a, b) in enumerate(segments):
        path = str(Path(out_dir) / f"seg_{k:05d}.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a:.3f}",
                        "-to", f"{b:.3f}", "-i", wav, "-c:a", "pcm_s16le", path],
                       check=True)
        clips.append({"id": k, "start": round(a, 3), "end": round(b, 3), "path": path})
    return clips


def plan_turns(turns, speech, **kw) -> list[tuple[float, float, str | None]]:
    """plan_segments inside each speaker turn, so no clip mixes two turns."""
    out = []
    for t0, t1, speaker in turns:
        inside = [(max(a, t0), min(b, t1)) for a, b in speech if min(b, t1) - max(a, t0) > 0.05]
        out += [(max(a, t0), min(b, t1), speaker) for a, b in plan_segments(inside, **kw)]
    return out


def prepare(audio: str, work_dir: str, speakers: bool = False, **kw) -> list[dict]:
    """audio -> 16 kHz mono wav -> clips; writes segments.json in work_dir."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    wav = to_wav16k(audio, str(work / "audio16k.wav"))
    speech, duration = find_speech(wav, **{k: v for k, v in kw.items()
                                           if k in ("noise_db", "min_silence")})
    cut_at = quietest_cut(wav)
    turns = [(0.0, duration, None)]
    if speakers:
        from .diarize import find_turns
        turns = find_turns(wav, duration, cut_at)
    segs = plan_turns(turns, speech, duration=duration, cut_at=cut_at,
                      **{k: v for k, v in kw.items() if k in ("max_len", "min_len", "pad")})
    clips = cut_clips(wav, [s[:2] for s in segs], str(work / "clips"))
    for c, s in zip(clips, segs):
        c["speaker"] = s[2]
    (work / "segments.json").write_text(json.dumps(clips, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return clips
