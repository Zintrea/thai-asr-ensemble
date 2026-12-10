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
                  duration: float | None = None) -> list[tuple[float, float]]:
    """Merge short regions (engines return empty text under ~1-2 s) and split
    long ones so no clip exceeds max_len."""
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
            out.append((a, a + max_len))
            a += max_len
        out.append((a, b))
    end_cap = duration if duration else float("inf")
    return [(max(0.0, a - pad), min(end_cap, b + pad)) for a, b in out]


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


def prepare(audio: str, work_dir: str, **kw) -> list[dict]:
    """audio -> 16 kHz mono wav -> clips; writes segments.json in work_dir."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    wav = to_wav16k(audio, str(work / "audio16k.wav"))
    speech, duration = find_speech(wav, **{k: v for k, v in kw.items()
                                           if k in ("noise_db", "min_silence")})
    segs = plan_segments(speech, duration=duration,
                         **{k: v for k, v in kw.items() if k in ("max_len", "min_len", "pad")})
    clips = cut_clips(wav, segs, str(work / "clips"))
    (work / "segments.json").write_text(json.dumps(clips, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return clips
