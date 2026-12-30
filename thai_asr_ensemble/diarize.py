"""Who spoke when: NVIDIA Nemotron 3 Diarization via transformers (GPU, up to 8 speakers).

Turns cover the whole recording without gaps or overlaps, so a diarization mistake can
put text under the wrong speaker but can never drop speech from the transcript.
Licence: OpenMDW 1.1.
"""

from __future__ import annotations

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
FILES = ["*.json", "model.safetensors"]     # the .nemo file needs a newer NeMo than 3.0.0

Turn = tuple[float, float, "str | None"]


def run_model(wav: str) -> list[tuple[float, float, int]]:
    """Raw segments (start, end, speaker index); they may overlap."""
    import gc

    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    path = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=FILES)
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForAudioFrameClassification.from_pretrained(path).to("cuda").eval()
    audio, rate = sf.read(wav, dtype="float32")
    try:
        with torch.inference_mode():
            inputs = processor(audio, sampling_rate=rate).to(model.device, dtype=model.dtype)
            logits = model(**inputs).logits
            found = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return [(float(f["Start"]), float(f["End"]), int(f["Speaker"])) for f in found]


def to_turns(segments: list[tuple[float, float, int]], duration: float,
             min_turn: float = 1.0, cut_at=None) -> list[Turn]:
    """Segments -> back-to-back turns labelled ผู้พูด 1, 2, ... in order of first appearance.

    Segments under min_turn (a "ครับ" inside someone's speech) stay in the surrounding turn:
    the ASR engines return nothing for clips that short.
    """
    kept: list[list] = []
    for a, b, k in sorted(s for s in segments if s[1] - s[0] >= min_turn):
        if kept and kept[-1][2] == k:
            kept[-1][1] = max(kept[-1][1], b)
        elif kept and b <= kept[-1][1]:
            continue        # spoken entirely over the current speaker
        else:
            kept.append([a, b, k])
    if not kept:
        return [(0.0, duration, None)]
    names: dict[int, str] = {}
    turns, start = [], 0.0
    for i, (_, b, k) in enumerate(kept):
        if i + 1 < len(kept):
            lo, hi = sorted((b, kept[i + 1][0]))
            end = cut_at(lo, hi) if cut_at and hi - lo > 0.2 else (lo + hi) / 2
            end = max(end, start)
        else:
            end = duration
        turns.append((start, end, names.setdefault(k, f"ผู้พูด {len(names) + 1}")))
        start = end
    return turns


def find_turns(wav: str, duration: float, cut_at=None) -> list[Turn]:
    return to_turns(run_model(wav), duration, cut_at=cut_at)
