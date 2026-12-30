"""iApp OpenThai2.1 ASR Offline (Whisper large-v3-turbo, 809M) for recorded audio, transformers pipeline, GPU, fp16.

Beam 5 and no_repeat_ngram_size 16 come from the model's own generation_config.json.
Licence: OpenThai Community License 1.1.
"""

from __future__ import annotations

import re

from .base import Engine, free_gpu

MODEL_ID = "iapp/OpenThai2.1-ASR-Offline-20261212"
REVISION = "dc71e78f9f5b7e216bae785a13dab3f11266dda7"


def collapse_loops(text: str) -> str:
    """A short phrase repeated 5+ times in a row is cut back to two copies (as in the model's transcribe.py)."""
    return re.sub(r"(.{1,20}?)\1{4,}", r"\1\1", text)


class OpenThaiOffline(Engine):
    name = "openthai_offline"

    def __init__(self, device: str = "cuda:0", batch_size: int = 4):
        self.device = device
        self.batch_size = batch_size
        self.pipe = None

    def load(self) -> None:
        import torch
        from transformers import pipeline
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=MODEL_ID,
                             revision=REVISION, dtype=dtype, device=self.device)

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        outs = self.pipe(wav_paths, batch_size=self.batch_size,
                         generate_kwargs={"language": "th", "task": "transcribe"})
        return [collapse_loops(o["text"]) for o in outs]

    def unload(self) -> None:
        self.pipe = None
        free_gpu()
