"""iApp OpenThai2.1 ASR Offline (Whisper large-v3-turbo, 809M) for recorded audio, GPU, fp16.

Beam 5 and no_repeat_ngram_size 16 come from the model's own generation_config.json.
Licence: OpenThai Community License 1.1.
"""

from __future__ import annotations

import re

from .typhoon_whisper import TyphoonWhisper

MODEL_ID = "iapp/OpenThai2.1-ASR-Offline-20261212"
REVISION = "dc71e78f9f5b7e216bae785a13dab3f11266dda7"


def collapse_loops(text: str) -> str:
    """A short phrase repeated 5+ times in a row is cut back to two copies (as in the model's transcribe.py)."""
    return re.sub(r"(.{1,20}?)\1{4,}", r"\1\1", text)


class OpenThaiOffline(TyphoonWhisper):
    name = "openthai_offline"

    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, **kw):
        super().__init__(model_id=model_id, revision=revision, **kw)

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        return [collapse_loops(t) for t in super().transcribe(wav_paths)]
