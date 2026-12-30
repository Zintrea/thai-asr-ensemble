"""Typhoon Whisper Large V3 via the transformers ASR pipeline (GPU, fp16)."""

from __future__ import annotations

from .base import Engine

MODEL_ID = "typhoon-ai/typhoon-whisper-large-v3"


class TyphoonWhisper(Engine):
    name = "typhoon"

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda:0", batch_size: int = 4,
                 revision: str | None = None):
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.revision = revision
        self.pipe = None

    def load(self) -> None:
        import torch
        from transformers import pipeline
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=self.model_id,
                             revision=self.revision, dtype=dtype, device=self.device)

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        outs = self.pipe(wav_paths, batch_size=self.batch_size,
                         generate_kwargs={"language": "th", "task": "transcribe"})
        return [o["text"] for o in outs]

    def unload(self) -> None:
        import gc
        self.pipe = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
