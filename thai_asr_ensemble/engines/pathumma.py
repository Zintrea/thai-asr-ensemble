"""NECTEC Pathumma ASR RNNT 0.6B via NVIDIA NeMo (GPU). Licence: CC BY 4.0."""

from __future__ import annotations

from .base import Engine, free_gpu

MODEL_ID = "nectec/Pathumma-asr-rnnt-0.6b"
REVISION = "09950c860c624fbc4a8a94ac7675a85e4c0b4818"
FILE = "pathumma-asr-rnnt-0.6b.nemo"   # from_pretrained() guesses "Pathumma-..." and gets a 404


class Pathumma(Engine):
    name = "pathumma"

    def __init__(self, device: str = "cuda", batch_size: int = 4):
        self.device = device
        self.batch_size = batch_size
        self.model = None

    def load(self) -> None:
        from huggingface_hub import hf_hub_download
        from nemo.collections.asr.models import ASRModel
        path = hf_hub_download(MODEL_ID, FILE, revision=REVISION)
        self.model = ASRModel.restore_from(path, map_location=self.device).eval()

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        import soundfile as sf
        audio = [sf.read(p, dtype="float32")[0] for p in wav_paths]   # 16 kHz mono clips from vad.prepare
        outs = self.model.transcribe(audio, batch_size=self.batch_size)
        texts = [o.text if hasattr(o, "text") else str(o) for o in outs]
        return [t.replace("\u0e4d\u0e32", "\u0e33") for t in texts]    # the decoder writes sara am as two characters

    def unload(self) -> None:
        self.model = None
        free_gpu()
