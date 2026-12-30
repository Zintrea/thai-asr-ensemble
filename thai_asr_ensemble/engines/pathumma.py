"""NECTEC Pathumma ASR RNNT 0.6B via NVIDIA NeMo (GPU). Licence: CC BY 4.0."""

from __future__ import annotations

from .openthai import OpenThai, join_sara_am

MODEL_ID = "nectec/Pathumma-asr-rnnt-0.6b"
REVISION = "09950c860c624fbc4a8a94ac7675a85e4c0b4818"
FILE = "pathumma-asr-rnnt-0.6b.nemo"   # from_pretrained() guesses "Pathumma-..." and gets a 404


class Pathumma(OpenThai):
    name = "pathumma"

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda", batch_size: int = 4):
        super().__init__(model_id=model_id, device=device, batch_size=batch_size)

    def load(self) -> None:
        from huggingface_hub import hf_hub_download
        from nemo.collections.asr.models import ASRModel
        path = hf_hub_download(self.model_id, FILE, revision=REVISION)
        self.model = ASRModel.restore_from(path, map_location=self.device).eval()

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        import soundfile as sf
        audio = [sf.read(p, dtype="float32")[0] for p in wav_paths]
        outs = self.model.transcribe(audio, batch_size=self.batch_size)
        return [join_sara_am(o.text if hasattr(o, "text") else str(o)) for o in outs]
