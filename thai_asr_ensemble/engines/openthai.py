"""iApp OpenThai2.1 ASR Streaming (0.64B) via NVIDIA NeMo, decoded offline clip by clip.

Follows the model card's "In your own Python code" example:
- audio goes in as numpy arrays WITH target_lang: given file paths, NeMo drops the
  language and stops with "Unknown prompt key: 'None'"; without target_lang the output is empty
- look-ahead [56, 13] (1120 ms): lowest error on the card's tables for offline use
- greedy max_symbols = 2 stops rare repetition loops
- the decoder writes ำ as ํ + า; join them

Smaller CPU alternative: engines/openthai_edge.py (OpenThai2.1 ASR Edge, ONNX).
"""

from __future__ import annotations

from .base import Engine

MODEL_ID = "iapp/OpenThai2.1-ASR-Streaming-20261202"


def join_sara_am(text: str) -> str:
    return text.replace("ํา", "ำ")


class OpenThai(Engine):
    name = "openthai"

    def __init__(self, model_id: str = MODEL_ID, target_lang: str = "th-mix",
                 device: str = "cuda", batch_size: int = 4, att_context=(56, 13)):
        self.model_id = model_id
        self.target_lang = target_lang   # "th-mix": English words in Latin letters; "th-TH": all Thai script
        self.device = device
        self.batch_size = batch_size
        self.att_context = list(att_context)
        self.model = None

    def load(self) -> None:
        from nemo.collections.asr.models import ASRModel
        from omegaconf import open_dict
        m = ASRModel.from_pretrained(self.model_id).to(self.device).eval()
        m.encoder.set_default_att_context_size(self.att_context)
        with open_dict(m.cfg.decoding):
            m.cfg.decoding.greedy.max_symbols = 2
        m.change_decoding_strategy(m.cfg.decoding)
        self.model = m

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        import soundfile as sf
        audio = [sf.read(p, dtype="float32")[0] for p in wav_paths]   # 16 kHz mono clips from vad.prepare
        outs = self.model.transcribe(audio, target_lang=self.target_lang, batch_size=self.batch_size)
        return [join_sara_am(o.text if hasattr(o, "text") else str(o)) for o in outs]

    def unload(self) -> None:
        import gc
        self.model = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
