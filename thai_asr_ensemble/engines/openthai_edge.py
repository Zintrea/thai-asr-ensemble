"""iApp OpenThai2.1 ASR Edge (33M) on the CPU with ONNX Runtime: no PyTorch, no NeMo, no VRAM.

Uses the runner that ships in the model repo (onnx/edge_onnx.py, TDT head). That file is
executed, so the download is pinned to the revision whose runner was read before use.
Needs: onnxruntime, sentencepiece, soundfile. Licence: OpenThai Community License 1.0.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .base import Engine
from .openthai import join_sara_am

MODEL_ID = "iapp/OpenThai2.1-ASR-Edge-20261205"
REVISION = "c4124d6ff6e0df7b82b0199b3098726691b710f6"   # edge_onnx.py read on 2026-12-10
FILES = ["onnx/encoder.onnx", "onnx/decoder_joint.onnx", "onnx/frontend.npz",
         "onnx/meta.json", "onnx/tokenizer.model", "onnx/edge_onnx.py"]


class OpenThaiEdge(Engine):
    name = "openthai_edge"

    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, threads: int = 8):
        self.model_id = model_id
        self.revision = revision
        self.threads = threads
        self.asr = None

    def load(self) -> None:
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(self.model_id, revision=self.revision, allow_patterns=FILES)) / "onnx"
        spec = importlib.util.spec_from_file_location("edge_onnx", d / "edge_onnx.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.asr = mod.EdgeASR(str(d), head="tdt", threads=self.threads)

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        import soundfile as sf
        return [join_sara_am(self.asr.transcribe(sf.read(p, dtype="float32")[0])) for p in wav_paths]

    def unload(self) -> None:
        self.asr = None
