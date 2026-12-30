"""VISAI OpenSpeech through the local `transcribe` command of VISAI's inference server.

Server: https://github.com/visai-ai/visai-openspeech-inference-server (commit 0e972c6, Apache-2.0)
Model : VISAI-AI/visai-openspeech-offline-flash-preview (CC BY-SA 4.0,
        credit "Powered by VISAI OpenSpeech" in apps/services)

The server is installed in its own venv (.venv-visai): it needs huggingface_hub < 2 and the
main venv has 2.x. No HTTP server, port or API key: one subprocess per run (load -> all
clips -> exit), like the other engines.

Mode "decoder" + beam 4 (Performance) is the most accurate, but the attention decoder can
loop. A clip whose text repeats a piece of 4+ syllables 3+ times in a row is transcribed
again in "ctc" (Flash) mode, which cannot loop.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from ..normalize import normalize_for_vote, tokenize_units
from .base import Engine

ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = ROOT / ".venv-visai" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODEL_REPO = "VISAI-AI/visai-openspeech-offline-flash-preview"
MODEL_REVISION = "3305a4c99d3a6d33aa0a28a1faa88b3fd78959f5"
MAX_CLIPS = 100     # clip paths go on the command line, and Windows allows 32,767 characters


def has_loop(text: str, min_units: int = 4, min_repeats: int = 3) -> bool:
    u = tokenize_units(normalize_for_vote(text))
    for n in range(min_units, len(u) // min_repeats + 1):
        for i in range(len(u) - n * min_repeats + 1):
            if all(u[i:i + n] == u[i + k * n:i + (k + 1) * n] for k in range(1, min_repeats)):
                return True
    return False


class Visai(Engine):
    name = "visai"

    def __init__(self, python: Path = VENV_PYTHON, device: str = "cpu", decode: str = "beam",
                 lang: str = "th", threads: int | None = None,
                 model_cache: Path = ROOT / ".hf" / "visai"):
        self.python = Path(python)
        self.device = device
        self.decode = decode
        self.lang = lang
        self.threads = threads
        self.model_cache = Path(model_cache)

    def load(self) -> None:
        if not self.python.exists():
            raise RuntimeError(f"{self.python} not found: create .venv-visai first (see README)")

    def _run(self, paths: list[str], mode: str) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.jsonl"
            cmd = [str(self.python), "-m", "speech_server", "transcribe",
                   "--model-repo", MODEL_REPO, "--model-revision", MODEL_REVISION,
                   "--model-cache", str(self.model_cache), "--device", self.device,
                   "--mode", mode, "--lang", self.lang, "--no-segments", "--out", str(out)]
            if mode == "decoder":
                cmd += ["--decode", self.decode]
            if self.threads:
                cmd += ["--threads", str(self.threads)]
            subprocess.run(cmd + list(paths), check=True)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_input = {r["input"]: r["text"] for r in rows}
        return [by_input[p] for p in paths]   # KeyError if a clip is missing: never drop text silently

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        texts = []
        for i in range(0, len(wav_paths), MAX_CLIPS):
            texts += self._run(wav_paths[i:i + MAX_CLIPS], "decoder")
        loops = [i for i, t in enumerate(texts) if has_loop(t)]
        if loops:
            print(f"visai: {len(loops)} clip(s) repeat themselves, redoing them in ctc mode", flush=True)
            for k in range(0, len(loops), MAX_CLIPS):
                part = loops[k:k + MAX_CLIPS]
                for i, t in zip(part, self._run([wav_paths[i] for i in part], "ctc")):
                    texts[i] = t
        return texts
