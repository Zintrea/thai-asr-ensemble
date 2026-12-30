from __future__ import annotations


class Engine:
    name = "base"

    def load(self) -> None:
        pass

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        raise NotImplementedError

    def unload(self) -> None:
        pass

    def run(self, wav_paths: list[str]) -> list[str]:
        """Load, transcribe every clip, always unload (frees VRAM for the next engine)."""
        self.load()
        try:
            out = self.transcribe(wav_paths)
        finally:
            self.unload()
        if len(out) != len(wav_paths):
            raise RuntimeError(f"{self.name}: got {len(out)} texts for {len(wav_paths)} clips")
        return [t or "" for t in out]


def free_gpu() -> None:
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


class MockEngine(Engine):
    """For tests: returns fixed texts."""

    def __init__(self, name: str, texts: list[str]):
        self.name = name
        self.texts = texts

    def transcribe(self, wav_paths: list[str]) -> list[str]:
        return self.texts[: len(wav_paths)]
