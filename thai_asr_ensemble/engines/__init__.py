"""Engine adapters. Each engine transcribes a list of 16 kHz mono wav clips.

Engines run ONE AT A TIME (load -> transcribe all clips -> unload) because the
RTX 5060 has 8 GB of VRAM and OpenThai2.1 Streaming alone is reported to use
about 6.6 GB of GPU memory per process.

Status of each adapter (see HANDOFF.md):
- typhoon : standard transformers ASR pipeline; ran on the RTX 5060 (see LOG.md)
- openthai: OpenThai2.1 Streaming via NeMo, written from the model card's Python example
- openthai_offline: OpenThai2.1 Offline (Whisper turbo) via the same pipeline as typhoon
- pathumma: NECTEC Pathumma RNNT 0.6B via NeMo
- openthai_edge: OpenThai2.1 Edge, ONNX Runtime on the CPU (no VRAM)
- visai   : VISAI's inference server `transcribe` command in its own venv (.venv-visai),
            Performance mode with a fallback to Flash (ctc) for clips that loop
"""

from __future__ import annotations

from .base import Engine, MockEngine


def get_engine(name: str, **kw) -> Engine:
    if name == "typhoon":
        from .typhoon_whisper import TyphoonWhisper
        return TyphoonWhisper(**kw)
    if name == "openthai":
        from .openthai import OpenThai
        return OpenThai(**kw)
    if name == "openthai_offline":
        from .openthai_offline import OpenThaiOffline
        return OpenThaiOffline(**kw)
    if name == "pathumma":
        from .pathumma import Pathumma
        return Pathumma(**kw)
    if name == "openthai_edge":
        from .openthai_edge import OpenThaiEdge
        return OpenThaiEdge(**kw)
    if name == "visai":
        from .visai import Visai
        return Visai(**kw)
    raise ValueError(f"unknown engine: {name}")


__all__ = ["Engine", "MockEngine", "get_engine"]
