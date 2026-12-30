"""Engine adapters. Each engine transcribes a list of 16 kHz mono wav clips.

Engines run ONE AT A TIME (load -> transcribe all clips -> unload) because the GPU has 8 GB.

- visai           : VISAI's inference server `transcribe` command in its own venv (.venv-visai), CPU
- openthai_offline: OpenThai2.1 Offline (Whisper turbo) via transformers, GPU
- pathumma        : NECTEC Pathumma RNNT 0.6B via NeMo, GPU
"""

from __future__ import annotations

from .base import Engine, MockEngine


def get_engine(name: str, **kw) -> Engine:
    if name == "visai":
        from .visai import Visai
        return Visai(**kw)
    if name == "openthai_offline":
        from .openthai_offline import OpenThaiOffline
        return OpenThaiOffline(**kw)
    if name == "pathumma":
        from .pathumma import Pathumma
        return Pathumma(**kw)
    raise ValueError(f"unknown engine: {name}")


__all__ = ["Engine", "MockEngine", "get_engine"]
