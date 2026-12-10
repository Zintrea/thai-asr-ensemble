"""Settle red spans with an LLM, which may only pick one of the candidates.

Why constrained: letting an LLM freely rewrite one transcript can make it
worse, because it "fixes" text toward what sounds plausible rather than what
was said. Here the LLM sees the context and the engines' versions and must
answer with a number. Answer 0 (unsure) or anything unparsable leaves the span
for a human to listen to.

The LLM never hears the audio. It only judges which written candidate fits
the context and the glossary best.

Backends:
- OpenAICompatible: LM Studio (http://localhost:1234/v1) or Ollama
  (http://localhost:11434/v1) with a local model such as Qwen.
- ClaudeExport: writes the spans to a JSON file for Claude Code to decide in
  its own session (no API key needed); apply the answers with
  `python -m thai_asr_ensemble apply-decisions`.
- None: keep the vote, flag every red span for a human.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Protocol

from .align import Span

EMPTY_LABEL = "(ไม่มีคำพูดตรงนี้)"

PROMPT_TEMPLATE = """คุณคือผู้ตรวจบทถอดเสียงภาษาไทย
ระบบถอดเสียงหลายตัวให้ผลไม่ตรงกันในช่วงหนึ่ง จงเลือกตัวเลือกที่น่าจะตรงกับสิ่งที่ผู้พูดพูดจริงที่สุด
โดยดูจากบริบทก่อนหน้าและหลัง และรายการคำเฉพาะ (ถ้ามี)
ห้ามแต่งคำใหม่ ให้ตอบเป็นตัวเลขของตัวเลือกเพียงตัวเดียว ถ้าไม่แน่ใจจริง ๆ ให้ตอบ 0

คำเฉพาะที่อาจพบ: {glossary}

บริบทก่อนหน้า: ...{left}
[ช่วงที่ไม่แน่ใจ]
บริบทถัดไป: {right}...

ตัวเลือก:
{options}

คำตอบ (ตัวเลขเท่านั้น):"""


def build_prompt(span: Span, glossary: list[str] | None = None) -> str:
    opts = "\n".join(f"{k}. {o if o else EMPTY_LABEL}"
                     for k, o in enumerate(span.options, start=1))
    return PROMPT_TEMPLATE.format(
        glossary=", ".join(glossary) if glossary else "-",
        left=span.left_context, right=span.right_context, options=opts)


def parse_choice(answer: str, n_options: int) -> int | None:
    """Return a 1-based option, or None for unsure / invalid."""
    m = re.search(r"\d+", answer or "")
    if not m:
        return None
    k = int(m.group(0))
    return k if 1 <= k <= n_options else None


class Adjudicator(Protocol):
    name: str

    def decide(self, span: Span, glossary: list[str] | None) -> int | None: ...


class OpenAICompatible:
    """Any OpenAI-compatible chat endpoint (LM Studio, Ollama, vLLM)."""

    def __init__(self, base_url: str, model: str, api_key: str = "local",
                 timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.name = f"llm:{model}"

    def decide(self, span: Span, glossary: list[str] | None) -> int | None:
        body = json.dumps({
            "model": self.model,
            "temperature": 0,
            "max_tokens": 8,
            # thinking models (qwen3.5, gemma4) spend all 8 tokens thinking and return empty content
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": build_prompt(span, glossary)}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        answer = data["choices"][0]["message"]["content"]
        return parse_choice(answer, len(span.options))


def apply_choice(span: Span, choice: int | None, who: str) -> None:
    if choice is None:
        span.decision, span.decided_by, span.needs_human = None, "vote", True
    else:
        span.decision = span.options[choice - 1]
        span.decided_by, span.needs_human = who, False


def adjudicate(spans: list[Span], adjudicator: Adjudicator | None,
               glossary: list[str] | None = None) -> None:
    """Fill decisions in place. Errors from the backend leave the span for a human."""
    for span in spans:
        if adjudicator is None or len(span.options) < 2:
            apply_choice(span, None, "vote")
            continue
        try:
            choice = adjudicator.decide(span, glossary)
        except Exception as exc:  # network down, model not loaded, ...
            span.decided_by = f"error:{type(exc).__name__}"
            span.needs_human = True
            continue
        apply_choice(span, choice, adjudicator.name)


def export_for_claude(results: list[dict], path: str,
                      glossary: list[str] | None = None) -> int:
    """Write undecided spans for Claude Code. Returns how many were written."""
    items = []
    for seg in results:
        for k, sp in enumerate(seg["spans"]):
            if not sp["needs_human"]:
                continue
            items.append({
                "segment_id": seg["id"], "span_index": k,
                "time": [seg["start"], seg["end"]],
                "left_context": sp["left_context"],
                "right_context": sp["right_context"],
                "options": sp["options"],
                "engine_variants": sp["variants"],
                "choice": None,
                "instructions": ("ใส่เลขตัวเลือก 1..N ใน choice, ใส่ 0 ถ้าไม่แน่ใจ "
                                 "(ห้ามแต่งข้อความใหม่)"),
            })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"glossary": glossary or [], "items": items}, f,
                  ensure_ascii=False, indent=2)
    return len(items)
