"""Summarize a transcript with a local Ollama model, in two passes.

One pass over a whole meeting skipped announced dates, so each ~10 minute part is first
turned into notes and the summary is written from the notes. Every line carries the
transcript time it came from, so a human can jump there and check it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .export import ts

DEFAULT_MODEL = "gemma4:26b-32K"

RULES = ("ใช้เฉพาะสิ่งที่อยู่ในข้อความที่ให้เท่านั้น ห้ามแต่งชื่อ ตัวเลข วันที่ หรือมติขึ้นเอง "
         "บทถอดมาจากเครื่องจึงมีคำผิดได้ จุดที่ไม่แน่ใจให้เขียนกำกับว่า (ไม่ชัดเจน) "
         "เรื่องที่ยังเป็นแค่ความคิดหรือแผน ให้เขียนว่าเป็นแผน ไม่ใช่มติ "
         "ทุกข้อต้องลงท้ายด้วยเวลาในรูป [ชม:นาที:วินาที] ที่คัดลอกจากบรรทัดต้นทาง ตอบเป็นภาษาไทย ไม่ต้องมีคำนำ")

NOTES = ("อ่านบทถอดเสียงช่วงนี้แล้วจดทุกประเด็นเป็นข้อๆ อย่าให้ตกโดยเฉพาะ วันที่ กำหนดการ ตัวเลข ชื่อคน "
         "กฎ มติ งานที่มอบหมาย คำถามและคำตอบ และเรื่องที่ประกาศ "
         "ถ้าพูดวันที่หลายแบบหรือแก้คำพูด ให้จดทุกวันที่และบอกว่าแบบไหนพูดทีหลัง\n" + RULES)

SHORT = "หัวข้อ ประเด็นอื่นที่คุยกัน เขียนไม่เกิน 15 ข้อ ข้อละ 1 บรรทัด ให้เลือกเรื่องที่คนฟังต้องรู้หรือต้องทำตาม ตัดเรื่องเล่า คำสอน และมุกออก\n"

FINAL = {
    "meeting": ("รวมบันทึกย่อต่อไปนี้เป็นสรุปการประชุม รวมข้อที่ซ้ำกัน แต่อย่าตัดวันที่ ตัวเลข หรืองานที่มอบหมายทิ้ง "
                "ใช้หัวข้อตามนี้ หัวข้อไหนไม่มีข้อมูลให้เขียนว่า ไม่มี\n"
                "## สรุปย่อ\n## มติและกฎที่ตกลง\n## งานที่ต้องทำ (ใคร / ทำอะไร / กำหนด)\n"
                "## วันและกำหนดการ\n## ประเด็นอื่นที่คุยกัน\n" + SHORT + RULES),
    "lecture": ("รวมบันทึกย่อต่อไปนี้เป็นสรุปบทเรียน ใช้หัวข้อตามนี้ หัวข้อไหนไม่มีข้อมูลให้เขียนว่า ไม่มี\n"
                "## สรุปย่อ\n## เนื้อหาหลัก\n## คำศัพท์และนิยาม\n## ตัวอย่างที่ยก\n"
                "## งานและเรื่องที่บอกว่าจะสอบ\n" + RULES),
}


def prompt_for_other_ai(results: list[dict], kind: str = "meeting") -> str:
    """One text to paste into GPT, Claude or Gemini when the local summary is not good enough."""
    task = FINAL[kind].replace("รวมบันทึกย่อต่อไปนี้", "อ่านบทถอดเสียงข้างล่างให้ครบทุกบรรทัด แล้วเขียน")
    return (f"{task}\nใช้ Markdown ธรรมดา ขึ้นต้นข้อด้วย - ไม่ใช้ตาราง\n\nบทถอดเสียง:\n"
            + "\n".join(transcript_lines(results)) + "\n")


def transcript_lines(results: list[dict]) -> list[str]:
    return [f"[{ts(r['start'])}] {r['speaker'] + ': ' if r.get('speaker') else ''}{r['text']}"
            for r in results if r["text"].strip()]


def split_parts(lines: list[str], max_chars: int = 6000) -> list[str]:
    """Group whole lines into parts of about ten minutes of speech."""
    parts: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if parts[-1] and size + len(line) > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(line)
        size += len(line)
    return ["\n".join(p) for p in parts if p]


def _post(url: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama: {e.read().decode('utf-8', 'replace')[:300]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"ติดต่อ Ollama ไม่ได้ ({e.reason}) เปิดโปรแกรม Ollama แล้วลองใหม่") from e


def unload(model: str, url: str = "http://localhost:11434") -> None:
    """Free the GPU now: Ollama keeps a model loaded for minutes and the next ASR run needs the memory."""
    _post(url, "/api/generate", {"model": model, "keep_alive": 0}, 60)


def ollama_chat(system: str, user: str, model: str, url: str = "http://localhost:11434",
                num_ctx: int = 32768, timeout: float = 1200) -> str:
    body = {"model": model, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": 6000},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    data = _post(url, "/api/chat", body, timeout)
    text = data["message"]["content"].strip()
    if not text or data.get("done_reason") == "length":
        raise RuntimeError(f"{model}: summary was empty or cut off ({data.get('done_reason')})")
    return text


def summarize(results: list[dict], model: str, kind: str = "meeting", chat=ollama_chat,
              progress=lambda done, total: None) -> str:
    parts = split_parts(transcript_lines(results))
    if not parts:
        return ""
    notes = []
    for k, part in enumerate(parts):
        progress(k, len(parts) + 1)
        notes.append(chat(NOTES, part, model))
    progress(len(parts), len(parts) + 1)
    return chat(FINAL[kind], "\n\n".join(notes), model)
