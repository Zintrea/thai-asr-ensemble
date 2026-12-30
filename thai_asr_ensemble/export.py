"""Write results as JSON (full provenance), SRT, and a reviewer-friendly DOCX."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from .adjudicate import EMPTY_LABEL
from .pipeline import review_items

HIGHLIGHT = {
    "yellow": WD_COLOR_INDEX.YELLOW,       # 2 of 3 engines agreed
    "llm": WD_COLOR_INDEX.TURQUOISE,       # settled by the LLM / Claude
    "human": WD_COLOR_INDEX.PINK,          # still needs a human to listen
}


def ts(seconds: float, srt: bool = False) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def who(r: dict) -> str:
    return f"{r['speaker']}: " if r.get("speaker") else ""


def to_json(results: list[dict], path: str) -> None:
    Path(path).write_text(json.dumps({"segments": results}, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def to_srt(results: list[dict], path: str) -> None:
    blocks = []
    n = 0
    for r in results:
        if not r["text"].strip():
            continue
        n += 1
        blocks.append(f"{n}\n{ts(r['start'], True)} --> {ts(r['end'], True)}\n{who(r)}{r['text']}\n")
    Path(path).write_text("\n".join(blocks), encoding="utf-8")


def to_docx(results: list[dict], path: str, title: str = "บทถอดเสียง",
            show_yellow: bool = True, font: str = "TH SarabunPSK", size: int = 16,
            summary: str = "") -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = font
    style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:cs"), font)
    # Thai is a "complex script": Word sizes it with szCs, not sz
    szcs = rpr.find(qn("w:szCs"))
    if szcs is None:
        szcs = OxmlElement("w:szCs")
        rpr.append(szcs)
    szcs.set(qn("w:val"), str(size * 2))

    doc.add_heading(title, level=1)
    if summary:
        for line in summary.splitlines():
            text = line.replace("**", "").strip()
            if text.startswith("#"):
                doc.add_heading(text.lstrip("# "), level=2)
            elif text[:2] in ("- ", "* "):
                deep = line[:1] in (" ", "\t")
                doc.add_paragraph(text[2:].strip(), style="List Bullet 2" if deep else "List Bullet")
            elif text:
                doc.add_paragraph(text)
        doc.add_heading("บทถอดเสียง", level=1)
    legend = doc.add_paragraph()
    legend.add_run("สีในเอกสาร: ")
    for label, key in (("โมเดลตรงกัน 2 ใน 3", "yellow"),
                       ("LLM เลือกให้", "llm"), ("ต้องฟังซ้ำ", "human")):
        run = legend.add_run(f" {label} ")
        run.font.highlight_color = HIGHLIGHT[key]
        legend.add_run("  ")

    for r in results:
        p = doc.add_paragraph()
        p.add_run(f"[{ts(r['start'])}] {who(r)}").bold = True
        for piece in r["pieces"]:
            run = p.add_run(piece["text"])
            level = piece["level"]
            if level in HIGHLIGHT and (level != "yellow" or show_yellow):
                run.font.highlight_color = HIGHLIGHT[level]

    items = review_items(results)
    doc.add_heading(f"รายการที่ต้องฟังซ้ำ ({len(items)})", level=2)
    if items:
        table = doc.add_table(rows=1, cols=3)
        table.style = "Table Grid"
        hdr = table.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text = "เวลา", "บริบท", "ตัวเลือกจากแต่ละโมเดล"
        for it in items:
            row = table.add_row().cells
            row[0].text = f"{ts(it['start'])}–{ts(it['end'])}"
            row[1].text = it["context"]
            row[2].text = "\n".join(f"{k}. {o or EMPTY_LABEL}"
                                    for k, o in enumerate(it["options"], 1))
    doc.save(path)


def write_all(results: list[dict], out_dir: str, stem: str = "transcript",
              title: str = "บทถอดเสียง") -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": str(out / f"{stem}.json"), "srt": str(out / f"{stem}.srt"),
             "docx": str(out / f"{stem}.docx")}
    to_json(results, paths["json"])
    to_srt(results, paths["srt"])
    to_docx(results, paths["docx"], title=title)
    return paths
