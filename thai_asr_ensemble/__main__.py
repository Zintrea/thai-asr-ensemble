"""Command line.

  python -m thai_asr_ensemble web
  python -m thai_asr_ensemble run AUDIO --out OUT [--llm-url URL --llm-model NAME]
  python -m thai_asr_ensemble prepare AUDIO --out WORK
  python -m thai_asr_ensemble transcribe WORK --engines visai,openthai_offline,pathumma
  python -m thai_asr_ensemble combine WORK/hyps.json --out OUT [--llm-url ... | --claude-export]
  python -m thai_asr_ensemble apply-decisions OUT/transcript.json OUT/claude_decisions.json --out OUT
  python -m thai_asr_ensemble eval REF.txt name=HYP.txt [name=HYP.txt ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import DEFAULT_ENGINES
from .adjudicate import OpenAICompatible, export_for_claude
from .evaluate import compare
from .export import write_all
from .pipeline import Segment, apply_decisions, combine_all, review_items


def _read_glossary(path: str | None) -> list[str]:
    if not path:
        return []
    return [w.strip() for w in Path(path).read_text(encoding="utf-8").splitlines() if w.strip()]


def _weights(spec: str | None) -> dict[str, float]:
    # "visai=1.2,openthai_offline=1,pathumma=0.9"
    out: dict[str, float] = {}
    for part in (spec or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def cmd_prepare(a) -> None:
    from .vad import prepare
    clips = prepare(a.audio, a.out, speakers=a.speakers, max_len=a.max_len)
    print(f"{len(clips)} clips -> {a.out}/segments.json")


def cmd_transcribe(a) -> None:
    from .engines import get_engine
    work = Path(a.work)
    clips = json.loads((work / "segments.json").read_text(encoding="utf-8"))
    paths = [c["path"] for c in clips]
    hyp_file = work / "hyps.json"
    hyps = json.loads(hyp_file.read_text(encoding="utf-8")) if hyp_file.exists() else {}
    for name in a.engines.split(","):
        if name in hyps and not a.force:
            print(f"skip {name}: already in hyps.json (use --force)")
            continue
        print(f"running {name} on {len(paths)} clips ...", flush=True)
        hyps[name] = get_engine(name).run(paths)
        hyp_file.write_text(json.dumps(hyps, ensure_ascii=False, indent=2), encoding="utf-8")
    segs = [{"id": c["id"], "start": c["start"], "end": c["end"],
             "speaker": c.get("speaker"), "hyps": {e: hyps[e][k] for e in hyps}} for k, c in enumerate(clips)]
    (work / "segments_hyps.json").write_text(
        json.dumps({"segments": segs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {work / 'segments_hyps.json'}")


def cmd_combine(a) -> None:
    data = json.loads(Path(a.hyps).read_text(encoding="utf-8"))
    segs = [Segment(s["id"], s["start"], s["end"], s["hyps"], s.get("speaker"))
            for s in data["segments"]]
    order = a.order.split(",") if a.order else None
    glossary = _read_glossary(a.glossary)
    adj = OpenAICompatible(a.llm_url, a.llm_model) if a.llm_url else None
    results = combine_all(segs, order, _weights(a.weights), adj, glossary)
    paths = write_all(results, a.out, title=a.title)
    if a.claude_export:
        n = export_for_claude(results, str(Path(a.out) / "claude_decisions.json"), glossary)
        print(f"{n} spans written to claude_decisions.json for Claude Code")
    print(json.dumps(paths, ensure_ascii=False))
    print(f"needs human review: {len(review_items(results))} spans")


def cmd_apply(a) -> None:
    results = json.loads(Path(a.results).read_text(encoding="utf-8"))["segments"]
    decisions = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    n = apply_decisions(results, decisions)
    write_all(results, a.out, title=a.title)
    print(f"applied {n} decisions; still needs human: {len(review_items(results))}")


def cmd_eval(a) -> None:
    ref = Path(a.ref).read_text(encoding="utf-8")
    systems = {}
    for spec in a.hyps:
        name, path = spec.split("=", 1)
        systems[name] = Path(path).read_text(encoding="utf-8")
    for name, score in compare(ref, systems):
        print(f"{name:12s} CER {score * 100:6.2f}%")


def cmd_run(a) -> None:
    work = Path(a.out) / "work"
    a2 = argparse.Namespace(audio=a.audio, out=str(work), max_len=a.max_len, speakers=a.speakers)
    cmd_prepare(a2)
    cmd_transcribe(argparse.Namespace(work=str(work), engines=a.engines, force=False))
    cmd_combine(argparse.Namespace(
        hyps=str(work / "segments_hyps.json"), out=a.out, order=a.engines,
        glossary=a.glossary, llm_url=a.llm_url, llm_model=a.llm_model,
        weights=a.weights, claude_export=a.claude_export, title=a.title))


def cmd_web(a) -> None:
    from .web import serve
    serve(a.port, not a.no_browser)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="thai_asr_ensemble")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_combine_opts(sp):
        sp.add_argument("--glossary", help="text file, one term per line")
        sp.add_argument("--llm-url", help="e.g. http://localhost:1234/v1 (LM Studio)")
        sp.add_argument("--llm-model", default="qwen")
        sp.add_argument("--weights", help="visai=1,openthai_offline=1,pathumma=1")
        sp.add_argument("--claude-export", action="store_true",
                        help="write undecided spans for Claude Code")
        sp.add_argument("--title", default="บทถอดเสียง")

    sp = sub.add_parser("prepare"); sp.add_argument("audio"); sp.add_argument("--out", required=True)
    sp.add_argument("--max-len", type=float, default=28.0)
    sp.add_argument("--speakers", action="store_true", help="label who is speaking")
    sp.set_defaults(fn=cmd_prepare)

    sp = sub.add_parser("transcribe"); sp.add_argument("work")
    sp.add_argument("--engines", default=",".join(DEFAULT_ENGINES))
    sp.add_argument("--force", action="store_true"); sp.set_defaults(fn=cmd_transcribe)

    sp = sub.add_parser("combine"); sp.add_argument("hyps"); sp.add_argument("--out", required=True)
    sp.add_argument("--order", help="engine priority for ties, e.g. visai,openthai_offline,pathumma")
    add_combine_opts(sp); sp.set_defaults(fn=cmd_combine)

    sp = sub.add_parser("apply-decisions"); sp.add_argument("results"); sp.add_argument("decisions")
    sp.add_argument("--out", required=True); sp.add_argument("--title", default="บทถอดเสียง")
    sp.set_defaults(fn=cmd_apply)

    sp = sub.add_parser("eval"); sp.add_argument("ref"); sp.add_argument("hyps", nargs="+")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("run"); sp.add_argument("audio"); sp.add_argument("--out", required=True)
    sp.add_argument("--engines", default=",".join(DEFAULT_ENGINES))
    sp.add_argument("--max-len", type=float, default=28.0)
    sp.add_argument("--speakers", action="store_true", help="label who is speaking")
    add_combine_opts(sp); sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("web", help="local web page"); sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-browser", action="store_true"); sp.set_defaults(fn=cmd_web)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
