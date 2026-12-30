import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from thai_asr_ensemble.adjudicate import apply_choice, build_prompt, export_for_claude, parse_choice
from thai_asr_ensemble.align import GREEN, RED, YELLOW, align, find_spans, vote
from thai_asr_ensemble.evaluate import cer, compare
from thai_asr_ensemble.export import write_all
from thai_asr_ensemble.normalize import detokenize, normalize_for_vote, tokenize_units
from thai_asr_ensemble.pipeline import Segment, apply_decisions, combine_segment, review_items

ORDER = ["visai", "openthai", "typhoon"]


# ---------- normalize ----------

def test_numbers_and_thai_digits_become_words():
    assert normalize_for_vote("ปี 2570") == normalize_for_vote("ปี ๒๕๗๐")
    assert "สองพันห้าร้อยเจ็ดสิบ" in normalize_for_vote("ปี 2,570")


def test_mai_yamok_expanded():
    assert normalize_for_vote("ต่างๆ") == "ต่างต่าง"


def test_punctuation_and_case():
    assert normalize_for_vote("สวัสดีครับ!! Claude Code.") == "สวัสดีครับ claude code"


def test_units_and_detokenize():
    units = tokenize_units(normalize_for_vote("วันนี้ประชุม Claude"))
    assert units == ["วัน", "นี้", "ประ", "ชุม", "claude"]
    assert detokenize(units) == "วันนี้ประชุม claude"


# ---------- align / vote ----------

def _vote(texts):
    units = {e: tokenize_units(normalize_for_vote(t)) for e, t in zip(ORDER, texts)}
    return vote(align(units, ORDER), ORDER)


def test_all_agree_is_green():
    v = _vote(["วันนี้ประชุม"] * 3)
    assert all(s.level == GREEN for s in v)


def test_majority_beats_priority_engine():
    v = _vote(["วันนี้ประชุมงาน", "วันนี้ประชุมงบ", "วันนี้ประชุมงบ"])
    assert detokenize([s.winner for s in v if s.winner]) == "วันนี้ประชุมงบ"
    assert any(s.level == YELLOW for s in v)


def test_extra_syllable_from_one_engine_is_dropped():
    v = _vote(["วันนี้ประชุม", "วันนี้ประชุม", "วันนี้นะประชุม"])
    assert detokenize([s.winner for s in v if s.winner]) == "วันนี้ประชุม"


def test_three_way_disagreement_makes_red_span():
    v = _vote(["ประชุมเรื่องงบ", "ประชุมเรื่องงาน", "ประชุมเรื่องคน"])
    assert any(s.level == RED for s in v)
    spans = find_spans(v, ORDER)
    assert len(spans) == 1
    assert set(spans[0].options) == {"งบ", "งาน", "คน"}
    assert spans[0].left_context.endswith("เรื่อง")


# ---------- adjudication ----------

class PickSecond:
    name = "llm:mock"

    def decide(self, span, glossary):
        return 2


class Unsure:
    name = "llm:unsure"

    def decide(self, span, glossary):
        return parse_choice("0", len(span.options))


class Broken:
    name = "llm:broken"

    def decide(self, span, glossary):
        raise ConnectionError("LM Studio not running")


def _seg():
    return Segment(0, 1.0, 4.5, {"visai": "ประชุมเรื่องงบประมาณ",
                                  "openthai": "ประชุมเรื่องงานประมาณ",
                                  "typhoon": "ประชุมเรื่องคนประมาณ"})


def test_llm_choice_is_used_and_logged():
    r = combine_segment(_seg(), ORDER, adjudicator=PickSecond())
    assert r["text"] == "ประชุมเรื่องงานประมาณ"
    assert r["spans"][0]["decided_by"] == "llm:mock"
    assert review_items([r]) == []


def test_unsure_llm_leaves_span_for_human():
    r = combine_segment(_seg(), ORDER, adjudicator=Unsure())
    assert r["spans"][0]["needs_human"] is True
    assert len(review_items([r])) == 1
    assert r["text"] == "ประชุมเรื่องงบประมาณ"  # falls back to priority engine


def test_backend_error_does_not_crash():
    r = combine_segment(_seg(), ORDER, adjudicator=Broken())
    assert r["spans"][0]["needs_human"] is True
    assert r["spans"][0]["decided_by"].startswith("error:")


def test_parse_choice_rejects_out_of_range():
    assert parse_choice("คำตอบ: 2", 3) == 2
    assert parse_choice("5", 3) is None
    assert parse_choice("ไม่แน่ใจ", 3) is None


def test_prompt_lists_options_and_glossary():
    r = combine_segment(_seg(), ORDER)
    from thai_asr_ensemble.align import Span
    sp = Span(**r["spans"][0])
    prompt = build_prompt(sp, ["งบประมาณ"])
    assert "1. งบ" in prompt and "3. คน" in prompt and "งบประมาณ" in prompt


def test_claude_export_and_apply(tmp_path):
    results = [combine_segment(_seg(), ORDER)]
    path = tmp_path / "claude_decisions.json"
    assert export_for_claude(results, str(path), ["งบประมาณ"]) == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    data["items"][0]["choice"] = 1
    assert apply_decisions(results, data) == 1
    assert results[0]["spans"][0]["decided_by"] == "claude"
    assert results[0]["text"] == "ประชุมเรื่องงบประมาณ"
    assert review_items(results) == []


# ---------- export ----------

def test_exports(tmp_path):
    results = [combine_segment(_seg(), ORDER, adjudicator=Unsure()),
               combine_segment(Segment(1, 5.0, 9.25, {e: "ขอบคุณครับ" for e in ORDER}), ORDER)]
    paths = write_all(results, str(tmp_path))
    srt = Path(paths["srt"]).read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:04,500" in srt and "ขอบคุณครับ" in srt
    with zipfile.ZipFile(paths["docx"]) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert "ขอบคุณครับ" in xml and "รายการที่ต้องฟังซ้ำ (1)" in xml
    assert json.loads(Path(paths["json"]).read_text(encoding="utf-8"))["segments"][1]["slot_levels"]["green"] > 0


# ---------- display ----------

def test_display_restores_digits_mai_yamok_and_casing():
    from thai_asr_ensemble.display import casing_map, pretty
    casing = casing_map(["ขอซื้อ GPU เพิ่ม", "ขอซื้อ gpu เพิ่ม"])
    assert pretty("ขอซื้อ gpu เพิ่มสองตัวปีสองพันห้าร้อยเจ็ดสิบ", casing) == \
        "ขอซื้อ GPU เพิ่มสองตัวปี 2570"
    assert pretty("โมเดลต่างต่าง") == "โมเดลต่างๆ"
    assert pretty("ห้ามเข้า") == "ห้ามเข้า"  # not the number five


def test_sample_file_end_to_end(tmp_path):
    from thai_asr_ensemble.__main__ import main
    sample = Path(__file__).resolve().parents[1] / "examples" / "sample_segments_hyps.json"
    main(["combine", str(sample), "--out", str(tmp_path), "--claude-export"])
    segs = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))["segments"]
    assert segs[0]["text"].endswith("งบประมาณปี 2570")
    assert "GPU" in segs[1]["text"] and "ต่างๆ" in segs[1]["text"]
    assert segs[2]["spans"][0]["options"] == ["ครับ", "ค่ะ", "คะ"]


# ---------- evaluate ----------

def test_cer_ignores_style_differences():
    assert cer("ปี 2570 ต่างๆ", "ปีสองพันห้าร้อยเจ็ดสิบ ต่างต่าง") == 0.0
    assert 0 < cer("ประชุมงบ", "ประชุมงาน") < 1
    ranked = compare("ประชุมงบ", {"a": "ประชุมงาน", "b": "ประชุมงบ"})
    assert ranked[0] == ("b", 0.0)


# ---------- audio preparation ----------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_prepare_cuts_at_pause(tmp_path):
    from thai_asr_ensemble.vad import prepare
    src = tmp_path / "in.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=660:duration=3",
        "-filter_complex", "[0][1][2]concat=n=3:v=0:a=1", "-ar", "16000", str(src)],
        check=True)
    clips = prepare(str(src), str(tmp_path / "work"))
    assert len(clips) == 2
    assert clips[0]["start"] == 0.0
    assert 4.0 < clips[1]["start"] < 4.6
    for c in clips:
        assert Path(c["path"]).stat().st_size > 1000


def test_long_speech_is_cut_at_the_quietest_point_without_overlap(tmp_path):
    sf = pytest.importorskip("soundfile")
    import numpy as np
    from thai_asr_ensemble.vad import plan_segments, quietest_cut
    x = np.random.default_rng(0).uniform(-0.5, 0.5, 16000 * 40).astype("float32")
    x[int(22.0 * 16000):int(22.3 * 16000)] *= 0.05      # a short dip, too loud for silencedetect
    sf.write(tmp_path / "a.wav", x, 16000)
    segs = plan_segments([(0.0, 40.0)], duration=40.0, cut_at=quietest_cut(str(tmp_path / "a.wav")))
    assert len(segs) == 2
    assert 22.0 < segs[0][1] < 22.3 and segs[1][0] == segs[0][1]


def test_padding_stops_halfway_into_a_short_gap():
    from thai_asr_ensemble.vad import plan_segments
    segs = plan_segments([(1.0, 20.0), (20.4, 40.0), (45.0, 50.0)], pad=0.3, duration=50.1)
    assert segs == [(pytest.approx(0.7), pytest.approx(20.2)), (pytest.approx(20.2), pytest.approx(40.3)),
                    (pytest.approx(44.7), pytest.approx(50.1))]


# ---------- engine adapters (fake models, no download) ----------

class _FakeNemo:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, batch_size=1):
        self.calls.append(audio)
        return [type("Hyp", (), {"text": "ทํางาน"})() for _ in audio]


def test_pathumma_passes_arrays_and_joins_sara_am(tmp_path):
    sf = pytest.importorskip("soundfile")
    import numpy as np
    from thai_asr_ensemble.engines import get_engine
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(1600, dtype="float32"), 16000)
    e = get_engine("pathumma")
    e.model = _FakeNemo()
    assert e.transcribe([str(wav)]) == ["ทำงาน"]
    assert isinstance(e.model.calls[0][0], np.ndarray)


def test_visai_loop_detector():
    from thai_asr_ensemble.engines.visai import has_loop
    assert has_loop("สวัสดีครับไปกินข้าวกันไปกินข้าวกันไปกินข้าวกัน")      # 4 syllables x 3
    assert not has_loop("ไปกินข้าวกันไปกินข้าวกัน")                         # only twice
    assert not has_loop("กินข้าวกินข้าวกินข้าว")                             # piece shorter than 4
    assert not has_loop("สวัสดีครับวันนี้อากาศดีมากเลยนะครับ")


def test_visai_redoes_only_looping_clips_in_ctc_mode():
    from thai_asr_ensemble.engines.visai import Visai
    calls = []

    def fake_run(paths, mode):
        calls.append((list(paths), mode))
        if mode == "ctc":
            return ["ไปกินข้าวกัน"]
        return ["สวัสดีครับ", "ไปกินข้าวกันไปกินข้าวกันไปกินข้าวกันไปกินข้าวกัน"]

    e = Visai()
    e._run = fake_run
    assert e.transcribe(["a.wav", "b.wav"]) == ["สวัสดีครับ", "ไปกินข้าวกัน"]
    assert calls == [(["a.wav", "b.wav"], "decoder"), (["b.wav"], "ctc")]


def test_visai_splits_long_recordings_to_fit_the_windows_command_line():
    from thai_asr_ensemble.engines.visai import Visai
    calls = []
    e = Visai()
    e._run = lambda paths, mode: calls.append(len(paths)) or [f"ข้อความ {p}" for p in paths]
    clips = [f"{i}.wav" for i in range(250)]
    assert e.transcribe(clips) == [f"ข้อความ {p}" for p in clips]
    assert calls == [100, 100, 50]


def test_llm_request_turns_off_thinking(monkeypatch):
    import io
    import urllib.request
    from thai_asr_ensemble.adjudicate import OpenAICompatible
    from thai_asr_ensemble.align import Span
    sent = {}

    def fake_urlopen(req, timeout):
        sent.update(json.loads(req.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "2"}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    span = Span(0, 1, {"a": "คลาวด์", "b": "คราว"}, ["คลาวด์", "คราว"])
    assert OpenAICompatible("http://x/v1", "m").decide(span, None) == 2
    assert sent["reasoning_effort"] == "none" and sent["max_tokens"] == 8


def test_openthai_offline_collapses_loops():
    from thai_asr_ensemble.engines import get_engine
    e = get_engine("openthai_offline")
    e.pipe = lambda paths, **kw: [{"text": "ครับ" * 9} for _ in paths]
    assert e.transcribe(["a.wav"]) == ["ครับครับ"]


# ---------- speakers ----------

def test_turns_cover_everything_and_skip_interjections():
    from thai_asr_ensemble.diarize import to_turns
    segs = [(1.0, 10.0, 3), (4.0, 4.5, 0), (5.0, 8.0, 0), (12.0, 20.0, 0), (19.0, 30.0, 3)]
    turns = to_turns(segs, 33.0)
    assert turns == [(0.0, 11.0, "ผู้พูด 1"), (11.0, 19.5, "ผู้พูด 2"), (19.5, 33.0, "ผู้พูด 1")]
    assert to_turns([], 5.0) == [(0.0, 5.0, None)]


def test_clips_never_cross_a_turn():
    from thai_asr_ensemble.vad import plan_turns
    segs = plan_turns([(0.0, 11.0, "A"), (11.0, 20.0, "B")], [(1.0, 19.0)], duration=20.0)
    assert [(s[1] <= 11.0 or s[0] >= 11.0, s[2]) for s in segs] == [(True, "A"), (True, "B")]


def test_speaker_reaches_the_exports(tmp_path):
    r = combine_segment(Segment(0, 0, 2, {"visai": "สวัสดีครับ"}, "ผู้พูด 1"), ["visai"])
    paths = write_all([r], str(tmp_path))
    assert "ผู้พูด 1: สวัสดีครับ" in Path(paths["srt"]).read_text(encoding="utf-8")
    with zipfile.ZipFile(paths["docx"]) as z:
        assert "ผู้พูด 1" in z.read("word/document.xml").decode("utf-8")


# ---------- summary ----------

def test_summary_reads_every_part_then_merges():
    from thai_asr_ensemble.summarize import NOTES, final_prompt, summarize
    calls = []

    def chat(system, user, model):
        calls.append((system, user))
        return f"- note {len(calls)}"

    rs = [{"start": k * 60, "speaker": "ผู้พูด 1", "text": "ก" * 2500} for k in range(5)]
    assert summarize(rs, "m", "lecture", chat) == "- note 4"
    assert [c[0] for c in calls] == [NOTES] * 3 + [final_prompt("lecture")]
    assert sum(c[1].count("ผู้พูด 1: ") for c in calls[:3]) == 5       # nothing dropped
    assert "[00:04:00]" in calls[2][1] and calls[3][1] == "- note 1\n\n- note 2\n\n- note 3"


def test_every_kind_has_its_own_headings():
    from thai_asr_ensemble.kinds import BY_KEY, menu_html
    from thai_asr_ensemble.summarize import final_prompt, notes_prompt
    menu = menu_html()
    assert len(BY_KEY) == 19 and len({v[0] for v in BY_KEY.values()}) == 19
    for key, (name, _, headings) in BY_KEY.items():
        assert f'<option value="{key}">{name}</option>' in menu
        assert all(f"## {h}\n" in final_prompt(key, "ก") for h in headings or ["ก"])
        assert key in ("meeting", "lecture") or (headings or ["ก"])[0] in notes_prompt(key, "ก")


def test_cut_off_summary_is_an_error(monkeypatch):
    import io
    import urllib.request
    from thai_asr_ensemble.summarize import ollama_chat
    reply = {"message": {"content": "ครึ่ง"}, "done_reason": "length"}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(reply).encode()))
    with pytest.raises(RuntimeError):
        ollama_chat("s", "u", "m")


# ---------- web ----------

def _result():
    r = combine_segment(Segment(7, 0, 5, {"visai": "ใช้คลาวด์นะ", "openthai": "ใช้คราวนะ", "typhoon": "ใช้เซิร์ฟนะ"},
                                "ผู้พูด 1"), ORDER)
    assert r["spans"] and r["spans"][0]["needs_human"]
    return r


def test_edit_one_word_keeps_the_rest_and_settles_the_span():
    from thai_asr_ensemble.web import accuracy, edit
    r = _result()
    voted = r["text"]
    k = next(i for i, p in enumerate(r["pieces"]) if p["span"] == 0)
    edit([r], {"seg": 7, "piece": k, "text": "Cloud"})
    assert "Cloud" in r["text"] and r["text"].startswith("ใช้") and not review_items([r])
    assert r["voted"] == voted and accuracy([r]) is None
    edit([r], {"seg": 7, "checked": True})
    a = accuracy([r])
    assert a["seconds"] == 5 and a["cer"]["โหวต"] > 0
    edit([r], {"rename": "ผู้พูด 1", "to": "พี่เอ"})
    assert r["speaker"] == "พี่เอ"
    with pytest.raises(ValueError):
        edit([r], {"rename": "พี่เอ", "to": " "})


def test_web_server(tmp_path):
    import http.client
    import threading
    from thai_asr_ensemble.web import make_server
    server = make_server(tmp_path, 0)           # the worker is not started: jobs stay queued
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        res = c.getresponse()
        return res.status, res.read(), res
    try:
        assert call("GET", "/")[0] == 200
        assert call("GET", "/api/jobs", Host="evil.example")[0] == 403
        assert call("POST", "/api/jobs?name=a.m4a", b"x")[0] == 403                     # no page header
        assert call("POST", "/api/jobs?name=a.exe", b"x", X_Transcript="1")[0] == 400
        status, body, _ = call("POST", "/api/jobs?name=a.m4a&speakers=1", b"abc", X_Transcript="1")
        job = json.loads(body)
        assert status == 200 and Path(job["source"]).read_bytes() == b"abc" and job["speakers"]
        d = tmp_path / job["id"]
        (d / "work").mkdir()
        (d / "work" / "audio16k.wav").write_bytes(bytes(range(100)))
        status, body, res = call("GET", f"/api/jobs/{job['id']}/audio", Range="bytes=10-19")
        assert status == 206 and body == bytes(range(10, 20)) and res.getheader("Content-Range") == "bytes 10-19/100"
        (d / "transcript.json").write_text(json.dumps({"segments": [_result()]}), encoding="utf-8")
        (d / "summary.md").write_text("## สรุปย่อ\n* **ข้อ** หนึ่ง [00:00:00]", encoding="utf-8")
        status, body, _ = call("POST", f"/api/jobs/{job['id']}/edit",
                               json.dumps({"seg": 7, "text": "แก้แล้ว <b>"}), X_Transcript="1")
        assert status == 200 and json.loads(body)["segments"][0]["text"] == "แก้แล้ว <b>"
        assert "แก้แล้ว" in call("GET", f"/api/jobs/{job['id']}/srt")[1].decode("utf-8")
        (tmp_path / "x.docx").write_bytes(call("GET", f"/api/jobs/{job['id']}/docx")[1])
        with zipfile.ZipFile(tmp_path / "x.docx") as z:
            assert "ข้อ หนึ่ง" in z.read("word/document.xml").decode("utf-8")
        prompt = call("GET", f"/api/jobs/{job['id']}/prompt")[1].decode("utf-8")
        assert call("GET", f"/api/jobs/{job['id']}/txt")[1].decode("utf-8") == "[00:00:00] ผู้พูด 1: แก้แล้ว <b>\n"
        assert "แก้แล้ว <b>" in prompt and "## งานที่ต้องทำ" in prompt and "บันทึกย่อ" not in prompt
        assert call("POST", "/api/jobs?name=a.m4a&kind=custom", b"x", X_Transcript="1")[0] == 400       # no headings
        kind = f"/api/jobs/{job['id']}/kind"
        assert call("POST", kind, b'{"kind": "nope"}', X_Transcript="1")[0] == 400
        body = json.dumps({"kind": "custom", "headings": " งบ ,\n## ปัญหา,, "})
        assert json.loads(call("POST", kind, body, X_Transcript="1")[1])["headings"] == "งบ, ปัญหา"
        prompt = call("GET", f"/api/jobs/{job['id']}/prompt")[1].decode("utf-8")
        assert "## สรุปย่อ\n## งบ\n## ปัญหา\n" in prompt and "มติและกฎ" not in prompt
        assert call("GET", "/api/jobs/..%2f..%2fx/docx")[0] == 404
        assert call("POST", f"/api/jobs/{job['id']}/retry", b"{}", X_Transcript="1")[0] == 400     # already queued
    finally:
        server.shutdown()
        server.server_close()


def test_interrupted_job_never_overwrites_corrections(tmp_path):
    from thai_asr_ensemble.web import Jobs
    jobs = Jobs(tmp_path)
    job = jobs.add(jobs.new_id(), "t", tmp_path / "gone.m4a", {"kind": "meeting"}, True)
    (tmp_path / job["id"] / "transcript.json").write_text('{"segments": []}', encoding="utf-8")
    jobs._cli = lambda *a: pytest.fail("must not run again")
    jobs._transcribe(job["id"])
