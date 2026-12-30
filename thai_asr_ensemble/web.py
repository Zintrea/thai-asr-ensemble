"""Local web page: add a recording, watch progress, listen, correct, download.

  python -m thai_asr_ensemble web

Standard library only. Listens on 127.0.0.1, refuses other Host names (DNS rebinding) and
POSTs without the page's own header (other sites cannot send it), so only this page can use it.
Each recording is a folder in jobs/: job.json, work/, transcript.json, summary.md.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import DEFAULT_ENGINES
from .evaluate import cer
from .export import to_docx, to_srt
from .kinds import check_kind, menu_html
from .pipeline import join_pieces
from .summarize import DEFAULT_MODEL, prompt_for_other_ai, summarize, transcript_lines, unload

ROOT = Path(__file__).resolve().parents[1]
MEETILY = Path.home() / "Music" / "meetily-recordings"
AUDIO_EXT = {".m4a", ".mp3", ".wav", ".mp4", ".aac", ".ogg", ".flac", ".webm", ".mov", ".mkv"}
STAGES = {"prepare": "เตรียมเสียงและแยกผู้พูด", "combine": "โหวตรวมผล", "summary": "สรุป"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """Replace in one step: a crash never leaves half a transcript."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


# ---------- editing ----------

def edit(results: list[dict], change: dict) -> None:
    """Apply one change from the page to the transcript, in place."""
    if "rename" in change:
        old, new = change["rename"], str(change["to"]).strip()
        if not new:
            raise ValueError("empty speaker name")
        for r in results:
            if r.get("speaker") == old:
                r["speaker"] = new
        return
    r = next(x for x in results if x["id"] == change["seg"])
    r.setdefault("voted", r["text"])
    if "checked" in change:
        r["checked"] = bool(change["checked"])
    elif "speaker" in change:
        r["speaker"] = str(change["speaker"]).strip() or None
    elif "piece" in change:             # one highlighted word: keep the other highlights
        p = r["pieces"][change["piece"]]
        p["text"], p["level"] = str(change["text"]).strip(), "edited"
        if p.get("span") is not None:
            r["spans"][p["span"]].update(decision=p["text"], decided_by="human", needs_human=False)
        r["text"] = join_pieces([q["text"] for q in r["pieces"]])
    else:
        r["text"] = " ".join(str(change["text"]).split())
        r["pieces"] = [{"text": r["text"], "level": "edited", "span": None}]
        for sp in r["spans"]:
            sp.update(decided_by="human", needs_human=False)


def accuracy(results: list[dict]) -> dict | None:
    """Real error rate of the vote and of each engine, on the segments a human has checked."""
    done = [r for r in results if r.get("checked")]
    if not done:
        return None
    ref = " ".join(r["text"] for r in done)
    systems = {"โหวต": " ".join(r.get("voted", r["text"]) for r in done)}
    for e in done[0]["raw"]:
        systems[e] = " ".join(r["raw"].get(e, "") for r in done)
    return {"seconds": sum(r["end"] - r["start"] for r in done),
            "cer": {k: round(100 * cer(ref, t), 1) for k, t in systems.items()}}


# ---------- jobs ----------

class Jobs:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.queue: queue.Queue = queue.Queue()

    def start(self) -> None:
        for job in reversed(self.list()):       # finish what a restart interrupted
            if job["status"] in ("queued", "running"):
                self.queue.put((job["id"], "all"))
        threading.Thread(target=self._work, daemon=True).start()

    def dir(self, job_id: str) -> Path:
        d = self.root / job_id
        if not re.fullmatch(r"[0-9a-f-]+", job_id) or not (d / "job.json").exists():
            raise KeyError(job_id)
        return d

    def list(self) -> list[dict]:
        return [read_json(p) for p in sorted(self.root.glob("*/job.json"), reverse=True)]

    def update(self, job_id: str, **kw) -> dict:
        with self.lock:
            path = self.dir(job_id) / "job.json"
            job = read_json(path) | kw
            write_json(path, job)
            return job

    def new_id(self) -> str:
        return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

    def add(self, job_id: str, title: str, source: Path, kind: dict, speakers: bool) -> dict:
        d = self.root / job_id
        d.mkdir(exist_ok=True)
        job = {"id": job_id, "title": title, "source": str(source), **kind, "speakers": speakers,
               "status": "queued", "stage": "", "error": "", "created": time.strftime("%Y-%m-%d %H:%M")}
        write_json(d / "job.json", job)
        self.queue.put((job_id, "all"))
        return job

    def _work(self) -> None:
        while True:
            job_id, what = self.queue.get()
            try:
                self.update(job_id, status="running", error="")
                if what == "all":
                    self._transcribe(job_id)
                self._summarize(job_id)
                self.update(job_id, status="done", stage="")
            except Exception as e:      # shown on the page; the retry button resumes
                try:
                    self.update(job_id, status="error", error=str(e)[-600:])
                except KeyError:
                    pass                # folder deleted by the user meanwhile

    def _cli(self, d: Path, *args: str) -> None:
        """Each step is its own process, so its GPU memory is free before the next one."""
        env = os.environ | {"HF_HOME": str(ROOT / ".hf"), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        with open(d / "log.txt", "a", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, "-m", "thai_asr_ensemble", *args], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            tail = (d / "log.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            raise RuntimeError(f"ขั้น {args[0]} ไม่สำเร็จ: " + " / ".join(tail))

    def _transcribe(self, job_id: str) -> None:
        d = self.dir(job_id)
        job = read_json(d / "job.json")
        work = d / "work"
        if (d / "transcript.json").exists():
            return                      # never overwrite corrections
        if not (work / "segments.json").exists():
            self.update(job_id, stage=STAGES["prepare"])
            self._cli(d, "prepare", job["source"], "--out", str(work), *(["--speakers"] if job["speakers"] else []))
            if Path(job["source"]).parent == d:
                Path(job["source"]).unlink()    # our uploaded copy; work/audio16k.wav is kept
        if not read_json(work / "segments.json"):
            raise RuntimeError("ไม่พบเสียงพูดในไฟล์นี้")
        for k, e in enumerate(DEFAULT_ENGINES, 1):
            self.update(job_id, stage=f"ถอดเสียง {k}/{len(DEFAULT_ENGINES)} ({e})")
            self._cli(d, "transcribe", str(work), "--engines", e)
        self.update(job_id, stage=STAGES["combine"])
        self._cli(d, "combine", str(work / "segments_hyps.json"), "--out", str(d), "--title", job["title"])

    def _summarize(self, job_id: str) -> None:
        d = self.dir(job_id)
        job = read_json(d / "job.json")
        with self.lock:
            results = read_json(d / "transcript.json")["segments"]

        def progress(done, total):
            self.update(job_id, stage=f"{STAGES['summary']} {done + 1}/{total}")
        try:
            text = summarize(results, DEFAULT_MODEL, job["kind"], progress=progress,
                             headings=job.get("headings", ""))
        finally:
            unload(DEFAULT_MODEL)
        write_text(d / "summary.md", text)

    def detail(self, job_id: str) -> dict:
        d = self.dir(job_id)
        out = {"job": read_json(d / "job.json"), "segments": [], "summary": "", "accuracy": None}
        if (d / "transcript.json").exists():
            with self.lock:
                rs = read_json(d / "transcript.json")["segments"]
            out["accuracy"] = accuracy(rs)
            out["segments"] = [{
                "id": r["id"], "start": r["start"], "end": r["end"], "speaker": r.get("speaker"),
                "text": r["text"], "checked": r.get("checked", False),
                "pieces": [{"text": p["text"], "level": p["level"],
                            "options": r["spans"][p["span"]]["options"] if p.get("span") is not None else []}
                           for p in r["pieces"]]} for r in rs]
        if (d / "summary.md").exists():
            out["summary"] = (d / "summary.md").read_text(encoding="utf-8")
        return out

    def change(self, job_id: str, change: dict) -> dict:
        path = self.dir(job_id) / "transcript.json"
        with self.lock:
            data = read_json(path)
            edit(data["segments"], change)
            write_json(path, data)
        return self.detail(job_id)


def meetily_recordings() -> list[dict]:
    out = []
    for d in MEETILY.glob("*") if MEETILY.exists() else []:
        audio = next((f for f in sorted(d.glob("audio.*")) if f.suffix.lower() in AUDIO_EXT), None)
        if audio:
            out.append({"folder": d.name, "file": str(audio), "size": audio.stat().st_size,
                        "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(audio.stat().st_mtime))})
    return sorted(out, key=lambda x: x["date"], reverse=True)


# ---------- HTTP ----------

class Handler(BaseHTTPRequestHandler):
    jobs: Jobs
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200, **headers) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _handle(self, fn) -> None:
        try:
            if not self._host_ok():
                return self._json({"error": "forbidden"}, 403)
            fn(urlparse(self.path))
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (KeyError, StopIteration, IndexError, FileNotFoundError):
            self._json({"error": "ไม่พบรายการนี้"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)

    def do_GET(self) -> None:
        self._handle(self._get)

    def do_POST(self) -> None:
        self._handle(self._post)

    def _get(self, url) -> None:
        parts = [unquote(p) for p in url.path.strip("/").split("/")]
        if url.path == "/":
            page = Path(__file__).with_name("web.html").read_text(encoding="utf-8").replace("<!--kinds-->", menu_html()).encode("utf-8")
            return self._send(page, "text/html; charset=utf-8",
                              Content_Security_Policy="default-src 'self' 'unsafe-inline'; img-src data:; frame-ancestors 'none'")
        if parts == ["api", "jobs"]:
            return self._json({"jobs": self.jobs.list(), "meetily": meetily_recordings()})
        if parts[:2] == ["api", "jobs"] and len(parts) == 3:
            return self._json(self.jobs.detail(parts[2]))
        if parts[:2] == ["api", "jobs"] and len(parts) == 4:
            d = self.jobs.dir(parts[2])
            if parts[3] == "audio":
                return self._audio(d / "work" / "audio16k.wav")
            return self._download(d, parts[3])
        raise KeyError(url.path)

    def _download(self, d: Path, what: str) -> None:
        job = read_json(d / "job.json")
        title = job["title"]
        summary = (d / "summary.md").read_text(encoding="utf-8") if (d / "summary.md").exists() else ""
        out = d / f"transcript.{what}"
        with self.jobs.lock:
            results = read_json(d / "transcript.json")["segments"]
            if what in ("prompt", "txt"):
                text = (prompt_for_other_ai(results, job["kind"], job.get("headings", "")) if what == "prompt"
                        else "\n".join(transcript_lines(results)) + "\n")
                name = quote(title) + ("-prompt.txt" if what == "prompt" else ".txt")
                return self._send(text.encode("utf-8"), "text/plain; charset=utf-8",
                                  Content_Disposition=f"attachment; filename*=UTF-8''{name}")
            if what == "docx":
                to_docx(results, str(out), title=title, summary=summary)
                ctype = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            elif what == "srt":
                to_srt(results, str(out))
                ctype = "application/x-subrip"
            else:
                raise KeyError(what)
            body = out.read_bytes()
        self._send(body, ctype, Content_Disposition=f"attachment; filename*=UTF-8''{quote(title)}.{what}")

    def _audio(self, path: Path) -> None:
        """Byte ranges, so the player can jump inside a two-hour file."""
        size = path.stat().st_size
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        start = int(m[1]) if m else 0
        end = min(int(m[2]) if m and m[2] else size - 1, size - 1)
        if start > end:
            return self._send(b"", "audio/wav", 416, Content_Range=f"bytes */{size}")
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if m:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _post(self, url) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("X-Transcript") != "1":
            self.close_connection = True
            return self._json({"error": "forbidden"}, 403)
        parts = [unquote(p) for p in url.path.strip("/").split("/")]
        if parts == ["api", "jobs"]:
            return self._add({k: v[0] for k, v in parse_qs(url.query).items()}, length)
        if length > 5_000_000:
            self.close_connection = True
            raise ValueError("too large")
        body = json.loads(self.rfile.read(length) or b"{}")
        job_id, action = parts[2], parts[3]
        self.jobs.dir(job_id)
        if action == "edit":
            return self._json(self.jobs.change(job_id, body))
        if action == "kind":
            return self._json(self.jobs.update(job_id, **check_kind(str(body["kind"]), str(body.get("headings", "")))))
        if action == "summary":
            write_text(self.jobs.dir(job_id) / "summary.md", str(body["text"]))
            return self._json({"ok": True})
        if action in ("retry", "summarize"):
            if read_json(self.jobs.dir(job_id) / "job.json")["status"] in ("queued", "running"):
                raise ValueError("งานนี้กำลังทำอยู่")
            job = self.jobs.update(job_id, status="queued", stage="", error="")
            self.jobs.queue.put((job_id, "all" if action == "retry" else "summary"))
            return self._json(job)
        raise KeyError(action)

    def _add(self, q: dict, length: int) -> None:
        job_id, speakers = self.jobs.new_id(), q.get("speakers") == "1"
        try:
            kind = check_kind(q.get("kind", "meeting"), q.get("headings", ""))
        except ValueError:
            self.close_connection = True        # the upload was not read
            raise
        if "meetily" in q:
            rec = next(r for r in meetily_recordings() if r["folder"] == q["meetily"])
            return self._json(self.jobs.add(job_id, rec["folder"], Path(rec["file"]), kind, speakers))
        name = Path(q.get("name", ""))
        if name.suffix.lower() not in AUDIO_EXT or not length:
            self.close_connection = True
            raise ValueError("ไฟล์นี้ไม่ใช่เสียงหรือวิดีโอที่รองรับ")
        d = self.jobs.root / job_id
        d.mkdir()
        dest = d / f"upload{name.suffix.lower()}"
        with open(dest, "wb") as f:
            left = length
            while left:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    raise ConnectionError("upload stopped")     # no job.json yet, so it never shows up
                f.write(chunk)
                left -= len(chunk)
        self._json(self.jobs.add(job_id, name.stem, dest, kind, speakers))


def make_server(root: Path, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"jobs": Jobs(root)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(ROOT / "jobs", port)
    server.RequestHandlerClass.jobs.start()
    url = f"http://127.0.0.1:{port}/"
    print(f"{url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
