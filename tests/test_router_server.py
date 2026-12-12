#!/usr/bin/env python3
"""
Router service test — no GPU. A fake Colibrì (echoes the last user message)
stands in for the model server, and model loads are recorded instead of run.
Tests: model names, the note on non-stream and stream answers, override
prefixes (stripped before the model sees them), loading, GPU-busy refusal,
ROUTER_ASK=switch, and the in-flight guard on /switch.

Usage:
    python tests/test_router_server.py
"""
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp()
for role, name in (("LIGHT", "Qwen3-4B"), ("HEAVY", "Qwen3.6"), ("CODE", "Inkling")):
    os.environ[f"LOCAL_{role}_DIR"] = f"/models/{role.lower()}"
    os.environ[f"LOCAL_{role}_NAME"] = name
os.environ["LOCAL_COLI"] = "/opt/coli"

import router_server as rs            # noqa: E402  (env must be set first)
from core import local_router as lr   # noqa: E402

GRN = "\033[32m"; RED = "\033[31m"; YLW = "\033[33m"; RST = "\033[0m"
failures = 0


def check(label, got, want):
    global failures
    if got == want:
        print(f"  {GRN}✓{RST} {label}")
    else:
        failures += 1
        print(f"  {RED}✗{RST} {label}: got {got!r}, want {want!r}")


def hdr(msg):
    print(f"\n{YLW}── {msg}{RST}")


# ── Fake Colibrì ──────────────────────────────────────────────────────────────
class FakeColi(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok"} if self.path == "/health" else {"data": [{"id": "local"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] != "local":
            self.send_response(404); self.end_headers(); return
        said = body["messages"][-1]["content"]
        echo = f"echo: {said[:40]}"
        if not body.get("stream"):
            return self._send({"choices": [{"index": 0, "message": {"role": "assistant", "content": echo}}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in (echo[:6], echo[6:]):
            chunk = {"choices": [{"index": 0, "delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


os.environ["LOCAL_PORT"] = str(serve(FakeColi))
ROUTER = f"http://127.0.0.1:{serve(rs.Handler)}"

# ── Stand-ins for the GPU side ────────────────────────────────────────────────
state = {"loaded": "light", "gpu": 50, "switches": []}
lr.loaded_role = lambda: state["loaded"]
lr.gpu_used_mib = lambda: state["gpu"]


def fake_switch(role):
    state["switches"].append(role)
    state["loaded"] = role
    return {"ok": True, "role": role, "name": role, "seconds": 0.0}


lr.switch = fake_switch


def post(path, body, raw=False):
    req = urllib.request.Request(ROUTER + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
            return r.status, dict(r.headers), (data if raw else json.loads(data))
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read())


def chat(text, model="auto", stream=False):
    return post("/v1/chat/completions",
                {"model": model, "stream": stream, "messages": [{"role": "user", "content": text}]}, raw=stream)


def answer(resp):
    return resp[2]["choices"][0]["message"]["content"]


THREAD = ("Summarise the plan.\nFrom: Priya\nSubject: offsite\nMoved to Friday.\n\n"
          "On Mon, Lee wrote:\nCan I dial in?")

hdr("models")
with urllib.request.urlopen(ROUTER + "/v1/models") as r:
    check("lists auto/light/heavy/code/loaded", [m["id"] for m in json.load(r)["data"]],
          ["auto", "light", "heavy", "code", "loaded"])
check("unknown model → 404", chat("hi", model="gpt-4")[0], 404)

hdr("auto, light loaded")
r = chat("draft a polite reply to Priya")
check("email → answered, no note", answer(r), "echo: draft a polite reply to Priya")
check("header says use", r[1].get("X-Router-Action"), "use")
r = chat(THREAD)
check("thread → loaded model answers with a note first", answer(r).startswith("[router: Qwen3.6 would suit this better"), True)
check("note offers /heavy", "resend with /heavy" in answer(r), True)
check("no reload happened", state["switches"], [])

hdr("streaming")
r = chat(THREAD, stream=True)
events = [json.loads(l[6:]) for l in r[2].decode().split("\n\n") if l.startswith("data: {")]
check("first chunk is the note", events[0]["choices"][0]["delta"]["content"].startswith("[router:"), True)
check("then the model's chunks", "".join(e["choices"][0]["delta"]["content"] for e in events[1:]), "echo: Summarise the plan.\nFrom: Priya\nSubject:")
check("ends with [DONE]", r[2].decode().rstrip().endswith("data: [DONE]"), True)

hdr("overrides")
r = chat("/heavy say hi")
check("prefix → switch to heavy", state["switches"], ["heavy"])
check("prefix stripped before the model sees it", answer(r), "echo: say hi")
r = chat("draft a reply", model="light")
check("model=light with heavy loaded → switch to light", state["switches"][-1], "light")
state["switches"].clear(); state["loaded"] = "heavy"
r = chat("fix main.py", model="loaded")
check("model=loaded → no switch even for code", state["switches"], [])
check("…and no note", answer(r), "echo: fix main.py")

hdr("loading and the GPU")
state["loaded"] = None
chat("draft a reply")
check("nothing loaded → loads light", state["switches"], ["light"])
state["loaded"], state["gpu"] = None, 3500
r = chat("draft a reply")
check("GPU busy, nothing loaded → 503", (r[0], r[2]["error"]["type"]), (503, "gpu_busy"))
state["gpu"], state["loaded"] = 50, "light"
os.environ["ROUTER_ASK"] = "switch"
state["switches"].clear()
r = chat(THREAD)
check("ROUTER_ASK=switch → swaps instead of noting", (state["switches"], answer(r).startswith("[router")), (["heavy"], False))
del os.environ["ROUTER_ASK"]

hdr("control endpoints")
rs._inflight = 1
check("/switch refused while a request is in flight", post("/switch", {"role": "heavy"})[0], 409)
rs._inflight = 0
check("/switch bad role → 400", post("/switch", {"role": "big"})[0], 400)
state["loaded"] = "light"
r = post("/route", {"task": THREAD})
check("/route gives a decision only", (r[2]["action"], r[2]["target"]), ("ask", "heavy"))

print(f"\n{GRN if not failures else RED}{failures} failure(s){RST}")
sys.exit(1 if failures else 0)
