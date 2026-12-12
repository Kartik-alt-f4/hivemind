#!/usr/bin/env python3
"""
Local router service — one OpenAI-compatible endpoint in front of the local
Colibrì models, for any client (AI hub, dnd-engine, HiveMind, curl).

  POST /v1/chat/completions    model = auto | light | heavy | code | loaded
  GET  /v1/models
  GET  /health                 loaded model, GPU memory, configured roles
  POST /route {task}           decision only — for clients that can ask the user
  POST /route/choice {id, choice}
  POST /switch {role}          load a model now
  POST /stop                   unload it, free the GPU

Routing is core/local_router.py — the same rules, overrides and log as hm.
A /light /heavy /code /fast prefix on the last user message works here too,
and is stripped before the model sees it.

A plain API client can't show a "Switch? [Enter / s]" prompt, so when the
router would rather swap out the loaded model it answers with the loaded one
and puts a one-line note first ("… resend with /heavy to switch"). Nobody
waits on a reload they didn't ask for. ROUTER_ASK=switch swaps instead.
When nothing is loaded it just loads the best model.

Decisions and loads run under one lock, and a request in flight counts as
busy, so two clients can never swap the model out from under each other.

Stdlib only — runs without HiveMind's packages. Config: LOCAL_* from the
environment, else from ~/.config/hivemind/.env (or --env FILE).

Usage:
    python3 router_server.py            # 127.0.0.1:8100 (ROUTER_PORT)
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import local_router as lr   # noqa: E402

# model name → the override it stands for ("" = let the router decide)
MODEL_NAMES = {"auto": "", "light": "/light ", "heavy": "/heavy ", "code": "/code ", "loaded": "/fast "}

_decide_lock = threading.Lock()     # one decision/load at a time
_inflight = 0                       # requests being answered by the loaded model
_inflight_lock = threading.Lock()


_preset = set(os.environ)          # real environment variables always win over the file
_env_file: Path | None = None
_env_mtime = 0.0
_env_keys: set[str] = set()


def load_env_file(path: Path):
    """KEY=VALUE lines into os.environ (variables set in the real environment
    win). Called again whenever the file changes, so a model swap
    (swap_model.py) takes effect without restarting the service."""
    global _env_file, _env_mtime, _env_keys
    _env_file, _env_mtime = path, path.stat().st_mtime
    seen = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key not in _preset:
            os.environ[key] = val.split(" #")[0].strip().strip("\"'")
            seen.add(key)
    for gone in _env_keys - seen:
        os.environ.pop(gone, None)
    _env_keys = seen


def reload_env_if_changed():
    try:
        if _env_file and _env_file.stat().st_mtime != _env_mtime:
            load_env_file(_env_file)
            print(f"[router] config changed — reloaded {_env_file}", file=sys.stderr)
    except OSError:
        pass


# ── Request helpers ───────────────────────────────────────────────────────────

def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _strip_prefix(message: dict, stripped: str):
    """Put the prefix-free text back into the user message the model will see."""
    if isinstance(message.get("content"), list):
        parts = [p for p in message["content"] if not (isinstance(p, dict) and p.get("type") == "text")]
        message["content"] = [{"type": "text", "text": stripped}] + parts
    else:
        message["content"] = stripped


def plan(body: dict) -> tuple[str, list]:
    """→ (task text for the router, messages to forward). The task carries an
    override prefix when the user typed one or the model name implies one."""
    messages = [dict(m) for m in body.get("messages") or [] if isinstance(m, dict)]
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    text = _text_of(messages[users[-1]].get("content")) if users else ""
    _forced, overridden, stripped = lr.parse_override(text)
    if overridden:
        _strip_prefix(messages[users[-1]], stripped)
        return text, messages
    return MODEL_NAMES[body.get("model", "auto")] + text, messages


def note_for(d: lr.Decision, served: str, busy: bool) -> str:
    """One line explaining why the answer comes from a model the router
    wouldn't have picked — empty when the served model covers the job."""
    if lr.covers(served, d.target):
        return ""
    if busy:
        return (f"[router: {d.target_name} would suit this better ({d.reason}), "
                f"but another request is using {d.loaded_name}, so it stayed loaded]")
    return (f"[router: {d.target_name} would suit this better ({d.reason}) — "
            f"resend with /{d.target} to switch (~10 s reload)]")


def _ascii(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1")


# ── HTTP ──────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    server_version = "local-router/1"

    def log_message(self, fmt, *args):
        print(f"[router] {self.address_string()} {fmt % args}", file=sys.stderr)

    def _json(self, code: int, obj: dict, headers: dict | None = None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, _ascii(v))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code: int, message: str, kind: str = "router_error"):
        self._json(code, {"error": {"message": message, "type": kind}})

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {}

    # ── GET ───────────────────────────────────────────────────────────────────

    def do_GET(self):
        reload_env_if_changed()
        if self.path == "/health":
            return self._json(200, {"status": "ok", "inflight": _inflight, **lr.status()})
        if self.path == "/v1/models":
            now = int(time.time())
            return self._json(200, {"object": "list", "data": [
                {"id": name, "object": "model", "created": now, "owned_by": "local-router"}
                for name in MODEL_NAMES]})
        self._error(404, f"no route {self.path}")

    # ── POST ──────────────────────────────────────────────────────────────────

    def do_POST(self):
        reload_env_if_changed()
        body = self._body()
        if self.path == "/v1/chat/completions":
            return self._chat(body)
        if self.path == "/route":
            d = lr.decide(str(body.get("task", "")), busy=_inflight > 0)
            return self._json(200, {"enabled": True, **d.to_dict()})
        if self.path == "/route/choice":
            lr.record_choice(str(body.get("id", "")), str(body.get("choice", "")))
            return self._json(200, {"ok": True})
        if self.path in ("/switch", "/stop"):
            role = body.get("role")
            if self.path == "/switch" and role not in lr.ROLES:
                return self._json(400, {"ok": False, "error": f"role must be one of {', '.join(lr.ROLES)}"})
            with _decide_lock:
                if _inflight > 0:
                    return self._json(409, {"ok": False, "error": f"{_inflight} request(s) still running on the loaded model"})
                return self._json(200, lr.switch(role) if self.path == "/switch" else lr.stop())
        self._error(404, f"no route {self.path}")

    def _chat(self, body: dict):
        global _inflight
        model = body.get("model", "auto")
        if model not in MODEL_NAMES:
            return self._error(404, f"The model `{model}` does not exist — use one of: {', '.join(MODEL_NAMES)}",
                               "model_not_found")
        task, messages = plan(body)

        with _decide_lock:
            busy = _inflight > 0
            d = lr.decide(task, busy=busy)
            if d.action == "wait":
                return self._error(503, d.message, "gpu_busy")
            if d.action == "switch" or (d.action == "ask" and os.environ.get("ROUTER_ASK") == "switch"):
                r = lr.switch(d.target)
                if not r.get("ok"):
                    return self._error(503, r.get("error", "switch failed"), "load_failed")
                served = d.target
            else:
                served = d.loaded
            upstream_id = lr._server_up()
            if upstream_id is None:
                return self._error(502, "no local model is answering — try again", "upstream_down")
            with _inflight_lock:
                _inflight += 1

        try:
            note = note_for(d, served, busy)
            served_name = d.target_name if served == d.target else d.loaded_name
            self._forward({**body, "model": upstream_id, "messages": messages}, note, {
                "X-Router-Model": served_name, "X-Router-Role": str(served),
                "X-Router-Action": d.action, "X-Router-Reason": d.reason,
            })
        finally:
            with _inflight_lock:
                _inflight -= 1

    def _forward(self, body: dict, note: str, headers: dict):
        req = urllib.request.Request(
            lr._base() + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            up = urllib.request.urlopen(req, timeout=int(os.environ.get("ROUTER_TIMEOUT", "1800")))
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        except (urllib.error.URLError, OSError) as e:
            return self._error(502, f"local model unreachable: {e}", "upstream_down")

        with up:
            if not body.get("stream"):
                payload = json.loads(up.read())
                if note and payload.get("choices"):
                    msg = payload["choices"][0].setdefault("message", {})
                    msg["content"] = f"{note}\n\n{msg.get('content') or ''}"
                return self._json(up.status, payload, headers)

            self.send_response(up.status)
            self.send_header("Content-Type", up.headers.get("Content-Type", "text/event-stream"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for k, v in headers.items():
                self.send_header(k, _ascii(v))
            self.end_headers()
            try:
                if note:
                    chunk = {"id": "router-note", "object": "chat.completion.chunk",
                             "created": int(time.time()), "model": body["model"],
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": note + "\n\n"},
                                          "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                while line := up.readline():
                    self.wfile.write(line)
                    if line in (b"\n", b"\r\n"):
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass   # client went away mid-stream


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible router in front of local Colibrì models")
    ap.add_argument("--env", default=str(Path.home() / ".config/hivemind/.env"),
                    help="KEY=VALUE file with the LOCAL_* settings (default: %(default)s)")
    ap.add_argument("--port", type=int, default=None, help="listen port (default ROUTER_PORT or 8100)")
    args = ap.parse_args()
    if Path(args.env).is_file():
        load_env_file(Path(args.env))
    if not lr.enabled():
        sys.exit("No local models configured: set LOCAL_COLI and LOCAL_<ROLE>_DIR (see .env.example).")
    port = args.port or int(os.environ.get("ROUTER_PORT", "8100"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    roles = ", ".join(f"{r}={m.name}" for r, m in lr.configured_models().items())
    print(f"[router] listening on http://127.0.0.1:{port}/v1 — {roles}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
