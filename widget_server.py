#!/usr/bin/env python3
"""
HiveMind Widget Server
FastAPI + WebSocket bridge between the AGS widget and the agent cluster.

Endpoints:
  GET  /health          → {"ok": true, "providers": [...]}
  POST /chat            → streams JSON lines over HTTP (SSE-style)
  WS   /ws/chat         → WebSocket streaming

Config: loads from ~/.config/hivemind/.env first, falls back to repo .env
Token tracking: in-memory, per-source (per API key), resets at 00:00 America/New_York
"""

import asyncio
import json
import os
import sys
import time
import datetime
from pathlib import Path
from typing import AsyncIterator

# ── Config path resolution ────────────────────────────────────────────────────
CONFIG_PATHS = [
    Path.home() / ".config/hivemind/.env",   # preferred — safe, user-owned
    Path(__file__).parent / ".env",           # fallback — repo location
]

_env_loaded = False
for _p in CONFIG_PATHS:
    if _p.exists():
        from dotenv import load_dotenv
        load_dotenv(_p)
        print(f"[server] loaded config from {_p}", file=sys.stderr)
        _env_loaded = True
        break

if not _env_loaded:
    print("[server] WARNING: no .env found in config paths", file=sys.stderr)

# Add repo root to path so we can import the cluster modules
REPO_ROOT = Path(__file__).parent
sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from core import local_router

# ── Token meter ───────────────────────────────────────────────────────────────
# Tracks per-SOURCE (physical API key) usage — never a single "winner" source
# guessed after the fact. Each request's actual per-key deltas (calls + real
# token usage, read back from core.providers.ApiKey — see core/llm.py where
# each call records usage against the one key that made it) are added here.
# Resets at 00:00 America/New_York, same boundary as the per-key daily caps.
# In-memory only — no persistence across process restarts.

from core.providers import EST

class TokenMeter:
    def __init__(self):
        self._day: str = ""
        self.day_total: int = 0
        self.session_total: int = 0
        self._by_key_tokens: dict[str, int] = {}   # real usage per source id (e.g. "groq1")
        self._by_key_calls: dict[str, int] = {}
        self._reset_day()

    def _today(self) -> str:
        return datetime.datetime.now(EST).date().isoformat()

    def _reset_day(self):
        self._day = self._today()
        self.day_total = 0
        self._by_key_tokens = {}
        self._by_key_calls = {}

    def _check_rollover(self):
        if self._today() != self._day:
            self._reset_day()

    def add(self, per_key_tokens: dict[str, int], per_key_calls: dict[str, int]) -> int:
        """Record this request's real per-source deltas. Returns total tokens added."""
        self._check_rollover()
        total = sum(per_key_tokens.values())
        self.day_total += total
        self.session_total += total
        for label, n in per_key_tokens.items():
            self._by_key_tokens[label] = self._by_key_tokens.get(label, 0) + n
        for label, n in per_key_calls.items():
            self._by_key_calls[label] = self._by_key_calls.get(label, 0) + n
        return total

    def snapshot(self) -> dict:
        self._check_rollover()
        return {
            "day_total": self.day_total,
            "session_total": self.session_total,
            "by_key_tokens": dict(self._by_key_tokens),
            "by_key_calls": dict(self._by_key_calls),
            "reset_at": "00:00 America/New_York",
        }

METER = TokenMeter()

# ── Per-request sudo queues ───────────────────────────────────────────────────
# Maps request_id -> asyncio.Queue that receives the password string from /sudo-input.
_sudo_queues: dict[str, asyncio.Queue] = {}

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="HiveMind Widget Server", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Health endpoint ───────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    try:
        from core.providers import get_pool
        pool = get_pool()
        providers = [f"{p.name}({p.model_class.value})" for p in pool.tiers]
        # Daily usage table — ONE row per physical key (pool.key_table() already
        # dedupes keys shared across CLASS_ blocks; see its docstring for why
        # that matters). Includes tokens_today / daily_limit / daily_exhausted.
        key_health = pool.key_table()
        local = await _local_status() if local_router.enabled() else None
        return {"ok": True, "providers": providers, "tokens": METER.snapshot(), "key_health": key_health,
                "local": local}
    except Exception as e:
        return {"ok": False, "error": str(e), "providers": [], "tokens": METER.snapshot(), "key_health": []}

# ── Sudo password injection ───────────────────────────────────────────────────
@app.post("/sudo-input")
async def sudo_input(body: dict):
    """Receive a sudo password from hm and deliver it to the waiting agent."""
    req_id = body.get("request_id", "")
    password = body.get("password", "")
    q = _sudo_queues.get(req_id)
    if q is None:
        return {"ok": False, "error": "no pending sudo request for that id"}
    await q.put(password)
    return {"ok": True}

# ── Local model routing ───────────────────────────────────────────────────────
# One GPU holds one local model; core/local_router.py picks which, once per
# task. hm calls /route before /chat, asks the user when the answer is "ask",
# and calls /local/switch to load. Router calls block (HTTP probes, a model
# load can take minutes), so they run in a thread instead of stalling the
# event loop for every other request.

_active_tasks = 0   # tasks running now — a switch would pull the model out from under them

# With LOCAL_ROUTER_URL set (router_server.py running), that service owns the
# GPU: every app's requests go through it, so it alone knows what is in
# flight. These endpoints then just relay to it instead of loading models here.
_ROUTER_URL = os.environ.get("LOCAL_ROUTER_URL", "").strip().rstrip("/")


async def _router(method: str, path: str, body: dict | None = None) -> dict:
    import httpx
    async with httpx.AsyncClient(timeout=None) as client:
        resp = await client.request(method, _ROUTER_URL + path, json=body)
        return resp.json()


async def _local_status() -> dict:
    if _ROUTER_URL:
        return await _router("GET", "/health")
    return await asyncio.to_thread(local_router.status)


@app.get("/local")
async def local_status():
    return await _local_status()


@app.post("/route")
async def route(body: dict):
    task = (body.get("task") or "").strip()
    if not local_router.enabled():
        return {"enabled": False, "task": task}
    if _ROUTER_URL:
        return await _router("POST", "/route", {"task": task})
    d = await asyncio.to_thread(local_router.decide, task, busy=_active_tasks > 0)
    return {"enabled": True, **d.to_dict()}


@app.post("/route/choice")
async def route_choice(body: dict):
    if _ROUTER_URL:
        return await _router("POST", "/route/choice", body)
    local_router.record_choice(str(body.get("id", "")), str(body.get("choice", "")))
    return {"ok": True}


@app.post("/local/switch")
async def local_switch(body: dict):
    role = body.get("role")
    if role not in local_router.ROLES:
        return {"ok": False, "error": f"role must be one of {', '.join(local_router.ROLES)}"}
    if _active_tasks > 0:
        return {"ok": False, "error": f"{_active_tasks} task(s) still running on the loaded model"}
    if _ROUTER_URL:
        return await _router("POST", "/switch", {"role": role})
    return await asyncio.to_thread(local_router.switch, role)


@app.post("/local/stop")
async def local_stop():
    if _active_tasks > 0:
        return {"ok": False, "error": f"{_active_tasks} task(s) still running on the loaded model"}
    if _ROUTER_URL:
        return await _router("POST", "/stop")
    return await asyncio.to_thread(local_router.stop)

# ── Core task runner ──────────────────────────────────────────────────────────
async def _run_task(task: str, cwd: str | None = None, request_id: str | None = None,
                     allow_shell: bool = False) -> AsyncIterator[dict]:
    """Run a HiveMind task and yield status/result dicts as it progresses."""
    import uuid as _uuid
    from agents.node import AgentNode, AgentRole
    from core.providers import get_pool
    from pathlib import Path

    # No registry reset needed here — AgentNode.registry is created fresh per
    # root task (see AgentNode.__post_init__), not a shared module global.
    # That's what makes two concurrent requests on this same server process
    # safe: each gets its own isolated agent count instead of clobbering
    # whichever other request is still mid-flight.

    pool = get_pool()
    req_id = request_id or _uuid.uuid4().hex

    # Queue for sudo password responses from the client
    sudo_q: asyncio.Queue = asyncio.Queue()
    _sudo_queues[req_id] = sudo_q

    # Messages from shell runs and sudo prompts are put here to be yielded
    event_q: asyncio.Queue = asyncio.Queue()

    async def sudo_callback(cmd: str) -> str | None:
        """Pause execution, ask the client for a sudo password, wait for it."""
        await event_q.put({"type": "sudo_prompt", "cmd": cmd, "request_id": req_id})
        try:
            password = await asyncio.wait_for(sudo_q.get(), timeout=120)
            return password
        except asyncio.TimeoutError:
            return None

    async def on_shell_run(cmd: str, output: str):
        await event_q.put({"type": "shell_run", "cmd": cmd, "output": output})

    def on_update(node) -> None:
        """Emit a node_update event whenever an agent changes state."""
        event_q.put_nowait({
            "type": "node_update",
            "task_id": node.task_id,
            "parent_id": node.parent_id,
            "task": node.task[:80],
            "state": node.status.value,
            "role": node.role.value,
            "domain": getattr(node, "domain", ""),
            "depth": node.depth,
            "child_ids": [c.task_id for c in node.children],
            "elapsed": round(node.elapsed(), 1),
        })

    yield {"type": "status", "text": "planning…"}

    # Snapshot per-key call + token counts before the run so we can compute
    # per-request deltas — keyed by physical source id (e.g. "gemini_orc1"),
    # deduplicated via pool.key_table() so a key shared across CLASS_ blocks
    # (see KEY STRATEGY in core/providers.py) is counted once, not once per
    # class it's aliased under.
    _pre = pool.stats()
    calls_before: dict[str, int] = {s["name"]: s["calls"] for s in _pre}
    key_before: dict[str, dict] = {k["label"]: k for k in pool.key_table()}

    output_dir = Path(cwd) if cwd else None
    root = AgentNode(
        task=task, depth=0,
        role=AgentRole.ORCHESTRATOR,
        output_dir=output_dir,
        sudo_callback=sudo_callback,
        on_shell_run=on_shell_run,
        on_update=on_update,
        allow_shell=allow_shell,
    )
    semaphore = asyncio.Semaphore(8)

    # Run the agent tree; drain event_q frequently for near-real-time updates
    global _active_tasks
    _active_tasks += 1
    run_task = asyncio.create_task(root.run(semaphore))
    heartbeat_counter = 0
    try:
        while not run_task.done():
            done, _ = await asyncio.wait({run_task}, timeout=0.05)
            # Flush all queued events immediately (node_update, shell_run, sudo)
            while not event_q.empty():
                yield event_q.get_nowait()
            # Send a heartbeat every ~1s so client knows we're alive
            heartbeat_counter += 1
            if heartbeat_counter >= 20 and not done:
                yield {"type": "status", "text": "working…"}
                heartbeat_counter = 0
        # Final flush
        while not event_q.empty():
            yield event_q.get_nowait()
    finally:
        _sudo_queues.pop(req_id, None)
        _active_tasks -= 1

    try:
        run_task.result()
    except Exception as e:
        from core.providers import AllProvidersExhausted
        if isinstance(e, AllProvidersExhausted):
            yield {"type": "error", "text": str(e)}
        else:
            yield {"type": "error", "text": str(e)}
        return

    result_text = root.result or ""
    all_nodes = root.all_nodes()
    agent_count = len(all_nodes)

    # Per-request deltas (this run only, not cumulative) — provider-level, for
    # the coarse summary line.
    stats = pool.stats()
    per_provider_calls: dict[str, int] = {}
    for s in stats:
        delta = s["calls"] - calls_before.get(s["name"], 0)
        if delta > 0:
            per_provider_calls[s["name"]] = delta

    # Per-source (per physical key) deltas — the actual usage marker: only a
    # key that really served a call shows up here, with exactly what it used.
    # No 1:1 "every source touched gets equal credit" and no single "top"
    # source absorbing the whole request's usage — each key gets its own delta.
    # pool.key_table() is already deduplicated (one row per physical key, not
    # one per CLASS_ block it's shared under) — iterating stats[...]["key_status"]
    # here instead would triple-count any key shared across ORC/ANALYST/WORKER.
    key_table = pool.key_table()
    per_key_calls: dict[str, int] = {}
    per_key_tokens: dict[str, int] = {}
    for k in key_table:
        before = key_before.get(k["label"], {"calls": 0, "tokens_total": 0})
        call_delta = k["calls"] - before.get("calls", 0)
        token_delta = k["tokens_total"] - before.get("tokens_total", 0)
        if call_delta > 0:
            per_key_calls[k["label"]] = call_delta
        if token_delta > 0:
            per_key_tokens[k["label"]] = token_delta

    tokens_used = METER.add(per_key_tokens, per_key_calls)

    # Key health snapshot (full daily table for rate-limit/cap display) — same
    # deduplicated table, taken after the run so callers see post-run status.
    key_health = key_table

    yield {"type": "status", "text": f"done — {agent_count} agent(s)"}
    # Send usage BEFORE result so the widget has stats when the result bubble is added
    yield {
        "type": "usage",
        "agents": agent_count,
        "per_provider_calls": per_provider_calls,
        "per_key_calls": per_key_calls,
        "per_key_tokens": per_key_tokens,
        "tokens_this_msg": tokens_used,
        "tokens": METER.snapshot(),
        "key_health": key_health,
    }
    yield {"type": "result", "text": result_text}

    files_written = getattr(root, "files_written", [])
    if files_written:
        yield {"type": "files", "paths": [str(f) for f in files_written]}

# ── POST /chat — HTTP streaming ───────────────────────────────────────────────
@app.post("/chat")
async def chat_http(body: dict):
    task = (body.get("task") or "").strip()
    if not task:
        return {"error": "task is required"}

    cwd = (body.get("cwd") or "").strip() or None
    request_id = (body.get("request_id") or "").strip() or None
    allow_shell = bool(body.get("allow_shell", False))

    async def stream():
        async for msg in _run_task(task, cwd=cwd, request_id=request_id, allow_shell=allow_shell):
            yield json.dumps(msg) + "\n"

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )

# ── WS /ws/chat — WebSocket streaming ────────────────────────────────────────
@app.websocket("/ws/chat")
async def chat_ws(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            task = (data.get("task") or "").strip()
            if not task:
                await ws.send_json({"type": "error", "text": "task is required"})
                continue
            cwd_ws = (data.get("cwd") or "").strip() or None
            req_id_ws = (data.get("request_id") or "").strip() or None
            allow_shell_ws = bool(data.get("allow_shell", False))

            async for msg in _run_task(task, cwd=cwd_ws, request_id=req_id_ws, allow_shell=allow_shell_ws):
                await ws.send_json(msg)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "text": str(e)})
        except Exception:
            pass

# ── EOD token reset scheduler ─────────────────────────────────────────────────
# NOTE: per-key daily caps (core.providers.ApiKey) roll over lazily on their own
# every time they're checked, regardless of this task — this just keeps the
# widget's aggregate METER display in sync with that same 00:00 EST boundary.
async def _schedule_eod_reset():
    """Sleep until 00:00 America/New_York, reset meter, repeat."""
    while True:
        now = datetime.datetime.now(EST)
        tomorrow = (now + datetime.timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        wait = (tomorrow - now).total_seconds()
        await asyncio.sleep(wait)
        METER._reset_day()
        print(f"[server] token meter reset at 00:00 EST", file=sys.stderr)

@app.on_event("startup")
async def startup():
    asyncio.create_task(_schedule_eod_reset())
    print("[server] HiveMind widget server ready on :7779", file=sys.stderr)

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7779, log_level="warning", http="h11")
