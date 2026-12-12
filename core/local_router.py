"""
Local Model Router — decides which local model (Colibrì) should be loaded
for a task, and loads it.

One GPU holds one model at a time, so routing happens ONCE per task, before
the agent tree runs — never per LLM call (a switch costs a full model load).
Every local model is served on the same port under the fixed model id
"local", so the pool's CLASS_LOCAL_* provider never changes; only the model
behind it does.

Fixed slots: any other LOCAL_<SLOT>_DIR (e.g. dm, summary for the game) is
only used when asked for by name, so swapping the work roles never changes
it. Slots that point at the same model dir share one load — no reload.

Roles (each optional, configured in .env — see .env.example):
  light — fast model: email, summaries, answers with strict format rules
  heavy — big MoE: long threads, pasted documents, hard reasoning
  code  — the model that passes the code tests (falls back to heavy)

Decision order, cheapest first:
  1. Override prefix — /light, /heavy, /code force a model (no question);
     /fast answers with whatever is loaded right now. The user always wins.
  2. Rules — strong code signals, long input, email/format wording,
     weak code wording.
  3. The loaded model classifies the task as JSON (one short call).

Then the target is compared with what is loaded:
  use    — target is loaded, or a model that covers it is (heavy and code
           both cover light — no reload for a job they can already do)
  switch — nothing is loaded, or the user forced a model: load it now
  ask    — a different model is recommended: the client asks first, one key
  wait   — nothing is loaded and something else (a game) holds the GPU

Every decision and the user's answer to an `ask` are appended to
router_log.jsonl, so the rules can be tuned against real overrides later.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

ROLES = ("light", "heavy", "code")   # the roles automatic routing chooses between
# Any other LOCAL_<SLOT>_DIR (e.g. the game's DM_ and SUMMARY_) is a fixed
# slot: only ever used when asked for by name, never picked by routing, so
# what runs it stays predictable. Slots sharing a model dir share the load.
MODEL_ID = "local"   # every local model is served under this id (see module docstring)

DATA_DIR   = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "hivemind"
STATE_FILE = DATA_DIR / "local_state.json"
LOG_FILE   = DATA_DIR / "router_log.jsonl"

# Which loaded role can do a target role's job well enough that reloading
# would cost more than it saves.
_COVERS: dict[str, set[str]] = {
    "light": {"light"},
    "heavy": {"heavy", "light"},
    "code":  {"code", "light"},
}

# Missing role → closest configured stand-in.
_FALLBACK: dict[str, tuple[str, ...]] = {
    "light": ("light", "heavy", "code"),
    "heavy": ("heavy", "code", "light"),
    "code":  ("code", "heavy", "light"),
}

_OVERRIDES = {"/light": "light", "/heavy": "heavy", "/code": "code", "/fast": None}

# ── Rules ─────────────────────────────────────────────────────────────────────
# Strong: almost never prose. Weak: words that usually mean code but also
# turn up in ordinary email ("promo code", "a function of"), so they are only
# checked after the email rule.
_CODE_STRONG = re.compile(
    r"```"
    r"|^\s*(def |class \w+|import \w|from \S+ import |#include|function \w+\s*\(|const \w+ =|fn \w+\()"
    r"|Traceback \(most recent call last\)"
    r"|\b\w+\.(py|js|ts|tsx|rs|go|cpp|java|sh|sql|html|css)\b",
    re.I | re.M,
)
_CODE_WEAK = re.compile(
    r"\b(code|coding|script|function|bug|debug|refactor|compile|regex|unit tests?|"
    r"python|javascript|typescript|rust|bash|sql|api endpoint)\b",
    re.I,
)
_EMAIL = re.compile(
    r"\b(e-?mails?|reply|respond to|draft|summari[sz]e|summary|tl;?dr|bullets?|"
    r"rewrite|reword|proofread|polite|follow[- ]up|subject line)\b"
    r"|\bunder \d+ words\b|\b\d+ (bullets|words|sentences|lines)\b",
    re.I,
)
_THREAD_HEADER = re.compile(r"^(from|subject|sent|to):|^on .+ wrote:", re.I | re.M)


@dataclass
class LocalModel:
    role: str
    name: str      # display name, e.g. "Qwen3.6-35B-A3B"
    dir: str       # Colibrì model directory (contains config.json)
    think: bool    # serve with thinking on


@dataclass
class Decision:
    id: str
    task: str                  # the task with any override prefix removed
    target: str                # role to run on
    target_name: str
    loaded: Optional[str]      # role loaded now; "unknown" = a server this router didn't start
    loaded_name: str
    action: str                # use | switch | ask | wait
    reason: str
    via: str                   # override | rule | model | default
    message: str               # one line for the client to show

    def to_dict(self) -> dict:
        return asdict(self)


# ── Config ────────────────────────────────────────────────────────────────────

def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw.isdigit() else default


def configured_models() -> dict[str, LocalModel]:
    """Every configured slot: the routing roles first, then fixed slots."""
    found = [m.group(1).lower() for k in sorted(os.environ)
             if (m := re.fullmatch(r"LOCAL_([A-Z0-9]+)_DIR", k))]
    out = {}
    for role in [r for r in ROLES if r in found] + [r for r in found if r not in ROLES]:
        d = _env(f"LOCAL_{role.upper()}_DIR")
        if d:
            d = str(Path(d).expanduser())
            out[role] = LocalModel(
                role=role,
                name=_env(f"LOCAL_{role.upper()}_NAME") or Path(d.rstrip("/")).name,
                dir=d,
                think=_env(f"LOCAL_{role.upper()}_THINK") == "1",
            )
    return out


def enabled() -> bool:
    return bool(_env("LOCAL_COLI")) and bool(configured_models())


def _port() -> int:
    return _env_int("LOCAL_PORT", 8000)


def _base() -> str:
    return f"http://127.0.0.1:{_port()}"


def covers(loaded: Optional[str], target: str) -> bool:
    """Can the loaded role do `target`'s job well enough to skip a reload?"""
    return target in _COVERS.get(loaded or "", set())


def resolve_role(role: str, models: dict[str, LocalModel]) -> str:
    if role not in _FALLBACK:          # a fixed slot: that model or nothing
        if role in models:
            return role
        raise RuntimeError(f"no LOCAL_{role.upper()}_DIR configured")
    for r in _FALLBACK[role]:
        if r in models:
            return r
    raise RuntimeError("no local models configured (set LOCAL_<ROLE>_DIR in .env)")


# ── What is running ───────────────────────────────────────────────────────────

def _get_json(path: str, timeout: float = 2.0) -> Optional[dict]:
    try:
        with urllib.request.urlopen(_base() + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _server_up() -> Optional[str]:
    """Model id served on the local port if a server is healthy there, else None."""
    h = _get_json("/health")
    if not h or h.get("status") != "ok":
        return None
    data = (_get_json("/v1/models") or {}).get("data") or []
    return data[0].get("id") if data else None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, TypeError):
        return False


def _read_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def loaded_role() -> Optional[str]:
    """Role of the model being served now, "unknown" for a server this router
    didn't start (or one started under another model id), None when nothing
    is serving on the local port."""
    served = _server_up()
    if served is None:
        return None
    st = _read_state()
    m = configured_models().get(st.get("role"))
    # The dir check catches a swap (swap_model.py): the old model still
    # serving under the role's name isn't that role's model any more.
    if served == MODEL_ID and m and st.get("dir") == m.dir and _pid_alive(st.get("pid")):
        return st["role"]
    return "unknown"


def routing_role(loaded: Optional[str], models: dict[str, LocalModel]) -> Optional[str]:
    """A fixed slot that's loaded counts as the routing role sharing its model
    dir (the game's dm on the heavy model's files is the heavy model)."""
    if loaded in ROLES or loaded not in models:
        return loaded
    for r in ROLES:
        if r in models and models[r].dir == models[loaded].dir:
            return r
    return loaded


def gpu_used_mib() -> Optional[int]:
    """VRAM in use across the NVIDIA card, or None if nvidia-smi isn't available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def status() -> dict:
    models = configured_models()
    role = loaded_role()
    st = _read_state()
    return {
        "enabled": enabled(),
        "port": _port(),
        "loaded": role,
        "loaded_name": models[role].name if role in models else ("" if role is None else "another model"),
        "last_load_seconds": st.get("load_seconds") if role in models else None,
        "gpu_used_mib": gpu_used_mib(),
        "models": {r: {"name": m.name, "dir": m.dir, "think": m.think} for r, m in models.items()},
    }


# ── Classification ────────────────────────────────────────────────────────────

def parse_override(task: str) -> tuple[Optional[str], bool, str]:
    """→ (forced role or None, whether an override was given, task without the prefix)."""
    head, _, rest = task.strip().partition(" ")
    key = head.lower()
    if key in _OVERRIDES:
        return _OVERRIDES[key], True, rest.strip()
    return None, False, task.strip()


def rule_target(task: str) -> Optional[tuple[str, str]]:
    """→ (role, reason) from the cheap rules, or None if no rule matched."""
    if _CODE_STRONG.search(task):
        return "code", "code in the request"
    long_chars = _env_int("LOCAL_LONG_CHARS", 6000)
    if len(task) >= long_chars:
        return "heavy", f"long input ({len(task):,} chars)"
    if len(_THREAD_HEADER.findall(task)) >= 2:
        return "heavy", "pasted email thread"
    if _EMAIL.search(task):
        return "light", "email / summary / format rules"
    if _CODE_WEAK.search(task):
        return "code", "coding task"
    return None


_CLASSIFY_SYSTEM = (
    "Classify the user's task for routing. Reply with JSON only, no prose: "
    '{"kind": "chat|email|summary|code|reasoning|planning|writing|other", "hard": true|false}. '
    '"hard" means it needs multi-step reasoning, careful analysis, or long structured output.'
)


def model_target(task: str) -> Optional[tuple[str, str]]:
    """Ask the loaded model to classify the task. None if it can't (nothing
    loaded, timeout, unparseable reply) — the caller falls back to a default."""
    body = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": _CLASSIFY_SYSTEM},
            {"role": "user", "content": task[:2000]},
        ],
        "max_tokens": 60,
        "temperature": 0,
    }
    req = urllib.request.Request(
        _base() + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=_env_int("LOCAL_CLASSIFY_TIMEOUT", 30)) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*?\}", text, re.S)
        verdict = json.loads(m.group(0)) if m else {}
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError):
        return None
    kind = str(verdict.get("kind", "")).lower()
    if kind == "code":
        return "code", "classified as code"
    if verdict.get("hard") is True or kind in ("reasoning", "planning"):
        return "heavy", f"classified as hard {kind or 'task'}"
    if kind:
        return "light", f"classified as {kind}"
    return None


# ── Decision ──────────────────────────────────────────────────────────────────

def decide(task: str, loaded: Optional[str] = ..., busy: bool = False,
           gpu_mib: Optional[int] = ..., classify=model_target) -> Decision:
    """Pick a model for `task`. `loaded`/`gpu_mib` default to the live values;
    tests pass them in. `busy` = another task is running on the loaded model
    right now, so switching would pull it out from under that task."""
    models = configured_models()
    if loaded is ...:
        loaded = loaded_role()
    loaded = routing_role(loaded, models)
    forced, overridden, task = parse_override(task)

    if overridden and forced is None:                     # /fast
        if loaded:
            target, reason, via = loaded if loaded in ROLES else "light", "/fast: answer with what's loaded", "override"
        else:
            target, reason, via = "light", "/fast, nothing loaded: light loads quickest", "override"
    elif overridden:
        target, reason, via = forced, f"/{forced}", "override"
    else:
        hit = rule_target(task)
        via = "rule"
        if hit is None and loaded in ROLES and classify is not None:
            hit, via = classify(task), "model"
        if hit is None:
            hit, via = ("light", "no rule matched: light is the default"), "default"
        target, reason = hit

    target = resolve_role(target, models)
    tname = models[target].name
    lname = models[loaded].name if loaded in models else ("another model" if loaded else "nothing")

    if loaded == target or (loaded in _COVERS and target in _COVERS[loaded] and not overridden) \
            or (overridden and forced is None and loaded):
        action = "use"
        msg = f"→ {lname} ({reason})"
        if loaded != target:
            msg = f"→ {lname}, already loaded, can do this ({reason})"
    elif busy and loaded:
        action = "use"
        msg = f"→ {lname}: another task is using it, so not switching to {tname} ({reason})"
    elif loaded is None:
        if gpu_mib is ...:
            gpu_mib = gpu_used_mib()
        limit = _env_int("LOCAL_GPU_BUSY_MIB", 1000)
        if gpu_mib is not None and gpu_mib > limit:
            action = "wait"
            msg = (f"GPU busy ({gpu_mib} MiB in use by something else, e.g. a game) — "
                   f"not loading {tname}. Close it and retry.")
        else:
            action = "switch"
            msg = f"Loading {tname} ({reason})…"
    elif overridden:
        action = "switch"
        msg = f"Switching {lname} → {tname} ({reason})…"
    else:
        action = "ask"
        msg = f"{tname} recommended ({reason}). Switch? [Enter = switch · s = stay on {lname}]"

    d = Decision(id=uuid.uuid4().hex[:12], task=task, target=target, target_name=tname,
                 loaded=loaded, loaded_name=lname, action=action, reason=reason,
                 via=via, message=msg)
    _log({"event": "decision", "id": d.id, "task_head": task[:80], "target": target,
          "loaded": loaded, "action": action, "via": via, "reason": reason, "busy": busy})
    return d


def record_choice(decision_id: str, choice: str):
    """Log the user's answer to an `ask` (switch | stay) — stays are overrides."""
    _log({"event": "choice", "id": decision_id, "choice": choice})


def _log(entry: dict):
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a") as f:
            f.write(json.dumps({"ts": round(time.time(), 1), **entry}) + "\n")
    except OSError:
        pass


# ── Loading ───────────────────────────────────────────────────────────────────

_switch_lock = threading.Lock()


def _coli_cmd(*args: str) -> list[str]:
    return [_env("LOCAL_PYTHON", "python3"), str(Path(_env("LOCAL_COLI")).expanduser()), *args]


def _coli_env() -> dict:
    env = dict(os.environ)
    if _env("LOCAL_VULKAN", "1") == "1":
        env["COLI_VULKAN"] = "1"
        env["COLI_VK_SHADERS"] = str(Path(_env("LOCAL_COLI")).expanduser().parent / "shaders")
    return env


def stop() -> dict:
    """Stop whatever serves the local port and wait until it's really gone."""
    t0 = time.monotonic()
    if _server_up() is None:
        STATE_FILE.unlink(missing_ok=True)
        return {"ok": True, "stopped": False, "seconds": 0.0}
    subprocess.run(_coli_cmd("stop", "--port", str(_port())), env=_coli_env(),
                   capture_output=True, text=True, timeout=120)
    deadline = time.monotonic() + 60
    while _get_json("/health", timeout=1.0) is not None:
        if time.monotonic() > deadline:
            return {"ok": False, "error": f"server on :{_port()} still answering 60 s after `coli stop`"}
        time.sleep(1)
    STATE_FILE.unlink(missing_ok=True)
    return {"ok": True, "stopped": True, "seconds": round(time.monotonic() - t0, 1)}


def switch(role: str) -> dict:
    """Load `role`'s model (stopping any other first). Blocks until it answers
    /health under the model id "local", or fails with the log tail."""
    models = configured_models()
    role = resolve_role(role, models)
    m = models[role]
    with _switch_lock:
        if loaded_role() == role:
            return {"ok": True, "role": role, "name": m.name, "seconds": 0.0, "already": True}
        st = _read_state()
        if _server_up() == MODEL_ID and st.get("dir") == m.dir and _pid_alive(st.get("pid")):
            # Same model files already loaded under another slot — just relabel.
            STATE_FILE.write_text(json.dumps({**st, "role": role}))
            return {"ok": True, "role": role, "name": m.name, "seconds": 0.0, "already": True}
        if not (Path(m.dir) / "config.json").is_file():
            return {"ok": False, "error": f"{m.name}: no config.json in {m.dir}"}
        t0 = time.monotonic()
        stopped = stop()
        if not stopped["ok"]:
            return stopped
        used = gpu_used_mib()
        limit = _env_int("LOCAL_GPU_BUSY_MIB", 1000)
        if used is not None and used > limit:
            return {"ok": False, "error": f"GPU busy ({used} MiB in use by something else) — not loading {m.name}"}

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        log_path = DATA_DIR / f"local-{role}.log"
        cmd = _coli_cmd(
            "web", "--model", m.dir, "--host", "127.0.0.1", "--port", str(_port()),
            "--auto-tier", "--no-browser", "--no-ui", "--ctx", str(_env_int("LOCAL_CTX", 8192)),
            "--model-id", MODEL_ID, "--max-queue", "16", "--queue-timeout", "1800",
            "--think" if m.think else "--no-think",
        )
        with log_path.open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    env=_coli_env(), start_new_session=True)

        deadline = time.monotonic() + _env_int("LOCAL_LOAD_TIMEOUT", 600)
        while _server_up() != MODEL_ID:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace").splitlines()[-8:]
                return {"ok": False, "error": f"{m.name} exited (code {proc.returncode}) while loading",
                        "log_tail": tail, "log": str(log_path)}
            if time.monotonic() > deadline:
                proc.terminate()
                return {"ok": False, "error": f"{m.name} not ready after {_env_int('LOCAL_LOAD_TIMEOUT', 600)} s",
                        "log": str(log_path)}
            time.sleep(2)

        secs = round(time.monotonic() - t0, 1)
        STATE_FILE.write_text(json.dumps({"role": role, "dir": m.dir, "pid": proc.pid,
                                          "port": _port(), "loaded_at": time.time(),
                                          "load_seconds": secs}))
        _log({"event": "loaded", "role": role, "name": m.name, "seconds": secs,
              "stop_seconds": stopped["seconds"]})
        return {"ok": True, "role": role, "name": m.name, "seconds": secs}
