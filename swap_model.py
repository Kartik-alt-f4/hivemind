#!/usr/bin/env python3
"""
Swap the model behind a router role (light / heavy / code) — e.g. drop in the
fine-tuned light model when it's ready. Nothing else needs to change: every
app talks to the role, not the model.

  python3 swap_model.py light ~/models/qwen3-4b-ft/qwen3-4b-ft-Q4_K_M.gguf --name "Qwen3-4B (fine-tuned)"

SOURCE is either a .gguf file (imported with `coli import` first) or an
already-imported Colibrì model dir (one with config.json). Steps, each
checked before the next:
  1. import the GGUF (skipped if already imported)
  2. set LOCAL_<ROLE>_DIR / _NAME in the env file — the old values are kept
     as a "# previous:" comment and a .bak copy, so swapping back is one line
  3. if router_server.py is running, it picks up the change on its next
     request; this loads the new model through it with a short test chat
     (--no-check to skip)

Stdlib only.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROLES = ("light", "heavy", "code")


def read_env(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.split(" #")[0].strip().strip("\"'")
    return out


def set_env(path: Path, updates: dict):
    """Replace KEY=... lines in place (old line kept as a dated comment), append missing keys."""
    stamp = datetime.date.today().isoformat()
    lines, done = [], set()
    for line in path.read_text().splitlines():
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            if line.split("=", 1)[1].strip() != updates[key]:
                lines.append(f"# previous ({stamp}): {line}")
            lines.append(f"{key}={updates[key]}")
            done.add(key)
        else:
            lines.append(line)
    lines += [f"{k}={v}" for k, v in updates.items() if k not in done]
    path.write_text("\n".join(lines) + "\n")


def import_gguf(coli: str, gguf: Path) -> Path:
    # One GGUF per folder → <folder>/model (the layout used so far);
    # otherwise a sibling dir named after the file, so imports never collide.
    alone = len(list(gguf.parent.glob("*.gguf"))) == 1
    out = gguf.parent / "model" if alone else gguf.with_suffix(".coli")
    if (out / "config.json").is_file():
        print(f"  already imported: {out}")
        return out
    print(f"  importing {gguf.name} → {out} …")
    r = subprocess.run(["python3", coli, "import", "--out", str(out), str(gguf)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not (out / "config.json").is_file():
        sys.exit(f"✗ import failed (exit {r.returncode}):\n" + "\n".join((r.stdout + r.stderr).splitlines()[-10:]))
    return out


def check(router: str, role: str, timeout: int) -> bool:
    try:
        urllib.request.urlopen(router + "/health", timeout=3).close()
    except (urllib.error.URLError, OSError):
        print(f"  router not running at {router} — the swap takes effect when it starts")
        return True
    body = {"model": role, "max_tokens": 40, "messages": [
        {"role": "user", "content": "Reply with one short sentence saying you're ready."}]}
    req = urllib.request.Request(router + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            served = r.headers.get("X-Router-Model")
            text = json.load(r)["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        print(f"✗ router answered {e.code}: {e.read().decode(errors='replace')[:300]}")
        return False
    except (urllib.error.URLError, OSError) as e:
        print(f"✗ test chat failed: {e}")
        return False
    print(f"  loaded and answered in {time.time() - t0:.1f} s as {served!r}: {text[:120]}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Swap the model behind a router role")
    ap.add_argument("role", choices=ROLES)
    ap.add_argument("source", help=".gguf file, or an imported Colibrì model dir")
    ap.add_argument("--name", help="display name (default: from the file/dir name)")
    ap.add_argument("--env", default=str(Path.home() / ".config/hivemind/.env"))
    ap.add_argument("--no-check", action="store_true", help="don't load it through the router afterwards")
    ap.add_argument("--timeout", type=int, default=600, help="seconds for the load + test chat")
    a = ap.parse_args()

    env_path = Path(a.env).expanduser()
    if not env_path.is_file():
        sys.exit(f"✗ no env file at {env_path}")
    env = read_env(env_path)
    src = Path(a.source).expanduser().resolve()

    print(f"1. model files")
    if src.suffix == ".gguf" and src.is_file():
        coli = os.path.expanduser(env.get("LOCAL_COLI", ""))
        if not Path(coli).is_file():
            sys.exit(f"✗ LOCAL_COLI ({coli!r}) isn't a file — needed to import the GGUF")
        model_dir = import_gguf(coli, src)
        name = a.name or src.stem
    elif (src / "config.json").is_file():
        model_dir = src
        name = a.name or src.name
    else:
        sys.exit(f"✗ {src} is neither a .gguf file nor a model dir with config.json")
    print(f"  ✓ {model_dir}")

    key = role_key = a.role.upper()
    old = env.get(f"LOCAL_{key}_NAME") or env.get(f"LOCAL_{key}_DIR") or "nothing"
    print(f"2. config: /{a.role} {old} → {name}")
    shutil.copy2(env_path, env_path.with_name(env_path.name + ".bak"))
    set_env(env_path, {f"LOCAL_{role_key}_DIR": str(model_dir), f"LOCAL_{role_key}_NAME": name})
    after = read_env(env_path)
    if after.get(f"LOCAL_{key}_DIR") != str(model_dir):
        sys.exit("✗ env file didn't take the change — restored nothing, check it by hand")
    print(f"  ✓ {env_path} (backup: {env_path.name}.bak)")

    if a.no_check:
        return
    print(f"3. test through the router")
    router = after.get("LOCAL_ROUTER_URL", "http://127.0.0.1:8100").rstrip("/")
    sys.exit(0 if check(router, a.role, a.timeout) else 1)


if __name__ == "__main__":
    main()
