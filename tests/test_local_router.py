#!/usr/bin/env python3
"""
Local router logic test — no GPU, no server, no packages beyond the stdlib.
Tests: override prefixes, the cheap rules, and the use/switch/ask/wait matrix
against every loaded state.

The real models are never touched: `loaded`, `gpu_mib` and the classifier
are passed in, and decisions are logged to a temp dir.

Usage:
    python tests/test_local_router.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp()
for role, name in (("LIGHT", "Qwen3-4B"), ("HEAVY", "Qwen3.6"), ("CODE", "Inkling")):
    os.environ[f"LOCAL_{role}_DIR"] = f"/models/{role.lower()}"
    os.environ[f"LOCAL_{role}_NAME"] = name
os.environ["LOCAL_COLI"] = "/opt/coli"

from core import local_router as lr   # noqa: E402  (env must be set first)

# ANSI colors
GRN = "\033[32m"; RED = "\033[31m"; YLW = "\033[33m"; RST = "\033[0m"
failures = 0
decisions = 0


def check(label, got, want):
    global failures
    if got == want:
        print(f"  {GRN}✓{RST} {label}")
    else:
        failures += 1
        print(f"  {RED}✗{RST} {label}: got {got!r}, want {want!r}")


def hdr(msg):
    print(f"\n{YLW}── {msg}{RST}")


def no_classifier(_task):
    raise AssertionError("classifier must not be called here")


def decide(task, loaded, busy=False, gpu=50, classify=no_classifier):
    global decisions
    decisions += 1
    return lr.decide(task, loaded=loaded, busy=busy, gpu_mib=gpu, classify=classify)


THREAD = ("From: Priya\nSubject: offsite\nWe moved it to Friday.\n\n"
          "On Mon, Lee wrote:\nCan I dial in?\n\nSummarise the current plan.")

hdr("override prefixes")
check("/heavy strips prefix", lr.parse_override("/heavy plan my week"), ("heavy", True, "plan my week"))
check("/fast has no forced role", lr.parse_override("/fast hi"), (None, True, "hi"))
check("no prefix", lr.parse_override("plain task"), (None, False, "plain task"))
check("slash mid-text ignored", lr.parse_override("use /heavy later")[1], False)

hdr("rules")
rt = lambda t: (lr.rule_target(t) or (None,))[0]
check("code fence → code", rt("fix this:\n```py\nx=1\n```"), "code")
check("traceback → code", rt("Traceback (most recent call last):\n  File x"), "code")
check("file name → code", rt("why does main.py crash"), "code")
check("pasted thread → heavy", rt(THREAD), "heavy")
check("long input → heavy", rt("word " * 1300), "heavy")
check("email → light", rt("draft a polite reply to Priya"), "light")
check("format rules → light", rt("give me 3 bullets under 50 words"), "light")
check("'promo code' in email → light, not code", rt("reply to the email about the promo code"), "light")
check("weak code word → code", rt("write a bash script that renames photos"), "code")
check("no rule → None", lr.rule_target("what should I cook tonight"), None)

hdr("decision matrix")
check("nothing loaded → switch to light", (lambda d: (d.action, d.target))(decide("draft a reply", None)), ("switch", "light"))
check("light loaded, email → use", decide("draft a reply", "light").action, "use")
check("light loaded, thread → ask heavy", (lambda d: (d.action, d.target))(decide(THREAD, "light")), ("ask", "heavy"))
check("ask message offers the one-key stay", "s = stay on Qwen3-4B" in decide(THREAD, "light").message, True)
check("heavy loaded, email → use heavy (covers light)", (lambda d: (d.action, d.target))(decide("draft a reply", "heavy")), ("use", "light"))
check("heavy loaded, code → ask code", decide("fix main.py", "heavy").action, "ask")
check("code loaded, email → use", decide("draft a reply", "code").action, "use")
check("code loaded, thread → ask heavy", decide(THREAD, "code").action, "ask")
check("foreign server → ask", decide(THREAD, "unknown").action, "ask")
check("busy → use loaded, no switch", decide(THREAD, "light", busy=True).action, "use")
check("GPU busy, nothing loaded → wait", decide("draft a reply", None, gpu=3500).action, "wait")
check("nvidia-smi missing → still loads", decide("draft a reply", None, gpu=None).action, "switch")

hdr("overrides win")
check("/heavy with light loaded → switch, no question", decide("/heavy draft a reply", "light").action, "switch")
check("/light with heavy loaded → switch (not 'covered')", decide("/light hi", "heavy").action, "switch")
check("/heavy with heavy loaded → use", decide("/heavy hi", "heavy").action, "use")
check("/fast with heavy loaded → use heavy", (lambda d: (d.action, d.loaded))(decide("/fast " + THREAD, "heavy")), ("use", "heavy"))
check("/fast nothing loaded → switch light", decide("/fast hi", None).action, "switch")
check("override stripped from task", decide("/code fix it", "code").task, "fix it")
check("override bypasses the rules", decide("/light " + THREAD, "light").action, "use")

hdr("classifier fallback")
hard = lambda _t: ("heavy", "classified as hard reasoning")
check("no rule + light loaded → classifier picks heavy → ask", decide("what should I cook tonight", "light", classify=hard).action, "ask")
check("classifier unavailable → light default", decide("what should I cook tonight", "light", classify=lambda _t: None).via, "default")
check("nothing loaded → no classifier call", decide("what should I cook tonight", None).target, "light")

hdr("missing roles fall back")
del os.environ["LOCAL_CODE_DIR"]
check("code requested, no code model → heavy", decide("fix main.py", "light").target, "heavy")
os.environ["LOCAL_CODE_DIR"] = "/models/code"

hdr("log")
log = lr.LOG_FILE.read_text().splitlines()
check(f"every decision logged ({decisions})", sum('"event": "decision"' in l for l in log), decisions)
lr.record_choice("abc123", "stay")
check("choice logged", '"choice": "stay"' in lr.LOG_FILE.read_text().splitlines()[-1], True)

print(f"\n{GRN if not failures else RED}{failures} failure(s){RST}")
sys.exit(1 if failures else 0)
