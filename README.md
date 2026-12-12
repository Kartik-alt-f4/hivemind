# ⬡ HiveMind

A recursive multi-agent task solver. Give it a task — an orchestrator classifies it, and if it's genuinely complex it gets split across a tree of specialist agents (one per output file, one per function/section within each file) that write, audit, and assemble the result. Works with any OpenAI-compatible API (Groq, Gemini, OpenRouter, Ollama, ...).

Two ways to run it:
- **`./hivemind`** — standalone CLI, runs the agent tree in-process with a live Rich terminal UI.
- **`hm`** — talks to a background server (`widget_server.py`) over HTTP/WebSocket, auto-launched on first use. This is the more actively developed path and the one with usage/cost tracking built in.

---

## Setup

```bash
cd hivemind
cp .env.example .env
nano .env              # add at least one provider key
./hivemind --test      # verify your providers work
./hivemind              # start solving
```

`.env` is gitignored and never committed. You can also keep it at `~/.config/hivemind/.env` instead of the repo root — `widget_server.py` (the `hm` path) checks there first; `./hivemind`/`main.py` only reads the repo-local `.env`.

---

## Usage

**Standalone CLI (`./hivemind` / `main.py`):**
```bash
./hivemind "Write a competitive analysis of three note-taking apps"
./hivemind -i                          # interactive — keeps asking for tasks
./hivemind "..." --max-agents 12       # concurrent LLM call limit (default 8)
./hivemind "..." --allow-shell         # allow ##RUN## shell commands (off by default)
./hivemind --test                      # verify all configured providers
./hivemind --server                    # launch widget_server.py instead of main.py
```

**Client/server (`hm`):**
```bash
hm "Build a snake game in Python" --output-dir ./out
hm "..." --allow-shell                 # allow ##RUN## shell commands (off by default)
hm                                     # REPL — Ctrl+C or 'exit' to quit
hm --status                            # server health + daily usage table
hm "..." --no-server                   # don't auto-launch the server if it's not already running
python widget_server.py                # run the server manually instead of auto-launch
```

---

## How It Works

The orchestrator classifies every task as one of:
- **simple** — a single agent answers directly. Fast, cheap. *(Note: a simple-classified task can only ever produce a chat answer, never read or write a file — `is_project`/file IO only exist in the complex route. This used to silently swallow small bug-fix requests too; the classifier now explicitly routes anything that references an existing file by path to `complex`+`debug` instead, with a defensive code-level fallback if it doesn't comply — see the checklist's Fixed section.)*
- **ambiguous** — asks one clarifying question instead of guessing.
- **complex** — decomposed into a tree:

```
Orchestrator (classify + plan: output shape, file owners, worker specs)
 ├─ File owner A (owns one output file/domain)
 │   ├─ Worker A1 (one function/section)
 │   ├─ Worker A2
 │   └─ Auditor: AST syntax check + LLM review, up to 3 retry rounds
 ├─ File owner B
 │   └─ ...
 └─ Root assembly: dependency-ordered concatenation (pure Python, no LLM call
    for single_file; each file owner writes its own file for multi_file)
```

Each file owner declares a `lang`/`tech` contract (language + binding conventions) that flows down to its workers, so a multi-file task (e.g. `index.html` + `style.css` + `app.js`) routes each domain to the right language instead of defaulting to Python.

There's also a `debug` mode (fix bugs in an existing file instead of generating from scratch) — see the checklist, its current state is rougher than the generate path.

**Model classes:** every LLM call is tagged `orchestrator` / `analyst` / `worker` / `fast` (strongest → lightest). The provider pool picks the best available provider for that class by weighted dispatch, escalating to the next class up if the preferred one is exhausted or rate-limited.

---

## Provider Configuration

`.env` convention (see `.env.example` for full documentation and free-tier notes):

```env
CLASS_<NAME>_BASE_URL     = https://...
CLASS_<NAME>_MODEL        = model-id
CLASS_<NAME>_KEYS         = key1,key2,...
CLASS_<NAME>_CLASS        = orchestrator | analyst | worker | fast
CLASS_<NAME>_WEIGHT       = 1            # dispatch bias — higher = more calls routed here
CLASS_<NAME>_DAILY_LIMIT  = 500000       # optional — per-key daily token cap, see below
```

Multiple keys per provider (`key1,key2,key3`) rotate automatically to multiply effective rate limits. The same physical key can appear under several `CLASS_` blocks (e.g. the same Groq keys used for `orchestrator`, `analyst`, and `worker`) — usage is tracked per **physical key**, not per role, so a key hammered by workers has less headroom for orchestrator calls too.

**Daily usage cap:** each physical key tracks its own token usage for the current day (resets 00:00 America/New_York). If `DAILY_LIMIT` is set and a key crosses it, that key stops being selected — same effect as a rate limit, but held until the next day, and the pool escalates to the next class instead. Check current usage with `hm --status`.

| Provider | Free Tier | Current Model | Get Key |
|---|---|---|---|
| **Gemini** | ~1,000 req/day · 15/min | `gemini-3.1-flash-lite` | [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| **Groq** | ~1,000 req/day per model (14,400/day org-wide ceiling across all Groq models combined) | `openai/gpt-oss-20b` | [console.groq.com](https://console.groq.com/keys) |
| **OpenRouter** | Varies (`:free` models) | `nvidia/nemotron-3-super-120b-a12b:free` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **OpenAI** | No free tier | `gpt-4o-mini` | [platform.openai.com](https://platform.openai.com/api-keys) |
| **Ollama** | Fully local, no limits | `llama3`, `mistral` | [ollama.com](https://ollama.com/download) |

Free-tier models get renamed/retired often — if a provider starts 404ing, check its live `/models` endpoint before assuming your key is bad.

Legacy `PROVIDER_<NAME>_*` (no `CLASS_` prefix) is still supported, treated as `worker` class.

---

## Local Models (routed)

With `LOCAL_*` set in `.env` (see the LOCAL MODELS block in `.env.example`), HiveMind can run tasks on local [Colibrì](https://github.com/JustVugg/colibri) models. A small GPU holds one model at a time, so `core/local_router.py` picks **which model is loaded, once per task**, before the agent tree starts — never per LLM call, since a switch costs a full model load.

| Role | Used for | Falls back to |
|---|---|---|
| `light` | email, summaries, answers with strict format rules | heavy, code |
| `heavy` | long threads, pasted documents, hard reasoning | code, light |
| `code`  | code | heavy, light |

How a task is routed, cheapest first:
1. **Your override wins.** Start the task with `/light`, `/heavy` or `/code` to load that model without being asked, or `/fast` to answer with whatever is loaded now.
2. **Rules:** code in the request (fences, tracebacks, file names) → code; long input or a pasted email thread → heavy; email/summary/format wording → light; coding words → code.
3. **The loaded model classifies it** (one short JSON call) when no rule matches. Nothing loaded → light.

Then it compares that with what's loaded:
- **use** — that model is loaded, or one that covers it is (heavy and code both cover light, so they never reload for a light job);
- **switch** — nothing is loaded, or you forced a model: load it;
- **ask** — another model is recommended: `Qwen3.6-35B-A3B recommended (pasted email thread). Switch? [Enter = switch · s = stay on Qwen3-4B]`;
- **wait** — nothing is loaded and something else (a game) is using the GPU.

A switch is refused while another task is still running on the loaded model. Every decision, and every answer to an `ask`, is appended to `~/.local/share/hivemind/router_log.jsonl` — `stay` answers are overrides, the data for tuning the rules.

```bash
hm --route "draft a reply to Priya"    # show the decision, run nothing
hm "/heavy plan the offsite"            # force the heavy model
hm --status                             # loaded model, GPU memory, configured roles
python tests/test_local_router.py       # routing logic, no GPU needed
```

Server endpoints: `GET /local`, `POST /route {task}`, `POST /route/choice {id, choice}`, `POST /local/switch {role}`, `POST /local/stop`.

### Router service (any app, not just `hm`)

`router_server.py` puts the same routing behind one OpenAI-compatible endpoint, so the AI hub, dnd-engine or plain `curl` can use the local models too. It uses only the standard library, so it runs without HiveMind's packages.

```bash
python3 router_server.py        # http://127.0.0.1:8100/v1  (ROUTER_PORT); reads ~/.config/hivemind/.env
```

- `model`: `auto` (the router decides), `light` / `heavy` / `code` (force one), `loaded` (whatever is loaded, never swap). A `/heavy`-style prefix on the last user message works too and is stripped before the model sees it.
- A plain API client can't show a switch prompt, so when the router would rather swap models it answers with the loaded one and puts a one-line note first: `[router: Qwen3.6-35B-A3B would suit this better (pasted email thread) — resend with /heavy to switch (~10 s reload)]`. Set `ROUTER_ASK=switch` to swap instead. Nothing loaded → it loads the best model.
- `X-Router-Model` / `-Role` / `-Action` / `-Reason` response headers say what answered and why. Streaming and non-streaming both work.
- It owns the GPU: decisions and loads are serialised, and a request in flight blocks swaps. Apps that can ask the user use `POST /route` (decision only), `/route/choice`, `/switch {role}`, `/stop`.
- **HiveMind through it:** set `LOCAL_ROUTER_URL=http://127.0.0.1:8100`, point `CLASS_LOCAL_BASE_URL` at `http://127.0.0.1:8100/v1` with `CLASS_LOCAL_MODEL=loaded`. `hm` still routes and asks before each task (relayed to the service), and the agent tree's many calls never trigger a swap mid-task.

### Swapping a model (e.g. the fine-tuned light model)

Apps talk to a role (`light`, `heavy`, `code`), never a model, so swapping one is a single command, with no restart and nothing else to change:

```bash
python3 swap_model.py light path/to/qwen3-4b-ft-Q4_K_M.gguf --name "Qwen3-4B (fine-tuned)"
```

It imports the GGUF with `coli import`, rewrites `LOCAL_LIGHT_DIR`/`_NAME` in the env file (old values kept as a `# previous:` comment plus a `.bak`), and — if the router is running — loads the new model through it with a test chat. The router re-reads the env file when it changes, and won't keep serving the old model under the role's name. Swapping back is the same command with the old path. Tested by swapping Qwen3-4B-2507 → Qwen3.5-4B (standing in for a fine-tuned model) → back while the old one was loaded: 9.6 s each, the next `auto` request went to the new model.

A LoRA from fine-tuning becomes a GGUF by merging it into the base model, then llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize … Q4_K_M` (the quant the light model was tested at).

Measured (RTX 3050 Ti): email answer incl. a cold load of the light model 8.8 s; pasted thread on the loaded heavy model 5.9 s direct vs 27 s through HiveMind's agent tree.

---

## Tuning

| Setting | Value | Where | Effect |
|---|---|---|---|
| `MAX_TOTAL_AGENTS` | 40 (hardcoded) | `agents/node.py` | Hard budget across the whole tree — prevents runaway trees |
| `MAX_PARALLEL_AGENTS` / `--max-agents` | 8 | `.env` / CLI flag | Concurrent LLM calls (semaphore size) |
| `CLASS_<NAME>_WEIGHT` | 1 | `.env` | Dispatch bias toward high-capacity providers |
| `CLASS_<NAME>_DAILY_LIMIT` | unset | `.env` | Per-key daily token cap (see Provider Configuration) |

**Tree depth is not a tunable knob in the current architecture** — a complex task is always exactly orchestrator → file_owner → worker (2 levels), regardless of task size; there's no recursive re-splitting. (Older docs referenced `MAX_DEPTH`/`--max-depth`/`MIN_COMPLEXITY_TO_SPLIT`/`RAY_THRESHOLD` — none of these exist in the code; that was leftover documentation from a pre-rewrite architecture, corrected here.)

---

## Troubleshooting

**Provider not working:**
```bash
./hivemind --test              # run all configured providers
python tests/test_groq.py      # debug a specific one
```

**Agents getting stuck or timing out:**
```bash
tail -f hivemind_debug.log     # live view of agent/orchestration decisions
```

**Tree exploding (too many agents):** lower `MAX_TOTAL_AGENTS` in `agents/node.py`, or reduce `--max-agents` to slow concurrent throughput.

**Adding a new provider:** no code needed — just add a `CLASS_<NAME>_*` block to `.env` (see Provider Configuration above).

---

## Project Status Checklist

Read this before starting new work — it's the north star for what's actually broken vs. what's a bigger, separate initiative. Update it as things move.

### Fixed (2026-09-22 session)

- [x] Usage/token stats were triple-counted whenever a physical key is shared across `CLASS_` role blocks (e.g. the same Groq key used for orchestrator+analyst+worker) — inflated totals ~3x. Fixed with a deduplicated `ProviderPool.key_table()`.
- [x] No real per-source usage attribution — tokens for an entire request were dumped onto one arbitrarily-chosen "top" provider. Now every LLM call records its actual usage (real `usage.total_tokens` when the API returns it) against the exact physical key that served it.
- [x] No daily usage cap — added per-key daily token tracking (`CLASS_<NAME>_DAILY_LIMIT`), resets 00:00 America/New_York, a capped key stops being dispatched until reset.
- [x] Several Groq/Gemini/OpenRouter models in `.env`/`.env.example`/README had been fully retired (`llama-3.3-70b-versatile`, `llama-4-scout-17b-16e-instruct`, `llama-3.1-8b-instant`, `gemini-2.0-flash(-lite)`, three OpenRouter `:free` aliases) — refreshed to current live equivalents, verified against each provider's real `/models` endpoint and a live completions call.
- [x] `WORKER_WEIGHT` (Groq 5 : Gemini 1) was tuned around a "14,400 RPD" figure for Groq's light model that no longer applies (it's ~1,000 RPD now, same as everything else on Groq) — rebalanced to 3:2.
- [x] `hm`'s terminal output ran unfenced project code through `Markdown()`, which collapsed multi-line functions onto one line and ate `__name__`/`__main__` as bold-emphasis syntax. **Files written to disk were always correct** — this was a display-only bug. Fixed by fencing code output before rendering.
- [x] `files_written` (the "Files written:" list `hm` shows you) was silently always empty for the common single-file/multi-file direct-write paths, even though the files were genuinely written. Fixed in both `_root_run` and `_file_owner_run`.
- [x] Silent cross-domain function-name collisions: when the contract-compiler's JSON response fails to parse, workers fall back to generic names (`fn_1`, `fn_2`...). If this happens in two different file-owner domains independently, the names collide and a later domain's function silently overwrites (shadows) an earlier domain's — no error, just dead code. Fixed three ways: reused the existing JSON-repair retry for the contract parser, scoped fallback names by domain, and extended the debug-mode-only dedup safety net to generate-mode too.
- [x] This README described a pre-rewrite (v1) architecture — plain-text `##SPLIT##`/`##SOLVE##` markers, Ray-based dispatch, `MIN_COMPLEXITY_TO_SPLIT`/`RAY_THRESHOLD` tuning knobs. None of that exists in the current code (confirmed zero references). Rewritten to match the actual orchestrator → file_owner → worker → audit architecture.

### Fixed (2026-09-24 session)

- [x] **Path containment was missing wherever a filename came from LLM output or task text** — three symptoms, one root cause, one fix (`_confine_to_output_dir`): (a) `_resolve_fname()` now confines any absolute path a fenced code block declares to `output_dir` (basename only) instead of trusting it; (b) the `is_project` path-mention fallback now only fires for genuine `task_type == "debug"` requests, so a `document`/`analysis` task that merely *references* a file for context can no longer flip `is_project=True` and overwrite it; (c) debug-mode's `output_file`/multi_file writes are confined the same way, so `--output-dir` can no longer be silently bypassed by an absolute path in the plan. Bonus fix found while verifying: `_root_run`'s final write block was unconditional on `output_dir` being set at all (not gated on `is_project`), so a `document`-shaped task with `--output-dir` passed would still get written to a spurious, wrongly-extensioned `<slug>.py` — now gated on `is_project`. Verified live: a canary file referenced by a prose task stayed untouched; a debug task pointed at an absolute path with `--output-dir` elsewhere left the original byte-for-byte unchanged and wrote the fix to the redirected location instead.
- [x] **`##RUN##` shell commands executed with zero confirmation gate.** Shell execution is now opt-in via `--allow-shell` (both `main.py` and `hm`/`widget_server.py`) — without it, a `##RUN##` block returns `"[SHELL DISABLED]"` instead of executing, threaded through the whole child hierarchy (`AgentNode.allow_shell`). Verified directly: with the flag unset, a canary command's target file was never created; with it set, execution proceeded normally.
- [x] **A bug-fix request classified `simple` could never read or write a file.** Fixed at two levels: the classify prompt now explicitly forbids `"simple"` whenever the task references an existing file by path (routes to `complex`+`debug` instead), and `_root_run` has a defensive code-level override that forces the same reroute if the model doesn't comply. Verified live: the original tier-3 CLI kwarg bug, which previously produced only chat advice and touched nothing, now reads the real file, patches it, and the fix runs correctly.
- [x] **`_splice_debug_fixes()` was hardcoded to Python's `def` syntax**, so any non-Python debug fix silently no-op'd while still reporting `"Files written: ✓"`. Added language-aware unit matching (`_debug_unit_name`/`_debug_unit_span`/`_find_brace_block`) covering JS/TS `function name() { ... }` and CSS `selector { ... }` with real brace-depth tracking (not a fragile single regex — verified it correctly spans a function containing nested `if { }` blocks), extended to the debug-worker's own prompt/context-extraction and the cross-domain dedup step (both were also Python-only), and fixed two bugs found while verifying: the root node's `_lang` is never populated (only file_owner/worker children get it from the plan) so the splice fell back to "python" regardless of the real target language — now falls back to the first file_owner's `_lang`; and the `"# ══ domain ══"` header built for generate-mode's human-readable view was leaking into debug-mode's unfenced sections and getting spliced into non-Python output (invalid syntax — JS has no `#` comment). Verified live end-to-end on a real JS bug: fix applied correctly, output valid, ran and produced the right result. Separately confirmed (not fixed, noted below): the debug unit model only understands function/rule-shaped bugs — a duplicate top-level `const` declaration isn't an addressable "unit," so a worker asked to fix that class of bug will invent a plausible-sounding but wrong target rather than fail loudly.
- [x] **`_agent_registry` was a bare module-level global with no per-run isolation, and the `MAX_TOTAL_AGENTS` budget check had a TOCTOU race.** Reproduced both deterministically before fixing: (1) a "Task A" with 10 real registered agents saw its computed budget silently reset from 30 to 40 the instant any other task called the same global `.clear()`, making its 10 real children invisible to the cap; (2) two sibling file_owners each wanting 5 workers, with only 5 slots of real budget left, would (pre-fix) both read the same stale snapshot before either registered anything. Fixed by moving the registry onto `AgentNode.registry` — created fresh per root task in `__post_init__`, explicitly threaded to every child via `registry=self.registry` — so each task's whole tree shares one isolated dict instead of a process-wide global; and by moving `_file_owner_run`'s budget check to happen immediately after its one `await` (contract compilation) instead of before it, with no yield point between the check and actually constructing/registering children, making it atomic with respect to concurrently-running siblings. Verified: the same two deterministic repros now show fully isolated registries and correctly serialized sibling budget checks (5 requested + 5 requested against 5 real slots → 2 granted, 0 granted, total 39/40 — never overshoots); two real concurrent HTTP requests through the live server (including one multi-agent task running alongside a trivial one) both completed correctly with independent, uncorrupted agent counts.

### Added (2026-12-11 session)

- [x] **Local model router** (`core/local_router.py`, `/route` + `/local/*` endpoints, `hm --route`, `/light` `/heavy` `/code` `/fast` overrides) — see Local Models above. Tested: routing-logic suite (`tests/test_local_router.py`), plus live loads/switches on an RTX 3050 Ti (4 GB).
- [x] **Router service** (`router_server.py`, `tests/test_router_server.py`) — the router as an OpenAI-compatible endpoint for any app; HiveMind relays to it when `LOCAL_ROUTER_URL` is set.
- [x] **Per-provider HTTP timeout** (`CLASS_<NAME>_TIMEOUT`, default unchanged at 60 s) — local models answering a full-length request at 12-20 tok/s blew through the old hardcoded 60 s.

### Open — prioritized, in the order we work on them (2026-09-24 design review)

Ordering logic: assembly and orchestration integrity first (what's left after the concurrency foundation above), then hygiene and polish. (Path containment, the shell-execution gate, the two debug-mode fixes, and the registry/budget race that used to head this list are now above, in Fixed.)

1. [ ] **Assembly doesn't validate or filter what it includes.** Three related gaps: (a) a crashed file_owner's `result = "[ERROR] ..."` string is non-empty and gets spliced directly into the final file — the assembly loop only checks `if owner.result and owner.result.strip()`, not status; (b) nothing runs `ast.parse()` (or any check) on the fully-concatenated `final_code` — every syntax check operates on individual worker fragments in isolation, so a file broken only at the seams between fragments ships undetected; (c) after `MAX_ROUNDS` audit retries, a worker whose output the audit explicitly flagged as broken still gets folded into `approved_code` via a much weaker fallback check, with no user-facing signal that a section is known-defective. Fix as one pass: filter errored owners, syntax-check the assembled result, surface which sections didn't pass audit instead of shipping them silently.
2. [ ] **Total orchestrator-JSON-parse failure silently downgrades any task to `"simple"`.** If both parse attempts in `_orchestrate()` fail, it falls back to single-agent handling with no warning surfaced — a genuinely complex task could get a low-effort answer with nothing but a debug-log line to show why.
3. [ ] **Phase1/phase2 worker dependency waiting only handles one link of a call chain.** `fn_to_task_id` (gating phase2 workers) is built only from phase1 children — a worker C that calls phase2-worker B (which itself calls phase1-worker A) never waits for B, since B isn't in that map. C races its actual dependency with no ordering guarantee. Needs to handle N-level chains, not just one hop.
4. [ ] **Audit-LLM issue reports can silently vanish.** Matching a reported `task_id` back to a worker is exact string equality; if the audit response doesn't echo the task_id precisely, the issue is dropped with no fallback or log entry.
5. [ ] **`hivemind_workspace/bin/` has no run-scoping.** Manifest files are keyed by structural task_id (`task.1.1`), not by run. Reusing the same `--output-dir` — or just using `hm`'s REPL, which always uses `cwd` as the base for *every* task in the session — accumulates stale manifest files indefinitely, and `_manifest_read()` merges everything it finds with zero filtering by which run created it. A later, unrelated task can pick up phantom signature entries from a completely different earlier run. Needs run-id namespacing or pruning at task start.
6. [ ] **Entry-point auto-detection is a hardcoded 6-name regex** (`main`, `run_game`, `run_app`, `game_loop`, `start_game`, `start_app`). Anything else and the assembled script silently has no way to run when executed directly. Should come from the plan/contract instead of guessing by name.
7. [ ] **Minor robustness cleanup, batch together:** `_dedup_top_level_fns` splits on any line starting with `def ` at column 0 via string matching rather than AST (a stray docstring/comment line could misfire); `_extract_code_for_bin`/`_extract_content_for_bin` pick the *largest* fenced block as a heuristic, which could prefer a verbose exploratory block over the actual concise implementation; root-level `_target_ext` defaults to `"py"` when `_output_file` is empty without falling back to file_owners' own declared `_lang` first, unlike file_owner/worker-level code which already does that fallback; `requirements.txt` still lists `ray>=2.0` though nothing imports it.

### Known limitations — explicitly out of scope for now (bigger initiatives, don't start opportunistically)

**No execution-based validation, and no real synchronization for non-Python domains.** The audit pipeline only does `ast.parse()` (Python-only, syntax-only) plus a shallow LLM text review — it never executes anything, so cross-worker integration bugs routinely ship silently: mismatched keyword arguments between a `main()` worker and the functions it calls, a worker referencing a class/symbol another domain was supposed to define but didn't. Root-caused one specific instance during design review: the `adjacent` contract field (meant to describe which HTML/CSS/JS sections a worker's output must integrate with) is read *only* to build a text hint injected into that worker's own prompt — grepped every reference, confirmed it never gates execution order. Unlike Python's `calls`/manifest mechanism, there is no phase-based sequencing for non-Python targets at all: HTML, CSS, and JS workers — within one domain or across domains — all fire in one blind, simultaneous burst with nothing but a ≤200-char free-text `interfaces` string as shared ground truth. This is confirmed as the root cause of the tier-4 HTML/JS `data-index` mismatch found in earlier testing. Fixing this well means either teaching the audit to actually *run* the assembled output, or building a real dependency/handoff mechanism for non-Python contracts analogous to the Python one (or both) — a meaningfully bigger initiative than anything above. Scope it as its own piece of work first.

**Conversational memory doesn't exist.** `hm.run_task(task, history, ...)` accepts a `history` parameter that is never read inside the function body (confirmed directly) — every task, including every turn of the `hm` REPL and `main.py -i`, executes with zero memory of anything said before in the same session. Clarification questions from the `ambiguous` route can never actually be *answered* in a follow-up turn, and "actually, change X" doesn't work, despite the REPL UX (saved transcript, continuous prompt) implying a real conversation. Fixing this means designing how much history to inject, where (probably into the orchestrator's classify call and/or `_solve_direct`), and at what token-budget cost — a feature addition, not a bug fix. Scope separately.
