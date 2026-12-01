# CLAUDE.md — Agent guide for the Aura codebase

Operational facts an agent needs before touching anything. Architecture
rules live in [CONTRIBUTING.md](CONTRIBUTING.md); the deep spec is
[ARCHITECTURE.md](ARCHITECTURE.md).

## The live instance is sacred

A real Aura instance is usually running on this machine (port 8000,
`aura_main` process, logs streaming to `~/.aura/logs/`). **Never kill,
restart, or port-collide with it.** Do not boot a second full desktop
runtime or load a second cortex-sized model beside it — the host has 64GB
and the live model, Aura-Qwen3.8-27B, already holds ~20GB wired. Code
fixes reach the live instance only when the user restarts it themselves.

## Build Aura; never hand her work to her model

Bryan's standing rule (1 December 2026). It holds whatever you are working on,
and wherever you meet this, even while doing something else.

- **Her model reads words and gives words.** It does not choose, score, judge
  or plan, or fill in what something is given. What it says can be weighed, and
  it decides nothing.
- Where a model call does what a system of hers should do, **replace it when
  you find it**. Handing it over is prompt engineering, however plain the
  prompt: once the work is the model's, its wording is all that is left to
  improve.
- Look first for what she already has: her records, search, simulations and
  reasoning engines, and the parts nothing reaches (`WIRE_PENDING` in
  `config/orphan_dispositions.json`; check each, since that list can be out of
  date). Connect it, and build only what is missing.
- A check, limit or veto round a model call does not replace it.
- What you build is general. It serves many kinds of task, and has no keywords,
  word lists, heuristics or cases for one domain. Measure it beside what it
  replaces, on cases it was not settled on, and say where it does no better.
- Where it cannot be built yet, leave the gap open and say so. Never fill it
  with the model.
- Change a safety check last, and only where its replacement stops everything
  it stopped.

`tests/test_her_model_decides_nothing.py` holds the decisions her whole mind is
asked to make (`ask_her_mind`) to this. It does not see the rest of the code.

## Environment

- Python: use the repo venv — `/Users/bryan/.aura/live-source/.venv/bin/python`
  (Python 3.12). The Homebrew `python3` is 3.14 and is NOT the runtime.
- Makefile gates accept it: `PYTHON=/Users/bryan/.aura/live-source/.venv/bin/python make <target>`.
- Worktrees share this venv; there is no per-worktree venv.

## Build / test / gates

```bash
make compile      # syntax sweep (core + tests)
make lint         # ruff, three passes (surface E9, critical F-codes, curated files)
make smoke        # focused contracts; record duration per host — run after every change
make test         # full offline suite, up to 40 chunks with a 4 GiB floor on macOS
make governance-lint  security  enterprise-gate  # scrutiny gates
make layering     # DEPS include-rule gate; baseline in config/ only shrinks
```

- The macOS defaults for `make test` and `make coverage` are 40 chunks and
  a 4 GiB floor for reclaimable memory. Set `TEST_CHUNKS` and
  `TEST_MIN_FREE_GB` to suit the host. Other platforms default to six
  chunks with the floor off because the probe uses macOS `vm_stat`.
  To run the script directly beside the resident model, pass
  `--chunks 40 --min-free-gb 4 --marker "not live and not network and not external"`.
  Use `--continue-on-failure` to collect everything, `--only-chunks 5,6` to
  resume a partial run. One pytest process on the whole suite gets
  OOM-killed (~83%); always use the chunk runner.
- **Chunk count is a memory budget, not a constant.** 6 chunks (≈743 files
  per pytest process) is right on an idle host and gets the *runner itself*
  killed when something else holds ~18GB — the resident 27B, a training sweep.
  The symptom is a log containing only the chunk header, because
  `capture_output=True` buffers the chunk's output in a parent that is then
  gone. Check reclaimable memory first. With the 27B up, use `--chunks 40` (≈112 files,
  a median of 15 minutes each on 30 September).
  `/tmp/aura_test_chunks_progress.log` names the chunk that was in flight,
  and `--min-free-gb N` refuses rather than gambles.
- A test failing in-chunk but passing alone is an ORDER-DEPENDENCE defect —
  the runner's isolated-retry pass reports these separately.
- Never launch test chunks while editing Python files: chunks spawn fresh
  processes mid-run and will import half-written modules.
- Long runs: bound them (`caffeinate -dims`, explicit timeouts), check
  interim output at expected milestones, never poll unbounded.

## Writing

Bryan writes about AI for a living and can spot machine-written prose
instantly. Everything you write here — docs, commit messages, code comments,
replies — is checked against [docs/WRITING_RULES.md](docs/WRITING_RULES.md).

- Follow **Zinsser's four principles**: 1. Simplicity 2. Brevity 3. Clarity
  4. Humanity. A controlled-English standard gives you the first three and
  loses the fourth; put it back.
- Use **ASD-STE100** for procedures, runbooks, gates, and API docs. Do not use
  it for anything with a voice — it flattens.
- The eighteen forbidden patterns, short version: no "That's not X, that's Y"
  (or its comma-spliced twin, "not just X, it's Y"); no stapled one-word
  sentences; no twin images without advice; **no clapping for your own point**;
  no analogy that assumes the reader knows both referents; no warming up before
  the sentence that matters; no reflexive triads; no ranges where a measurement
  belongs; no ending that recaps what was just read; no participle that
  restates its own sentence; no hedging before a fact; no unsourced "studies
  show"; no rhetorical question you then answer; no "let's dive in"; no stock
  opening; no long word where the short one was exact.
- `make writing` is the gate, and it covers docstrings and comments as well as
  the guides. The baselines in `config/ai_writing_baseline.json` only go down.
- A new rule needs three edits: the section in WRITING_RULES.md, the regex in
  `tools/lint_ai_writing.py`, and a worked example in
  `tests/test_ai_writing_rules.py`. That suite fails if any rule has no
  example, because a rule that cannot match reports green forever.
- **Append-only records are exempt and must not be restyled** — the execution
  tracker, the RLC ledger, `docs/evidence/`, dated verdicts. Editing those is
  falsifying a record.

## Conventions that will bite you

- **All consequential file writes go through `core/runtime/file_write_gateway.py`.**
  From async code use the `*_async` methods (or `async_atomic_*` in
  `core/runtime/atomic_writer.py`) — an on-loop fsync once froze the live
  event loop for 20 minutes. `tests/test_async_write_lane_ratchet.py`
  fails on new sync writes inside `async def`; its allowlist only shrinks.
- Internal maintenance writes need `local_internal_governed_scope(...)`
  (core/governance_context.py) or the live runtime refuses them as
  governance violations.
- Log through `logging`/structlog; the file sink JSON-wraps and redacts
  everything. Set `AURA_LOG_DIR` for anything test-like so you never write
  into the live `~/.aura/logs/`.
- Degradations: `record_degradation(subsystem, exc, action=...)` — never a
  silent `except: pass`. Modules on the fail-closed list (see
  `core/config.py`) escalate warning+ records to CRITICAL; for expected
  backpressure (timeouts under load), log at info and only record a
  degradation when the condition is persistent/total.
- ServiceContainer keys are the spine (`core/service_names.py`); health
  contract lives in `core/runtime/health_contract.py`.
- **Locks:** use `checked_lock` / `checked_async_lock`
  (`core/runtime/lockdep.py`) rather than raw `threading.Lock` /
  `asyncio.Lock`. Lockdep finds ABBA deadlocks without the deadlock
  happening, and it only sees locks it wraps. Adopt an existing lock with
  `instrument(name)`.
- **Layering:** every package under `core/`, plus `interface/`, `skills/`,
  `security/`, `llm/` and `executors/`, carries a `DEPS` file. Seven are
  hand-written and say what a foundation package may NOT reach for
  (`core/runtime`, `core/observability`, `core/verify`, `core/fsw`,
  `core/health`, `core/persistence`, `core/utils`); the rest are generated
  from the import graph by `tools/generate_deps.py` and allow exactly what
  the package imports today, so a new cross-package edge is an edit to a
  DEPS file. `make layering` is the gate, `make deps-check` catches a DEPS
  that no longer matches the graph, and `make deps-generate` rewrites them.
  The grandfathered baseline (`config/layering_baseline.json`) only shrinks.
- **New invariants** go next to what they protect, via
  `@invariant(name, scope=..., owner=...)` in `core/verify/`. A check that
  raises counts as a violation.
- **New telemetry** is a declared channel with an id, a unit, and limits
  (`core/fsw/telemetry_dictionary.py`). Ids are a contract; never reuse one.
- **A change to how she learns or reads any world** is replayed against what she has actually learned with
  `make learned-worlds` before it is pushed. Tests start learning from nothing; her kept worlds
  (`~/.aura/state/worlds/`) hold every misreading of every visit. 164f17a72 passed every test and had her
  begin the first world she went back to already lost. A module that keeps part of a world's record
  registers how that part is read again (`core/runtime/what_she_learned_still_holds.py`).
- **Claims about Aura** must be registered with the test that validates
  them (`core/organism/model_validation.py`). A claim with no test cannot
  be registered.

## Debugging entry points worth knowing

- `AURA_PASS_BISECT_LIMIT=N` runs only the first N cognitive phases of each
  turn — binary-search N to find which phase ruined an answer.
  `AURA_PASS_TRACE=1` announces each one. Numbering restarts per turn, so N
  means the same thing on turn 40 as on turn 1, and both phase loops honour
  it: the legacy pipeline in `core/brain/cognitive_engine.py` (which serves
  chat) and `AuraKernel.tick`. Records from both land in the one
  `get_instrumentation().report()`, prefixed `legacy_pipeline/` or
  `kernel_tick/`.
- `runtime_health_report()["integrity"]` carries taint, lockdep splats,
  PSI, the OOM shed order, sanitizer findings, the last verifier report,
  telemetry limit violations, and unsupported claims.
- `get_bus_recorder().dump()` writes the event-bus ring for replay;
  `get_tracer().write()` writes a Perfetto-loadable trace;
  `get_memory_infra().diff(a, b).narrative()` names what grew.
- Full map: [docs/ENGINEERING_ADOPTION.md](docs/ENGINEERING_ADOPTION.md).
- **Morphogenesis** holds the runtime topology as state: which cell can reach
  which, changed only through a governor that measures the change and can undo
  it. `runtime_health_report()` and the system route carry the shape — version,
  bindings, components, whether it is partitioned. The experiments are offline
  and deterministic: `tools/run_morphogenesis_sandbox.py --scenario all
  --ablations`, and `--audit` prints every seam to the rest of the system
  including what is deliberately not wired. See
  [docs/MORPHOGENESIS.md](docs/MORPHOGENESIS.md).
- **Design and drawing** is a separate thing from the above:
  `core/engineering/` computes a physical design and draws it, and its
  `DEPS` forbids it reaching anything that generates a number. A value
  reaches a drawing only as a Finding carrying its formula, its inputs and
  its reference. 29 published-answer problems gate the formulas
  themselves. See [docs/ENGINEERING_DESIGN.md](docs/ENGINEERING_DESIGN.md).

## Session mechanics for this repo

- Work in a worktree under `.claude/worktrees/`; push checkpoints with
  `git push origin HEAD:main` (no remote side branches).
- A parallel agent (an OpenAI coding agent; "Zenflow" is its commit alias) shares this checkout
  and may modify files under you. `git log`/`git status` before resuming
  anything — your half-remembered work may already be committed.
- Crash forensics when the runtime dies: `data/error_logs/crash/`
  (faulthandler + loop-wedge + memory-spike stacks), `data/error_logs/stalls/`,
  `data/error_logs/memory/` (sentinel ring, tombstones, death syslogs),
  plus `~/.aura/logs/desktop-launch.log` for the live stdout stream.
