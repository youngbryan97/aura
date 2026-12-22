# Changelog

Aura uses calendar versioning (named by date rather than arbitrary version numbers). The official version string is defined in `pyproject.toml`.

Detailed changelog entries begin on 2026-08-01. Everything before that date is summarized below from Git commit history (4,080 commits across five months that landed without formal releases). The Git history is the exact record; this document provides a readable overview of key changes.

## Format

Entries are organized by month, newest first. Each entry describes what changed and why it matters. Small internal changes with no user-facing or operational impact belong in Git commit messages, not here.

Status categories:
- **Added**: New features, capabilities, and safety guardrails.
- **Changed**: Updates to existing behavior or configurations.
- **Fixed**: Bug fixes and security patches.
- **Removed**: Removed features or deprecated code.
- **Not claimed**: Features or infrastructure that have been built but do not yet have benchmark proof or verified real-world evidence.

---

## 2026-12 through 21 December

- **Board play.** Demo 08 records a 63-move draw against Stockfish 19
  through En Croissant. December work also improved board reading, play
  from an existing position, retention after stopping, and scoped reuse
  of checked endings. [Recording](docs/DEMOS_AND_RELATED_WORK.md#demo-08) ·
  [Board-game guide](docs/LEARNING_FROM_GAMES.md)
- **Request binding.** The first outside v15 audit passed 42 stages
  through isolated owner chat. It checked typed inputs and gaps before
  external effects. [Semantic binder](docs/SEMANTIC_BINDER.md)
- **Checked reasoning.** The Universal Floor can prove strategies over
  supplied state families, and the correspondence work can recheck
  transferred policies across differently named finite models.
  [Floor results](docs/F25_SYMBOLIC_REASONING_PLAN.md#december-results) ·
  [Checked transfer](docs/STRUCTURAL_ROSETTA_STONE.md)
- **Runtime.** The goal ledger records restart closure for F24.
  Current-state descriptions now render the runtime's readings directly.
  The CPU emergency worker checks for cancellation between shorter prompt
  steps. [F-Ledger status](docs/F_LEDGER_STATUS.md) · [Model roster](docs/MODEL_ROSTER.md)

## 2026-11

- **ISC preprint.** The November release packages the research record for
  the preregistered test of computational subjecthood. The confirmatory
  run passed 24 of 24 operational checks under ISC-v7.
  [Research status](docs/ISC_STATUS.md) ·
  [GitHub release](https://github.com/youngbryan97/aura/releases/tag/isc-preprint-2026-11)
- **Desktop capabilities.** November guides document durable work, local
  owner approval, program building, and learning rules from board play.
  The Brainstem default moved to Ternary Bonsai 2.5 27B.
  [Capabilities](docs/CURRENT_CAPABILITIES.md) · [Model roster](docs/MODEL_ROSTER.md)

## 2026-10 (1–17 October) — 1,163 commits (259 features, 446 fixes)

### Added
- **The learned reader's October closures** — On her resident 27B, a reader learned from the model's hidden states closed five research items. Binding and composition reached 500 of 500 on validation ([G03](docs/evidence/G03_WHICH_AND_WHETHER_2026-10-06.md), 6 October). With execution unavailable, against the incumbent reader on 62 fresh requests per stratum, held-out vocabulary went 33 to 21, depth 54 to 8 and family 62 to 47 ([G04](docs/evidence/G04_TRANSFER_V2_RESULT_2026-10-07.md)). Freely decoded public answers were right on 48 of 48 fresh compositions with the reading against 29 without ([G05](docs/evidence/G05_PUBLIC_ANSWERS_RESULT_2026-10-07.md)). Lesions cost 27 and 35 requests to none ([G06](docs/evidence/G06_COMPARISONS_RESULT_2026-10-07.md)), and the reader qualified through her resident worker ([G10](docs/evidence/G10_READER_QUALIFICATION_2026-10-07.md)).
- **Knowledge across turns** ([L05](docs/evidence/L05_KNOWLEDGE_ACROSS_TURNS_2026-10-05.md), 5 October) — One turn reads her own knowledge, the offline Wikipedia copy, the web and what her searches kept, each labelled as its own source with its date. A dated claim is checked against the turn's sources before the reply goes out, and an opinion is not sent to research.
- **Every paragraph of her corpus, searched by itself** (`core/knowledge/passage_index.py`) — A Tantivy index of about a hundred million paragraphs answers a question in milliseconds; the SQLite index it replaced took a median 3.3 s. Her chat fuses it with the careful lookup of the articles a question names. On 200 SimpleQA development questions her own answers were right on 9, with passages 58 and with fused passages 68 ([development round](docs/evidence/GENERAL_REASONING_DEVELOPMENT_RESULT_2026-10-16.md)).
- **Procedures she keeps** (`core/learning/procedures_from_solved_examples.py`) — For a kind of problem with solved examples, her model writes a program, kept only when it agrees with every known answer of the kind, half of them unseen while it was written. Her desktop chat consults kept procedures before she drafts, by a request's words or, after a checked restatement, by its meaning.
- **Learning in use** (`core/learning/examples_she_meets.py`) — An answer a person states in chat is kept as a solved example; one that contradicts a kept procedure is held as disputed. While idle she groups what she has met and writes procedures for groups large enough to check.

### Fixed
- **Five chat defects found by teaching her live on 17 October** — Her memory governor could kill the cortex worker while a hidden-state read held the model lock, and the lock was never released, so every turn fell to the fallback ladder. The repetition hold (DRY) read arithmetic that restates a number as a copy of her earlier answers and cut three answers in four off before their number. Lane choice counted a prompt's tokens at about three characters each, so digit-heavy conversations went to a lane too small for them. A question that says "he" was looked up by its other words alone. "Let me work this out" was registered as a 24-hour commitment, 49 times.

### Not claimed
- **Broad reasoning gain** (G09) — Closed 17 October. Attempt 6 held as registered (35 gained, 0 lost) and once every changed row was read (29 to 0, *p* 3.7e-9; math 13 to 0, planning 16 to 0) ([result](docs/evidence/G09_PROCEDURES_RESULT_6_2026-10-17.md)). Attempt 3's gain came from grading the two arms differently and was withdrawn; attempt 5 met its criteria but 13 of its 38 gains were grading artifacts.
- **Frontier performance** (G12) — Not run; held to the end of the list.

---

## 2026-09 — 3,229 commits (739 features, 1,426 fixes)

The month the research items were rebuilt on evidence and the runtime was held to a delivery contract.

- **RLC baseline, reconciliation and public claims** — The frozen baseline and its claim boundary ([G01](docs/evidence/G01_RLC_BASELINE_2026-09-08.md)), lineage and activation reconciled ([G02](docs/evidence/G02_RLC_RECONCILIATION_2026-09-12.md)), and public documentation matched to measured claims ([G13](docs/evidence/G13_RLC_PUBLIC_CLAIMS_2026-09-08.md)).
- **Preregistration and measurement standards** — Preregistration integrity ([G07](docs/evidence/G07_PREREGISTRATION_INTEGRITY_2026-09-14.md)) and paired public measurement ([G08](docs/evidence/G08_PAIRED_PUBLIC_MEASUREMENT_2026-09-18.md)).
- **Serving on the desktop** — Four fresh desktop requests across the four qualified families delivered exact answers with source and model identity ([G11](docs/evidence/G11_DESKTOP_SERVING_2026-09-14.md)).
- **Conversation delivery** — The R09 acceptance matrix ([evidence](docs/evidence/R09_ACCEPTANCE_MATRIX_2026-09-10.md)) and the runtime survival, successor identity and health authority records (R01, R02, R07).
- **Brainstem lane** — Ternary Bonsai 2 27B at two bits replaced the 9B brainstem ([evidence](docs/evidence/TERNARY_BONSAI_2_27B_2026-09-17.md)).
- **Inventory and retention** — Every live model role resolved by `tools/model_inventory.py` ([Q01](docs/evidence/Q01_MODEL_INVENTORY_2026-09-13.md)) and every place Aura writes classified by `tools/disk_retention.py` ([Q02](docs/evidence/Q02_DISK_RETENTION_2026-09-13.md)).

## 2026-08

### Added
- **Documented four key technical limitations** (`CLAIMS_NOT_SUPPORTED.md` §17-20) —
  - **IIT 4.0 (Consciousness theory metric)**: The system's φ (phi) measurement is a statistical approximation based on observed state transitions, not the exhaustive causal calculation required by Integrated Information Theory 4.0.
  - **Concept activation vectors**: These internal representation vectors are calculated live at runtime, meaning an outside observer cannot recreate the exact same bundle without running the identical live session.
  - **Recurrence training loop**: The training scripts and preregistered experiment plans exist, but we have not yet produced a trained model run that beats its baseline on held-out test data.
  - **Stability guarantees**: The system's state space is bounded within limits, but we have not mathematically proven that it always settles into a stable state (bounded does not mean contractive).
  Each entry clearly explains what the code currently does and what specific evidence would be needed to prove the claim.
- **Skills cannot exceed their declared permissions** (`core/skills/effect_reach.py`, `tools/check_skill_effect_scope.py`) — Skill registration previously rejected skills that lacked a declared `effect_scope`, but never checked if the code matched the declaration. This allowed permissions mismatches: `network_ops` declared `read_only` while opening network sockets and spawning processes, bypassing user confirmation; `network_recon` resolved domain names under the same read-only tag; `listen` saved recorded audio under read-only; and `branching_futures` claimed `pure_compute` (calculation only) while building an isolated sandbox. All four permissions have been corrected. Automated checks now enforce scope matches during skill registration and in CI tests, with eleven remaining legacy mismatches tracked on a strict list that can only shrink.
- **Code ownership, mandatory reviews, and branch protection** (`.github/CODEOWNERS`, `config/branch_protection_policy.json`, `tools/check_review_policy.py`, `tools/check_branch_protection.py`) — The `main` branch previously reported `protected: false` with no required status checks. As a result, 16 automated test jobs were purely advisory, and two failing jobs were ignored on `main`. Branch protection rules are now defined in configuration and applied automatically. An automated validation check ensures that required CI tests match the actual GitHub Actions workflows, preventing unmonitored test drift.
- **Threat model backed by active attack tests** (`docs/THREAT_MODEL.md`, `SECURITY.md`, `tests/security/`, `tools/check_threat_model.py`) — Documents 14 categories of security threats. Each threat defines its corresponding defense control and includes an automated test that simulates the attack from an adversary's perspective. The documentation explicitly notes (and automated checks enforce) that no external, independent security firm has audited or penetration-tested this system.
- **Central dependency contract** (`config/dependency_contract.json`, `tools/check_dependency_contract.py`, `tools/derive_lockfile.py`) — A single source of truth defining which packages every build installs. The validation check identified and resolved five contradictions between package declarations and actual build scripts.
- **Release lifecycle policy** (`docs/RELEASE_LIFECYCLE.md`, `tools/check_release_ready.py`) — Defines release channels, supported platforms, upgrade compatibility rules, and build requirements for release tags. The documentation clearly states that no official public release has been published yet.
- **Single source of truth for product facts** (`config/product_facts.json`, `tools/check_product_facts.py`) — Core project settings (Python version, software license, default port, and package version) now each have a single canonical owner. Automated checks verify that all documentation and configuration files match these values.
- **Verified code refactoring tool** (`tools/extract_seam.py`) — A tool for extracting code into helper functions that verifies behavior does not change. It checks the extracted code token-by-token against the original code before writing any changes.
- **Verified reasoning improvements on 32B model tasks** (`core/brain/llm/semantic_neural_serving.py`) — On a fixed benchmark of 60 structured reasoning tasks across four domains, a recurrent controller (which loops intermediate reasoning steps back into the model) solved 60/60 tasks correctly, compared to 16/60 using standard single-pass generation. Control tests confirmed the gain comes specifically from this controller: disabling controller coefficients (a lesion test) dropped accuracy to 5/60, and a baseline wiring test scored 7/60. No task category regressed. One category was already at 100% (15/15) with standard generation and stayed there, while the other three categories accounted for all 44 newly solved problems (paired one-sided exact *p* = 5.7 × 10⁻¹⁴). This runs in the live execution path at a median latency of 5.325 ms (120/120 exact matches and 120/120 lesion-disrupted). While change CP824 unblocked this feature from requiring a desktop environment (`desktop_required`), it remains restricted from general conversation: `ordinary_chat_authorized` remains locked to `False`, and requests must conform to a strict task grammar rather than freeform chat. This validated two research milestones previously listed as unproven; see [docs/INTRINSIC_RECURRENCE.md](docs/INTRINSIC_RECURRENCE.md) for details.
- **Intent matching using examples instead of keyword lists** (`core/language/learned_matcher.py`) — Pattern matchers previously used regular expressions with hardcoded keyword lists, which frequently failed on unexpected phrasing (for example, phrasing like "I saved it as sitting_timer.html" missed an action rule due to minor differences in wording). Matchers now use text embeddings (mathematical representations of meaning) evaluated against registered positive and negative examples. The decision boundary is calculated using leave-one-out cross-validation, and the matcher abstains from deciding when confidence falls into an ambiguous zone between positive and negative examples. Because it relies on embeddings rather than text generation, it cannot be steered off course. On held-out test paraphrases, desktop routing accuracy reached 0.979 AUROC (where 1.0 represents perfect classification).
- **Dynamic observe-decide-act loop for browser automation** (`core/skills/sovereign_browser.py`, `pursue` mode) — Fixed automation scripts fail whenever a web page changes dynamically based on earlier input. The new `pursue` mode maintains page understanding across interaction steps, batches independent decisions together, and checks for actual forward progress instead of relying on rigid timeouts (which previously cancelled working multi-step form submissions after 181 seconds). The browser loop does not grant itself special permissions; all actions must obtain standard execution leases, generate audit receipts, and verify physical web effects. Documented in [docs/BROWSER_PURSUIT.md](docs/BROWSER_PURSUIT.md).
- **Centralized registry for system state readings** (`core/brain/observable_registry.py`) — Defines 26 "observables" (system signals such as clipboard contents, screen state, the current time, queued background tasks, conversation history, and verified actions). Each observable specifies how it is detected, how data is retrieved, and sample test cases to validate recognition accuracy. This ensures the assistant inspects ground-truth system data rather than guessing answers from model weights.
- **Low-latency streaming speech generation** (`core/conversation/reply_stream.py`) — The text generation pipeline already produced responses word-by-word, but the speech synthesizer previously had to wait for the complete answer before speaking because output chunks were broadcast on a shared global channel. Responses are now piped directly to the voice pipeline per turn. Sentences and clauses are verified against safety governance and sent to the speech synthesizer as they are generated. Spoken response time no longer slows down on longer answers, removing the need for an artificial 45-word spoken limit that previously forced spoken answers to be much shallower than typed ones.
- **Hands-free ambient listening** (`core/voice/duplex/addressivity.py`) — Enables continuous listening without requiring a push-to-talk button. Instead of relying solely on a wake word, the system evaluates multiple contextual cues: whether Aura was addressed by name, whether a conversation was already underway, phrasing, speaker volume relative to their baseline, and background voices. These factors are evaluated through an explicit rule hierarchy (ladder) rather than an opaque numerical score, making false activations easy to inspect and debug. The system defaults to ignoring audio ("fails closed") when intent is unclear.
- **Acoustic end-of-turn detection** (`core/voice/duplex/acoustic_endpoint.py`) — Analyzes vocal pitch contour (fundamental frequency, F0) at the end of speech to detect whether a user is pausing to think or has finished speaking. The detector is designed to only ever *extend* listening time, never shorten it. A mistaken detection simply waits an extra moment and will not interrupt the user mid-sentence.
- **In-chat media playback** (`core/media/`, `interface/routes/media.py`) — Commands like "play [track]" find local media files on the machine and stream playback directly inside the chat interface instead of launching external players. Supports HTTP range requests, allowing users to scrub and seek through audio without waiting for the full file to buffer. Media paths are mapped to internal opaque IDs, preventing file path traversal vulnerabilities in playback URLs.
- **High-resolution visual inspection** (`core/senses/sight.py`, `core/language/sight_intent.py`) — Visual queries (such as "how many fingers am I holding up?") capture an immediate high-resolution camera frame and process it with a vision model. This is separate from the low-resolution background presence monitor (320×240 pixels), which only checks whether someone is sitting in front of the screen. Voice commands like "turn on the camera" toggle the exact same software setting as the UI switch, keeping user controls, privacy settings, and hardware state synchronized. Performance: worker process starts in 5.0 seconds, takes ~0.7 seconds per image query, and scored 4/4 on stylized hand gestures (see limitations under **Not claimed**).
- **Explainable tool and action failures** (`core/conversation/failure_context.py`) — When an action or skill fails, the system logs structured error context: what it attempted, the exact error encountered, how the failure was confirmed, and what alternative options remain. The language model uses these facts to explain the problem clearly in conversation rather than giving a generic error message.
- **Pre-execution safety contracts for physical devices (Reality Reach)** (`core/reality_reach/`) — Requests to interact with physical hardware compile into strict data contracts that declare all communication channels and verify reachability before execution begins. If a request cannot be fulfilled, the system issues an explicit limitation certificate instead of simulating success. Device commands track three distinct lifecycle phases: command dispatch, hardware execution, and verified physical effect (`EFFECT_VERIFIED`). This prevents network delivery from being confused with completed physical actions. Registered hardware interactions route safely through `HardwareManager` and `BaseHardwareDevice.safe_execute`.
- **OS-level sandboxing for generated Python code** (`core/sandbox/`) — Python code generated by the model runs within kernel-level isolation (`sandbox-exec` on macOS, `bwrap` on Linux) with network access blocked by default. If a supported sandbox mechanism is unavailable on the host system, execution is **strictly refused** rather than running unprotected.
- **Input validation and redaction helpers** — Added a shared numeric bounds checker for values accepted from outside the process, and a standardized utility to redact sensitive structural data from logs.

### Changed
- **Shell commands run sandboxed by default** (`skills/shell.py`, `security/sandbox.py`) — The shell tool previously defaulted to running commands directly on the host machine without sandboxing, leaving the filesystem and network open. Commands now default to `SecurityLevel.CONFINED`, which applies system resource limits (rlimits), an isolated profile, a sanitized environment, and restricted file access paths. Unconfined host execution now requires explicit administrative authorization.
- **Architectural layering rules cover the entire codebase** (155 `DEPS` dependency rules, up from 7; `tools/generate_deps.py`) — Every core package and external module importing core packages now has explicit dependency rules generated from the project's import graph. Introducing a new cross-package dependency now requires explicitly updating a `DEPS` file.
- **Unified code formatting and linting standard** (`config/ruff_strict_files.txt`) — Standardized on Ruff and mypy across the codebase, replacing fragmented linters (Black, isort, and flake8). Cleaned up code style across the repository to enforce consistent formatting.
- **Strict type checking ratchet** (`tools/check_typed_surface.py`, `tools/typecheck_changed.py`) — 1,703 out of 2,799 production Python modules now have full type annotations on all function parameters and return values. Automated CI checks ensure this number never drops, and any modified file must pass strict mypy type checking before it can be merged.

### Fixed
- **Resolved five cache and state defects in the latent cortex engine** (`kv_state_tree.py`, `recurrence.py`, `recurrent_depth.py`, `engine.py`) — Fixed 29 test failures in `tests/test_latent_cortex_engine.py` that caused the recurrent reasoning engine to fail on every run:
  - Cache snapshot incompatibility: `_snapshot_recurrent_caches` produced a live MLX cache format `("buffers", keys, values, meta_state, coordinates)` that `_snapshot_commitment` and `_cache_matches_snapshot` did not recognize, throwing errors during save and restore.
  - Branch pruning confusion: Pruning checks tracked content hashes instead of branch lineage. Because deterministic generation produces identical hashes on retries, retried paths were mistakenly treated as previously rejected branches.
  - Floating-point tolerance error: The divergence check between reasoning paths had an overly narrow numerical tolerance (±1e-7), causing identical floating-point outputs (which yielded -1.7e-07 due to standard float32 precision limits) to be falsely rejected as invalid. Tolerances are now derived from layer width and floating-point epsilon.
  - Shared memory buffers: Two supposedly isolated cache lanes actually shared underlying key-value memory arrays upon restoration, meaning divergence measurements between them were artificially zero.
- **Path traversal vulnerabilities in shell and workspace sandbox** — Path checks previously used simple string prefix matching (`startswith`), which improperly permitted access to sibling directories (for instance, allowing `/allowed/project-evil` when only `/allowed/project` was allowed). Both the shell tool and the workspace sandbox now properly enforce directory boundaries.
- **Unverified command execution endpoints** (`skills/shell.py`, `core/cybernetics/omni_tool.py`, `core/body/terminal_motor.py`) — Three internal interfaces executed caller-supplied system commands without consulting the central governance system (the Will). The static analysis check designed to prevent this was expanded to scan all directories and subprocess execution functions.
- **Database migration validation** (`core/db/migrations.py`) — Database migration checksums were previously recorded but never re-checked on subsequent runs, allowing migrations modified after execution to be skipped. Migration checksums are now verified against the ledger, and interrupted migrations record a `started` state to prevent partial migrations from passing silently.
- **Silent dependency failure in release builds** — Release build scripts attempted to run `pip install -r requirements/runtime.txt || pip install -r requirements.txt || true` (where the first file has never existed), ignoring the error and proceeding to package, sign, and notarize software missing critical runtime dependencies.
- **Incorrect license label in Docker image** — The Docker container image metadata listed an `MIT` open-source license, conflicting with the repository's proprietary all-rights-reserved license.
- **Method length check loophole** — The script tracking maximum method length previously updated baselines automatically with `--write-baseline`, allowing code complexity increases to be saved rather than prevented.
- **Typecheck build failures** — Resolved three `no-any-return` mypy typecheck errors caused by untyped imports leaking through `--follow-imports=skip` into modules that declare explicit return types.
- **Silent vision subsystem failures** — Image queries were failing silently across the repository. The vision worker omitted image data from prompts sent to the model, and the prompt template omitted image tokens. As a result, the model answered purely by guessing from the text prompt with unearned confidence. Under the hood, raw base64 image strings were passed where file paths were expected, and uncaught exceptions caused the vision worker process to crash completely on errors.
- **Crash during vision client shutdown** (`MLXVisionClient.stop()`) — Attempted to call `join()` on an unstarted worker subprocess, raising an unhandled exception that masked the original startup error.
- **Redundant vision model processes** — Every vision request spawned its own client process holding 1.2 GB of model weights in memory. Vision requests now share a single managed client via `get_vision_client()`.
- **Missing `torchvision` dependency** — `transformers` 5.x requires `torchvision` to initialize image processors. Without it in dependency manifests, text models loaded normally while vision processing failed entirely.
- **Unconnected streaming speech pipeline** — Streaming speech generation had unit tests but was never connected to production voice channels. The voice pipeline continued to wait for full responses before speaking, negating the latency improvements.
- **Addressivity bug after three turns** — The speech detection gate attempted to call a class property as a method. Starting on the fourth utterance of every session, this raised an exception that caused the system to fail open, answering every background sound without checking if it was addressed.
- **Fragmented conversation history between voice and text** — The voice WebSocket used per-connection UUIDs instead of the persistent session ID. Switching between typing and speaking—or reconnecting a dropped network socket—caused the assistant to lose conversational context and start a brand-new conversation.
- **Desynchronized voice playback history** — Streamed replies were logged as spoken the moment text was queued for synthesis, rather than when audio actually played through speakers. When interrupted, conversation history claimed users had heard sentences that were cut off before playing.
- **Environment variable leakage into sandbox** — Sandboxed processes previously inherited the parent application's full environment variables. Sandboxed environments now run with cleaned environments and absolute binary paths.
- **Unconfined benchmark execution** — Fixed two evaluation benchmark harnesses that executed generated code directly inside the privileged runner process rather than an isolated sandbox.
- **Insecure cloud SSH deployment** — Cloud deployment scripts accepted any remote SSH host key without verification, leaving connections open to machine-in-the-middle attacks.
- **Unintended cloud resource allocation** — Merely importing the cloud launcher module triggered automatic provisioning across 20 cloud regions as an import side effect.
- **Faulty benchmark validation check** — Fixed a benchmark check that could report passing results even when the model answered every single test case incorrectly.

### Not claimed
- **Physical device control**: We make no claims regarding physical actuation, real-world hardware effects, hardware weak points, or physical safety guarantees. The RR-10 acceptance test suite is still open, and the P0–P6 evidence validation process is not yet implemented. See [docs/REALITY_REACH.md](docs/REALITY_REACH.md).
- **Voice latency numbers**: We make no specific end-to-end latency claim for voice conversations. Streaming clauses removes the dependency where time-to-first-audio grew with total response length, and tests verify this architectural fix. However, full end-to-end speech latency under load with the 32B model has not been benchmarked. Previous numbers in `core/voice/duplex/config.py` measured isolated components (Kokoro text-to-speech synthesis rate and Whisper speech decoding) rather than the full end-to-end pipeline.
- **Hands-free speech detection accuracy**: We make no numerical claim about speech addressivity accuracy (distinguishing when a user is speaking to Aura versus speaking to someone else). Current rules were tested against simulated transcripts rather than audio recorded in real noisy rooms (such as rooms with televisions or background phone calls). False-positive and false-negative rates in real environments remain unmeasured. Acoustic endpoint thresholds in `acoustic_endpoint.py` are based on academic literature rather than host-measured data; what is proven is simply that false readings will safely wait longer rather than interrupting.

### Documentation
- **Automated documentation drift linter** (`tools/lint_doc_drift.py`, `make doc-drift`) — While existing checks verified prose style (`make writing`) and numerical claim constants (`make claim-constants`), nothing verified file paths, markdown links, `make` targets, environment variables, or counts mentioned in documentation. Added an automated checker with 31 test cases integrated into `make quality` and CI. On its first run, it identified dead links, non-existent environment variables, nine unused emergency kill-switches, and outdated test counts (documented in [docs/DOC_STATUS.md](docs/DOC_STATUS.md) on 2026-08-21).
- **First documentation reconciliation** — Verified all 179 active documentation files against the codebase. Corrected a documented test count that was off by a factor of 3, updated an architecture map that was 400 files out of date, removed mentions of non-existent files and environment variables, and fixed supply-chain installation guides that referenced missing requirements files. Added [docs/DOC_STATUS.md](docs/DOC_STATUS.md), [docs/README.md](docs/README.md), [AGENTS.md](AGENTS.md), and operational runbooks for 19 known failure modes.
- **Second documentation reconciliation (2026-08-13)** — Validated 2,317 file and symbol references across 272 tracked documents (1,660 commits later). Corrected nine broken links, updated the test suite count from 24,931 to **34,382**, updated the module map (154/2,597 → **153/2,741**), and updated model specifications to reflect actual production backends:
  - Brainstem lane: updated from Qwen2.5-7B to **Qwen3.5-9B**.
  - Speech recognition (ASR): updated from Whisper to **Parakeet TDT**.
  - Text embeddings: updated from MiniLM to **Qwen3-Embedding-0.6B**.
- **New and updated architecture documentation** —
  - Added a dedicated landing page for the recurrent reasoning engine: [docs/RECURSIVE_LATENT_CORTEX.md](docs/RECURSIVE_LATENT_CORTEX.md), clearly separating claim verification levels from technical specifications.
  - Added [docs/INTRINSIC_RECURRENCE.md](docs/INTRINSIC_RECURRENCE.md), documenting recurrence model training and benchmarks (which previously existed only as ledger notes).
  - Added [docs/COGNITIVE_ARCHITECTURE_ADOPTION.md](docs/COGNITIVE_ARCHITECTURE_ADOPTION.md), reviewing integration with classic cognitive frameworks (Soar and ACT-R).
  - Added [docs/MODEL_ROSTER.md](docs/MODEL_ROSTER.md), detailing every model used across the system along with its benchmark metrics.
  - Added section 19 to `ARCHITECTURE.md`.

---

## 2026-07 — 2,041 commits (346 features, 681 fixes)

The heaviest development month, with bug fixes outnumbering new features two to one.

- **Long-conversation performance limit fixed** — A bug previously made conversations slow down severely or fail after roughly 15 turns. This was not a model reasoning failure; an uninitialized prompt cache was being wiped every turn, forcing the model to re-process the entire conversation history from token zero every time. Detailed in `artifacts/closeout/endurance_ceiling/ROOT_CAUSE.md`.
- **Continuous internal system health model** (`core/metacognition/faculty_model.py`) — Tracks subsystem health with explicit metric floors, targets, and operational limits. Unmeasured components are treated as blind spots rather than assumed healthy. Subsystem priority is weighted by how many other components depend on it.
- **Associative entity memory** — A centralized memory store where people, places, concepts, and tools accumulate persistent attributes, factual history, interactions, and contextual significance over time.
- **Structured screen understanding and native desktop controls** — Interacts with operating system windows using native geometry, window hierarchy, and window layering (z-order) instead of guessing click targets from raw pixel screenshots and OCR text.
- **Core system resilience infrastructure** — Added security taint tracking, lock dependency detection (lockdep), pressure stall information (PSI) monitoring, an out-of-memory (OOM) load-shedding ladder, standardized telemetry metrics, architectural invariants in `core/verify/`, and automated `make layering` import gates across seven incremental rollouts.
- **Recurrent reasoning model training (SPARK)** — Supervised fine-tuning (SFT) and reinforcement learning (GRPO) training runs for the resident 32B model, using preregistered test tasks and isolated test sets to prevent data contamination.
- **Voice synthesis, user interface clarity, and core conversational components.**

## 2026-06 — 1,016 commits (106 features, 85 fixes)

Focused on formal reasoning validation, automated verification, and system telemetry:
- **Verified reasoning system**: Model reasoning steps are verified against an automated checking harness before execution.
- **Evidence classification taxonomy**: Categorizes claims and hypotheses as `PROVEN`, `SUPPORTED`, `CONJECTURE`, or `REFUTED`.
- **Code reconstruction and self-inspection**: System tools to analyze repository structure (program-DNA) and track internal system execution state.
- **Flight recorder and safety boundaries**: Comprehensive runtime execution logging, system state tracking, and strict self-binding safety constraints (the Ulysses Covenant).

## 2026-05 — 598 commits

Focused on security posture and engineering standards:
- **Defined twelve formal engineering standards**: Published the `*_STANDARD.md` quality requirements.
- **Security compliance mappings**: Aligned system controls with industry security frameworks (OWASP, NIST Secure Software Development Framework / SSDF, and MITRE ATLAS for AI security).
- **Security model and operational procedures**: Formalized the system threat model, role permission matrix, and incident response runbooks.

## 2026-04 — 327 commits

Focused on production hardening and governance infrastructure:
- **Governance enforcement**: Introduced safety policy enforcement (`make governance-lint`) to ensure code and tools do not bypass safety checks.
- **Capability authorization tokens**: Introduced scoped authorization tokens to manage tool and skill permissions.
- **Reliability and recovery**: Added safe state recovery mechanisms (stem-cell reversion), service level objective (SLO) definitions, platform deployment rules, and the initial set of operational runbooks.

## 2026-02 / 2026-03 — 3 commits

Repository initialized on 2026-02-23.

---

## Known version drift

`pyproject.toml` currently lists version `2026.4.20`, which has fallen behind the calendar date. The version string has not been updated automatically because setting release version numbers is an intentional release management decision rather than a routine documentation edit.
