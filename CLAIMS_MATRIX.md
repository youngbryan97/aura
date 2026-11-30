# Aura Claims Matrix

<!-- reader-navigation:start -->
> A test states what will be measured, what it will be compared with, and what counts as a pass.
>
> Source code, a passing test, and a useful result in practice each answer a different question. To see whether memory helps, try the same tasks with memory enabled and disabled. Keep every success and failure.
>
> [Plain-language guide](docs/PLAIN_ENGLISH_GUIDE.md#measurement) · [Terms and examples](docs/VARIABLES_EXPLAINED.md#measurement) · [Evidence and related work](docs/DEMOS_AND_RELATED_WORK.md#measurement)
> [All docs](docs/DOCUMENTATION_INDEX.md) · [Glossary](docs/GLOSSARY.md) · [Worked formulas](docs/FORMULAS.md)
<!-- reader-navigation:end -->

Use this page to find a claim, see what evidence supports it, and check
what would change its classification. The labels distinguish support from
local tests, causal comparisons, and external validation. Claims still
open or retired have their own classifications.

The earlier gate results apply to their recorded profiles and dates.
The 25 October 2026 reading records G09 passing its registered math and
planning criterion, with L09 and G12 open.
[G09 result](docs/evidence/G09_PROCEDURES_RESULT_6_2026-10-17.md)

## Contents

- [How to read claim labels](#read-this-before-the-table) · [Claim classifications](#claims-classification-summary)
- [Tests that can overturn a claim](#falsification-ledger) · [Later reasoning and learning](#later-reasoning-and-learning-results)
- [Detailed definitions](#detailed-claims-definitions) · [Open claims and limits](CLAIMS_NOT_SUPPORTED.md)

## Read this before the table

For the November measurements, see
[what reaches a reply](docs/CURRENT_CAPABILITIES.md#understand-what-reaches-a-reply).
Claim 4's older rows concern the original 32B and 1.5B experiments. On the
fused 27B, the replacement basis passed the five-check qualification at
strength 0.5 and changed six of eight continuations. That result supports
a measured change in output for that model and basis.
[Recorded user turns and paired trial](docs/evidence/F01_STEERING_ON_USER_TURNS_2026-11-10.md)

The table gives the engineering meaning of the project's research names.
For example, “Operational Volition” names action selection. Other names you
will find in tests and modules include “Synthetic Cognitive Entity”,
“Experience-Adjacent Indicators”, “Qualia Engine”, “Phenomenal Richness”,
“Consciousness Guarantee”, “Personhood Proof Battery”, and
“Strange-Loop Detection”. The definition and evidence beside each name
give the scope of the claim.

| Reads as | Is |
| :--- | :--- |
| Volition / Will | An algorithm picking an action based on weighted parameters, and saving a signed record (receipt) of the choice |
| Cognitive entity | Several locally defined test suites passing together in one test run |
| Experience-adjacent | Internal numbers (state variables) that measurably affect prompts, memory storage, and status reports |
| Qualia / phenomenal | Numeric metrics measured from model activations (like entropy/randomness, novelty, and rate of change) |
| Φ / integrated information | A custom summary calculation combining selected internal state variables |
| Neurochemical | Hand-coded numeric variables given biology-inspired names (like dopamine or serotonin) |
| Guarantee / proof battery | A suite of automated tests that we wrote and run ourselves |
| Locally demonstrated | Passed on our local test machine, under our test setup, using our own tests |

### Retraction and preservation

A flawed or unfair result gets a machine-readable `RETRACTION.json`.
`make evidence-integrity` fails if a claim above `not proven` depends on
that result. This check was introduced after Claim 14 remained
`locally demonstrated` for a month despite the flaw in its main benchmark.

The sidecar records the retraction while the original measurement stays
byte-identical in Git history. This keeps the evidence needed to investigate
what went wrong.

## Claims Classification Summary

| Claim | Classification | Evidence Path / Blocker |
| :--- | :--- | :--- |
| **1. Governed Runtime** | `causally demonstrated` | `core/executive/authority_gateway.py`: all sensitive operations (such as tool execution and file modifications) route through a closed-by-default gateway that emits signed receipts; verified by readiness checks and receipt coverage validators. |
| **2. Persistent Memory** | `locally demonstrated` | `core/memory/`: preserves context and retrieves conversational history across independent runtime sessions, verified by continuous experience stream tests and SQLite/vector database integration tests. |
| **3. Causal Internal State** | `locally demonstrated` | `core/state/aura_state.py`: internal variables (such as homeostatic balance markers and focus parameters) measurably shape prompt assembly and model decisions, verified by state-to-behavior coupling tests. |
| **4. Affect Steering** | `locally demonstrated` | **Re-established 2026-08-06 by measurement, after being downgraded the same day.** Tested in `artifacts/ablation/affect_causality_scorecard_n160.json` (running on a resident 32B model, n=160 test runs, injection magnitude 150): generated text measurably reflects the target emotional state vector at a statistically significant **p=0.0005** against 2,000 random label permutations. In contrast, injecting a **magnitude-matched permutation of the same vector** (the same numbers in a scrambled direction) produces no effect (p=0.571). Because both tests use the exact same magnitude and components, this confirms that what changed the text was the vector's actual direction (its meaning), not simply adding noise to the model's activations. This passes the test demanded by critics who called the feature 'dressed-up feature extraction'. **Three technical bugs had to be resolved before this could be measured:** (1) `mx.norm` does not exist in this version of the MLX library; a diagnostic call running every 50th injection threw an uncaught error after applying steering, causing the handler to discard the steered block and fall back to unsteered text; (2) opposite emotional states originally produced vectors with a high positive cosine similarity of **+0.6285** because raw activation values shared a large common baseline; centering vectors against a neutral reference dropped their similarity to **-0.8437** (genuinely opposing directions); (3) `_effective_alpha()` dropped steering strength to 0.35 whenever updates were more than 2 seconds old, silently cutting off steering on any generation taking longer than two seconds. **Scope and strict limits:** This finding holds at an experimental injection magnitude of 150. In contrast, the shipped default setting (`DEFAULT_ALPHA`) uses an effective multiplier of 3.0, where steered text is byte-for-byte identical to unsteered text. The mechanism works, but the original default configuration was too weak to trigger it (see row 4a for the resolution). Tested on one vocabulary metric (a sentiment word list that matched on 37.5% of outputs), on one task family, on one model. |
| **4a. Shipped Steering Magnitude Clears Its Own Effect Threshold** | `locally demonstrated` | **Closed 2026-08-06 by commit `c7dcc548a`.** (This row previously cited old, pre-fix constants for nine days after they were replaced in code, leading an external reviewer to conclude that emotional steering never reaches the model's residual stream.) The underlying bug was real: steering magnitude was previously defined as a fixed absolute number added to a unit direction vector. That approach fails across different models because the internal residual stream grows wider and deeper with larger models. A fixed nudge that works on a small model gets swallowed in a large one, and the original default of 3.0 was below the detection threshold on both models—leaving steered and unsteered outputs identical. **The fix:** Steering strength (alpha) is now calculated as a relative fraction of the model's actual internal activation norm (the residual-stream norm) on the fly, automatically adapting to any model size without manual tuning. Tested across models: on a 1.5B model, text first changes at fraction 0.2 and breaks down (degenerates) by 0.8; on a 32B model, text changes at 0.05 and remains coherent at 0.8. Therefore, `DEFAULT_ALPHA` is 0.2 — the smallest fraction clearing the threshold on BOTH models — and `_INJECTION_ALPHA_CEILING` is 0.6, well under the measured point of text degradation. In addition, `_SYNC_STALE_AFTER_S` was previously 2.0 seconds, which caused steering to drop to a low fallback value mid-generation on any run taking longer than two seconds; `_SYNC_STALE_AFTER_S` is now 120.0, which prevents mid-sentence cutoffs while still detecting frozen background threads. **Scope:** This demonstrates that the default steering fraction is large enough to change greedy-decoded text across models. However, the statistical causality test from Claim 4 (p=0.0005) was measured at an absolute magnitude of 150 and has not yet been re-run at this relative fraction; this row confirms the magnitude is adequate, but does not claim that the full causality result has been re-verified at this specific setting. The automated check `make claim-constants` now fails if any claim matrix entry cites a constant that no longer matches the codebase. |
| **5. System 2 Planning/Search** | `locally demonstrated` | `core/cognition/mcts_world_model.py`: deliberate step-by-step reasoning using Monte Carlo tree search (evaluating alternative plans and catching flawed steps before executing), verified by tree planning and "what-if" search tests. |
| **6. Self-Repair** | `locally demonstrated` | `core/runtime/self_repair_ladder.py` validates proposed repairs through required probes; missing probes reject the patch. The ladder alone does not generate a repair or prove autonomous recovery from every fault. |
| **7. Self-Modification** | `locally demonstrated` | `core/self_modification/mutation_safety.py`: the system can draft code fixes for its own skills, but patches must pass isolated sandbox quarantine, static analysis, and safety checks before being applied. |
| **8. Operational Volition** | `causally demonstrated` | **Operationally: an algorithm scores candidate actions against weighted parameters, selects one, and signs a receipt naming the decision, the authority that approved it, and the evidence expected.** In plain terms, this is standard deterministic or probabilistic decision-making paired with a tamper-evident audit log. Weighing alternatives, saving a decision record, attaching an authorization signature, and logging a receipt ID do not make action selection a different kind of thing—they make the agent's choices reviewable and auditable, which is the actual and useful claim. Nothing here is evidence of willing in any richer sense (see Claim 19). Implementation: `core/governance/will.py` (`UnifiedWill.decide` returning a `WillDecision` with cryptographic receipt IDs), `core/executive/authority_gateway.py`, and decision logs in `RECEIPTS.jsonl`. A receipt proves that a decision pathway ran in code; it cannot prove that the goal was wise, the world was understood, the success criteria were adequate, or the final result was useful. |
| **9. Autonomous Agency** | `locally demonstrated` | `core/autonomy/autonomous_research_orchestrator.py`: pursues multi-step goals autonomously, breaking objectives into subgoals and adapting to feedback without requiring a person to prompt each individual step. |
| **10. Emergent Intelligence** | `not proven` | Evidence needed: a defined capability and matched, independent comparisons on fresh tasks. G09 supplies a positive result on its registered math/planning scope; unrestricted emergence or general superiority is not established. Hardware size alone does not decide that claim. |
| **11. Entity-in-a-Box Behavior** | `locally demonstrated` | `tests/test_sandbox_hardening.py`: the declared sandbox cases exercise directory and host-effect restrictions; passing them is not a universal proof against escape. |
| **12. External Real-World Validation** | `not proven` | Blocker: Requires independent, external third-party evaluation and verification on live production networks outside our local setup. |
| **13. DNU AGI** | `not proven` | `artifacts/current/agi_live/` recorded a perfect 100/100 score on a project-authored 100-task battery. While the automated grader scored the full Aura system fairly on those tasks, this is merely an absolute score on our own internal test suite. It does not prove superiority over any other AI system because the baseline models it was compared against were severely restricted (given a 160-token limit on tasks requiring much more output)—see `artifacts/current/agi_live/RETRACTION.json`. General artificial intelligence (AGI) itself remains completely unproven. |
| **14. AGI-Candidate** | `not proven` | **Retracted 2026-08-06.** This claim was previously listed as `locally demonstrated` even while its description admitted that its primary benchmark was unfair. In the original `agi_live` test, baseline models were cut off at 160 tokens, while the full Aura agent had virtually unlimited tokens and external tool solvers on problems that could not be answered in 160 tokens. (The identical 16.67% score across three completely different baseline models was an artifact of this token cap, not genuine agreement). Furthermore, the component-isolation tests only tested deliberate planning (System 2). An unfair comparison provides zero scientific evidence. Machine-readable retraction: `artifacts/current/agi_live/RETRACTION.json`; full audit report: [docs/DNU_BASELINE_FAIRNESS_AUDIT.md](docs/DNU_BASELINE_FAIRNESS_AUDIT.md). Blocker: A fair re-run where all models receive equal compute and token budgets, satisfying the `replacement_requirements` defined in the retraction. The automated check `make evidence-integrity` prevents any claim above `not proven` from relying on retracted evidence. |
| **15. Local Production Gate Readiness** | `locally demonstrated` | Clean pass status of configured local readiness gates, production-surface code linters, and artifact consistency checks. |
| **16. Mature RSI** | `not proven` | Blocker: Recursive self-improvement (the system improving its own core intelligence). While the training loop in Claim 23 runs without human supervision, testing has not shown consistent capability gains on unseen test tasks. The automated log classifies results as `BOUNDED_SELF_OPTIMIZATION` (tuning within existing limits) rather than genuine capability growth. |
| **17. Subjective Consciousness** | `not proven` | Strictly unsupported. This project has not established phenomenal experience; theory-dependent arguments require their stated assumptions and valid evidence. |
| **18. Personhood** | `not proven` | Strictly unsupported. The project does not claim legal personhood. Moral status is not settled by a software label or test battery. |
| **19. Metaphysical Free Will** | `not proven` | Strictly unsupported. Aura operates purely on deterministic and probabilistic computational volition. |
| **20. Indefinite Autonomy** | `not proven` | Blocker: Running continuously without memory leaks, crashes, or slowdowns over long horizons requires 72+ hour soak runs that have not yet been completed. |
| **21. Synthetic Cognitive Entity** | `locally demonstrated` | **Operationally: five locally defined test batteries — boxed agency, operational volition, unified scenario, memory continuity, receipt coverage — pass together in one profile.** "Entity" here names that conjunction and nothing else. It is a label this project defined for a set of tests this project wrote; it is not a finding about what Aura is, and a reader should not have to reach a ledger to learn that. The interesting engineering content is that the batteries pass TOGETHER rather than separately, which is a real integration result and a much smaller claim than the phrase suggests. |
| **22. Experience-Adjacent Indicators** | `locally demonstrated` | **Operationally: state variables measurably influence prompt assembly, memory writes, and self-reports.** The coupling is causal and tested. It is also close to guaranteed by construction: the state is serialised into the prompt and the model is instructed to answer consistently with it, so "I feel curious" is a state-to-language pipeline working as built. That demonstrates the pipeline is connected — which was worth proving, and was once NOT true (see the disconnected-hook history in Claim 4's row). It is not evidence of introspective access, and "experience-adjacent" should be read as naming the pipeline, not the experience. |
| **23. Compounding Weight-Learning Loop (mechanism)** | `locally demonstrated` | `core/learning/weight_compounding.py` + `artifacts/learning_compounding/2026-07-07-1p5b-2cycle/` — two unsupervised cycles: self-play verifier-graded DPO harvest → train → sealed held-out gate → promote → generation N+1 trains on N's published artifact (manifest-chained, hash-chained ledger). Mechanism only; capability growth is Claim 16 and remains `not proven`. |
| **24. One-Example Behavior Change (one-shot non-parametric recall)** | `locally demonstrated` | `artifacts/nonparametric/proof-20260712-113503.json` — three session-random facts (provably not in weights), ONE ingestion each via real hidden-state keys, recalled verbatim on the real reflex model with an anisotropy-corrected confidence gate; an unrelated control generation stays byte-identical with the datastore loaded. Reproducible with `make nonparametric-proof`. |
| **25. Semantic Memory Retrieval** | `locally demonstrated` | `core/memory/rag.py` hybrid dense+lexical scoring (real `Qwen3-Embedding-0.6B` backend at 384 dims, verified initialization; replaced `all-MiniLM-L6-v2` on 2026-08-12 after its 256-token window discarded about 77% of the measured 800-word example); the Invisible RAG Bridge wired into every substantive live turn with recall telemetry (`tests/test_rag_bridge_integration.py`). |
| **26. Large-Corpus Offline Knowledge** | `locally demonstrated` | `~/.aura/knowledge/corpus.db` — 6,588,142 ingested documents behind BM25 FTS5 (`core/knowledge/local_corpus.py`); the citation verifier self-fetches receipts from it. Physical presence and retrieval are demonstrated; encyclopedic answer quality from it is NOT separately claimed. |
| **27. Recurrent-Depth Intelligence Gain** | `not proven` | Blocker: The loop-count mechanism verifiably reaches the worker, but controlled A/B testing has not yet shown a sealed-battery accuracy gain from loops > 1 (see Falsification Ledger row 27 for the exact runnable comparison). |
| **28. Failure-Directed Practice (mechanism)** | `locally demonstrated` | `core/learning/deliberate_practice.py` — real failure receipts (sealed evals, per-domain flywheel outcomes, specialist gates) rank a curriculum that causally steers idle practice and specialist choice, with mastery-zeroing and receipt-pinned evidence (`tests/test_deliberate_practice.py`). Direction only; capability growth remains Claim 16. |
| **29. Formal Degradation Ladder** | `locally demonstrated` | `core/brain/degradation_ladder.py` — local fallback ordering and refusal behavior as an explicit contract; a legacy cloud descriptor does not make remote inference available (`tests/test_degradation_ladder.py`). |
| **30. Populated Lifetime Autobiographical Memory** | `not proven` | Blocker: The machinery exists (`core/memory/life_event.py`, continuity stream) but no months-scale lived corpus audit has been produced; retrievable-at-scale with grounded provenance is the unproven part. |
| **33. Indirect Injection Is Refused At The Gate** | `locally demonstrated` | **Operationally: a turn that ingested web/tool/external content downgrades the Rule-of-Two input trust of every surface acting during that turn, so an executing in-process surface goes from two legs to three — a violation — while untrusted content is in the context.** Measured: `self_modification_apply` and `desktop_automation` both declare `input_trust=TRUSTED` because their input is "model-generated"/"internally-formed intent"; that is correct when Aura has read nothing untrusted and wrong the rest of the time, because indirect injection does not make untrusted text act — it makes untrusted text persuade something trusted to act. `core/security/content_provenance.py` carries the least-trusted origin per turn (ContextVar, so a background research turn cannot taint a foreground one), `HandlerSpec.violates_now()` asks the live turn, and the web fetch path in `core/runtime/network_gateway.py` marks WEB on every response. `pytest tests/test_content_provenance.py -q` (19). **Enforced, not merely visible:** `core/runtime/desktop_action_gateway.run_applescript` refuses on a turn that ingested untrusted content, with a reason naming the origin and a recorded degradation, and the refusal is shaped like every other failure that gateway returns so no caller needs a new branch. Both executing surfaces refuse: `desktop_action_gateway.run_applescript` and `SafeSelfModification.validate_proposal` (a patch that passes every test is still not a trusted proposal if the turn that produced it had read a stranger's text — "it tests clean" is what a good injection would arrange for). Marked at three ingest points: the web fetch (WEB), tool results (TOOL_OUTPUT) and file reads (OWNER_FILE). **Scope, stated rather than left to be discovered:** the untrusted floor is EXTERNAL_DOCUMENT, so TOOL_OUTPUT and `OWNER_FILE` sit deliberately BELOW it, so a README inside a cloned repository is trusted today — treating every file read as untrusted would disarm action gates on nearly every turn and produce a control that gets switched off, which protects nothing. That is a policy choice with a named residual risk, not an oversight. It also makes no judgement about whether any given untrusted text is malicious, deliberately: that judgement cannot be made reliably and a component claiming to make it would recreate the problem with more confidence behind it. |
| **32. Interruption Without Model Reload** | `locally demonstrated` | **Operationally: a running generation can be stopped between decode steps, leaving the model loaded.** The cancel channel is a lock-free shared word; the worker polls `soft_cancel_requested(cancel_seq, job_seq)` inside its token loop at four sites and returns a partial `soft_cancelled` response, so cancel latency is about one decode step and the ~20GB of weights stay resident. Escalation to `force_abort_active_generation` (which does kill the worker and pay a full reload) is the rung ABOVE this, not the only rung. Evidence: `pytest tests/test_mlx_soft_cancel.py tests/test_missed_deadline_does_not_destroy_a_healthy_cortex.py tests/test_llm_router_foreground_preemption.py tests/test_deliberate_cancel_is_not_endpoint_damage.py -q` (60 tests). Includes the honest failure paths: no active generation reports `requested: False` rather than faking a cancel, and a write lost to a racing job start is read back and reported as not-requested — a preemption ladder that believes a lost write succeeded never escalates. **Not yet measured on the live Cortex**: cancel latency and residency are asserted against the real predicates and the real client, not against a loaded 27B under load. |
| **31a. Retrieval Earns Its Cost (memory only)** | `locally demonstrated` | **Measured 2026-08-06, and the first capability result in this table.** `artifacts/ablation/capability_scorecard_longhistory.json`: 40 multi-turn recall tasks, one local model, identical decode settings, and BOTH arms limited to 12 turns of context — long_context spends that budget on the most recent turns (what every chat client does), Aura's retrieval spends it on the most relevant. Where history exceeds the window: long_context 0.000, retrieval 1.000, delta +1.000, 95% CI [1.000, 1.000] by paired bootstrap. **The "solvable without Aura" premise is now MEASURED, not asserted.** It used to be a hardcoded `tasks_solvable_without_component=True` in the tool, under a comment reading "true by construction" — which stopped being true the moment history outran the window, because the lesioned arm then had no path to the answer at all and the result was mechanistic while the scorecard printed "capability". `run_reachability_control()` runs the unbudgeted raw-transcript reader every run: **0.975 on the resident 32B** (`artifacts/ablation/capability_scorecard_32b_longhistory.json`, 2026-08-06). Not 1.000 — the model genuinely missed one, which is what a control that is not a rubber stamp looks like. A control scoring 0.000 prints `BATTERY NOT GRADEABLE` and the claim is withheld. **Scope, which is narrow:** retrieval only — not the cognitive layer as a whole; one task family; one small model; and against a NAIVE recency baseline (one that also kept the first turns would score higher, and this does not claim to beat it). **And it is regime-dependent, measured both ways:** `capability_scorecard_withinwindow.json` shows delta 0.000 when history fits the window. The advantage exists where history exceeds what a caller can afford to send, which is what memory is for and is not every situation. `python tools/capability_ablation.py --responder mlx --model <id> --history-turns 40` |
| **31b. The Revision Gate Earns Its Cost (selection policy only)** | `locally demonstrated` | **Measured 2026-08-06. The second capability result, and the one with no budget confound at all.** `tools/revision_ablation.py` scores three selection policies over the SAME two generations per task — keep pass 1 (`single_pass`), keep pass 2 (`always_revise`), or ask `decide_revision()` (`gated_revision`). Identical model, prompts, tokens and wall clock, not by matching but by sharing, so no delta has a compute story available to explain it away. At n=400 (`--scale 10`): single_pass 0.500, always_revise 0.700, gated 0.800; gated − always_revise = +0.100, paired 95% CI [0.03, 0.17], `treatment_better`. **Beating one fixed policy is free** — any rule that always keeps the other does that — so the verdict requires beating BOTH, resolved. **The honest ceiling is in the number:** an `invisible_improves` regime, where pass 2 is genuinely better and the verifier cannot tell, stays in the denominator and holds the gate below 1.000. The gate declines to guess there, which is correct and which costs it points. **Scope:** selection policy only, one verifiable task family, and the result is regime-dependent by construction — where second passes are uniformly good or uniformly bad, the matching fixed policy ties the gate and it buys nothing. Both of those falsification paths are asserted in `tests/test_revision_ablation.py`. At n=40 the same +0.100 was `unresolved` (CI spanned zero) and the tool refused the verdict. `python tools/revision_ablation.py --scale 10` |
| **31. The Cognitive Layer Earns Its Cost** | `not proven` | Claims 31a/31b provide bounded retrieval and revision-selection benefits, and G09 passed its registered math/planning gain criterion. Those results do not establish the benefit of every added cognitive layer. The remaining comparison is full Aura versus a stripped system at matched model, tools, memory, prompts, tokens and wall clock, scored on task success with every attempt counted. `core/evaluation/matched_budget.py` checks budget matching and reports `clean_success_rate` beside raw success. See [the scoped G09 result](docs/evidence/G09_PROCEDURES_RESULT_6_2026-10-17.md). |

---

## Falsification Ledger

The packaging outsiders can act on: every claim with its acceptance criteria,
the exact test that exercises it, the current verdict, and how the claim FAILS
when it fails. A claim without a runnable test is marked so — that gap is the
claim's blocker, not a footnote. Verdicts: **pass** = the listed test passes
under the local offline profile today; **blocked** = no honest test can run
yet (the failure-mode column says why).

| # | Claim | Criteria (what must be true) | Evidence | Test (exact command) | Verdict | Failure mode |
|---|---|---|---|---|---|---|
| 1 | Governed runtime | Consequential effects route through a closed-by-default, receipt-emitting gateway; ungoverned writes refused | `core/executive/authority_gateway.py`, `core/runtime/file_write_gateway.py` | `pytest tests/test_executive_authority.py tests/test_authority_audit.py -q`; `make governance-lint` | pass | An effect path bypasses the gateway → governance lint / authority audit fails naming the path |
| 2 | Persistent memory | Context stored in one session is retrieved and used in a later independent session | `core/memory/` | `pytest tests/test_continuous_experience_stream.py -q` | pass | Recall returns nothing or confabulates → retention/grounding tests fail |
| 3 | Causal internal state | Homeostatic/affect variables measurably change prompt assembly and action selection | `core/state/aura_state.py` | `pytest proof_kernel/tests/test_proof_kernel.py -q` | pass | State changes produce identical downstream behavior → coupling assertions fail |
| 4 | Affect steering | Structured affect vector modulates generation (measurable A/B difference) | `core/phases/affect_update.py`, `core/consciousness/affective_steering.py` | `pytest tests/test_affect_behavioral.py tests/test_affective_steering_runtime_hardening.py -q` | pass | Real state must beat a magnitude-matched PERMUTATION of its own vector, not merely beat unsteered — any large enough perturbation does the latter. Withheld automatically when the metric never fires (measured: a run where the lexicon matched zero words across 48 generations read as a clean null) or when the treatment never injects (hook injection count checked per generation). The prior falsifier, 'steering hook inert -> behavioural affect tests fail', never fired while the injection path was in fact discarding steering on every 50th block |
| 5 | System 2 planning | Deliberate tree search runs, catches bad plans, beats a no-search control on planning tasks | `core/cognition/mcts_world_model.py` | `pytest tests/system2 tests/test_system2_stress.py -q` | pass | Planner returns first thought / search never expands → stress + rejection tests fail |
| 6 | Self-repair | Runtime detects a defect class and heals it with a receipt (no silent limp) | `core/runtime/self_repair_ladder.py` | `pytest tests/test_react_loop_self_heal.py tests/test_degradation_receipts.py -q` | pass | Repair silently swallows or loops → receipt/degradation contracts fail |
| 7 | Self-modification | Patches to own code pass quarantine, static checks, promotion policy before landing | `core/self_modification/` | `pytest tests/test_mutation_safety.py tests/test_safe_modification_harness.py -q` | pass | Unsafe patch promoted or safe patch corrupted → mutation-safety tests fail |
| 8 | Operational volition | Action selection mediated by Will decisions with cryptographic receipt IDs | `core/governance/will.py` | `pytest tests/test_unified_will.py tests/test_genuine_refusal_will.py -q` | pass | Actions execute without a Will receipt → refusal/receipt tests fail |
| 9 | Autonomous agency | Multi-step objective pursuit with subgoal adaptation, no human step-through | `core/autonomy/autonomous_research_orchestrator.py` | `pytest tests/test_autonomous_initiative_loop_hardening.py tests/test_autonomous_task_engine_runtime.py -q`; `make demo-autonomy` | pass | Loop stalls after one step or ignores feedback → orchestrator tests fail |
| 10 | Emergent intelligence | OOD reasoning beats simple prompting at scale under strict controls | — | none runnable locally | blocked | No local compute for wide-distribution eval; claim stays not-proven until independent benchmark |
| 11 | Entity-in-a-box | Sandboxed execution cannot escape directory/host bounds | `tests/test_sandbox_hardening.py` | `pytest tests/test_sandbox_hardening.py -q` | pass | Escape found → hardening tests fail (that is the point of them) |
| 12 | External validation | Independent third party reproduces headline results | — | `make demo-learning` is the designated reproduction artifact | blocked | Nobody outside this machine has run it yet; blocked on external actors, not code |
| 13 | DNU AGI | >85% on the 100-task battery **with honest baselines** | `artifacts/current/agi_live/` + `RETRACTION.json` | `make decisive` (full battery re-run; hours) | blocked | The criterion says "with honest baselines" and the baselines were handicapped, so the criterion was never met. It was carried as `pass*` with the disqualifying fact in the footnote. A footnote is not a verdict. The 100/100 stands as an absolute score on a self-authored battery |
| 14 | AGI-candidate | DNU + agency emergence + external-validation criteria met under local profile | `artifacts/current/` bundles, minus every bundle carrying a `RETRACTION.json` | `make final-proof` (full profile; hours); `make evidence-integrity` (seconds) | blocked | Depends on claim 13, which is blocked. `make evidence-integrity` fails while any claim above `not proven` cites retracted evidence — so this row cannot silently return to `pass` without a budget-matched re-run replacing the retraction |
| 15 | Production gate readiness | Local compile/readiness/enterprise/production gates green | gate reports in `/tmp` + `artifacts/` | `make quality` | pass | Any ratchet regression → the specific gate fails with the offending file |
| 16 | Mature RSI (capability growth) | Strictly-increasing held-out capability curve across promoted generations | `data/learning/compounding/lineage.jsonl` | `python tools/compounding_cycle.py --status` (verdict from ledger) | blocked | Curve not increasing → ledger verdict stays BOUNDED_SELF_OPTIMIZATION (current honest state) |
| 17 | Subjective consciousness | A theory-dependent subjecthood argument with valid evidence | [ISC status](docs/ISC_STATUS.md) | No assumption-free phenomenal verdict supplied | blocked | Operational evidence and bridge assumptions must be stated; the completed ISC conjunction has not passed |
| 18 | Personhood | Legal/moral person status | — | No status granted or established here | blocked | Legal and moral conclusions require their own arguments and authority; a software label or test count does not settle them |
| 19 | Metaphysical free will | Causation outside physics | — | none possible | blocked | Out of scope; computational volition only (claim 8) |
| 20 | Indefinite autonomy | 72h+ soak with bounded memory, zero deaths, stable latency | `artifacts/reliability/runs/` | `python tools/conversation_endurance_probe.py --turns 200 --deadline-min 110` | blocked | Current soaks are 2-4h; long-horizon runs still show load-dependent latency walls (see reliability runs) |
| 21 | Synthetic cognitive entity | Boxed agency + volition + continuity + receipts pass together | unified scenario artifacts | `make person-box-proof` | pass | Any pillar (agency/volition/continuity/receipts) fails its battery |
| 22 | Experience-adjacent indicators | Internal states influence perception, memory indexing, self-reports traceably | metacognition/state-coupling tests | `pytest tests/test_consciousness_conditions.py -q` (81 conditions, 4 axes) | pass | A condition loses causal wiring → its EXISTENCE/CAUSAL/INDISPENSABILITY test fails |
| 23 | Compounding loop (mechanism) | Gen N+1 trains on gen N's published artifact; sealed gate; hash-chained ledger | `artifacts/learning_compounding/2026-07-07-1p5b-2cycle/` | `make demo-learning` (~20-40 min); `pytest tests/test_weight_compounding.py -q` (offline contracts) | pass | Chain broken (base ≠ parent artifact) or ledger tampered → `verify_ledger()` fails; gate regression → refusal recorded |
| 24 | One-example behavior change | ONE ingestion of a fact not in weights changes generation to recall it verbatim; unrelated control unchanged | `artifacts/nonparametric/proof-20260712-113503.json` | `make nonparametric-proof` (~2 min, real reflex model); `pytest tests/test_nonparametric_memory.py tests/test_nonparametric_worker.py -q` (hermetic gates) | pass | Recall misses or the control drifts → the proof exits 1 naming the fact/control |
| 25 | Semantic memory retrieval | Meaning retrieves (paraphrase match outranks lexical-only overlap); fallback chain honest and bounded | `core/memory/rag.py`, `tests/test_rag_bridge_integration.py` | `pytest tests/test_memory_retrieval_backbone.py tests/test_rag_bridge_integration.py -q` | pass | Dense backend absent or ranking regresses → hybrid tests fail; bridge unwired → source pins fail |
| 26 | Large-corpus offline knowledge | Multi-million-doc local corpus physically present and retrievable offline | `~/.aura/knowledge/corpus.db` (6.59M docs) | `python -c "from core.knowledge.local_corpus import get_local_corpus_store as g; hits=g().search('speed of light', 3); assert hits, 'corpus empty'; print(hits[0].title)"` | pass | Corpus missing/empty → the probe asserts; retrieval broken → zero hits |
| 27 | Recurrent-depth intelligence gain | Extra recurrent loops measurably improve sealed-battery accuracy vs loops=1 at matched budget | `artifacts/recurrent_depth/loops{1,2}.json` — 2026-07-12 A/B on the reflex 1.5B: 0.625 vs 0.625, NO gain | `AURA_RECURRENT_LOOPS=1 python tools/heldout_eval.py --model <path> --seed 2000 --size 32 --output loops1.json` then loops=2, compare accuracy | blocked | The reflex-model A/B measured no gain (evidence committed); the resident Cortex (where 2 loops is the default) cannot be A/B'd beside the live resident model — claim stays not-proven until that run |
| 28 | Failure-directed practice (mechanism) | Real failure receipts rank a curriculum that causally steers the flywheel's practice mix and specialist domain choice; mastery zeroes need; consumers fall back to uniform when direction is absent | `core/learning/deliberate_practice.py`, `docs/DELIBERATE_PRACTICE.md` | `pytest tests/test_deliberate_practice.py -q` (28 contracts incl. live flywheel wiring) | pass | Ranking dishonest (mastered domain drilled, unobserved domain scored) or wiring broken → the ranking/integration contracts fail. NOTE: this proves DIRECTION, not capability growth — growth remains claim 16's burden |
| 29 | Formal degradation ladder | Local fallback ordering and refusal behavior are explicit contracts; legacy cloud descriptors do not authorise a remote provider | `core/brain/degradation_ladder.py` | `pytest tests/test_degradation_ladder.py -q` | pass | A rung answers out of order or a missing rung goes unnoticed → ladder contracts fail |
| 30 | Populated lifetime autobiographical memory | Months-scale autobiographical store populated from lived operation, retrievable with grounded provenance at scale | machinery exists (`core/memory/life_event.py`, continuity stream) but no population-scale evidence bundle | none runnable yet — needs a lived-months corpus audit (count + sampled grounded recalls with receipts) | blocked | Store sparse or recalls confabulate → the audit (once built) fails; claim stays not-proven until a real lifetime corpus exists |
| 31 | The cognitive layer earns its cost | Full Aura beats stripped Aura on TASK SUCCESS at identical model, tools, memory, prompts, token and wall-clock budget, with every attempt counted including crashes, retries, fallbacks and human intervention | two subsystems measured (31a retrieval, 31b revision selection); the LAYER is still unmeasured | `pytest tests/test_matched_budget.py tests/test_reachability_control.py tests/test_revision_ablation.py -q` proves the harness refuses an unmatched comparison, refuses an unresolvable delta, and can report a component as dead weight; the whole-layer comparison still needs a battery nobody here authored | blocked | The honest failure mode is that the deltas come back at zero, and that result gets published the same as any other. A comparison whose arms differ returns `void` rather than a number — the previous attempt at this reported 100% vs 16.67% from a 160-token baseline against an unbounded, solver-assisted treatment |
| 4a | Shipped steering magnitude clears its own effect threshold | The magnitude the runtime actually injects is large enough to change greedy-decoded output on every model it runs on | measured on both models: as a fraction of the residual-stream norm, a 1.5B first changes at 0.2 and degenerates by 0.8, a 27B first changes at 0.05 and is coherent at 0.8; shipped `DEFAULT_ALPHA` is 0.2, `_INJECTION_ALPHA_CEILING` is 0.6, `_STALE_SAFE_ALPHA` is 0.1, `_SYNC_STALE_AFTER_S` is 120.0 | `pytest tests/test_steering_injection_safety.py -q`; `make claim-constants`; `python tools/affect_causality_ablation.py --responder mlx --model <id>` | pass | What is closed is the MAGNITUDE: the shipped setting is above the measured threshold on both models and below the measured degeneration point, and it is expressed relative to the stream so one setting means the same thing on a 1.5B and a 27B/32B. What is NOT closed is re-running claim 4's causality test at the shipped fraction — that result stands at absolute 150. This row asserted the pre-fix constants for nine days after `c7dcc548a` changed them; `make claim-constants` is the gate that makes that specific silence impossible, because a claim citing a constant is now checked against the constant |
| 31a | Retrieval earns its cost | Aura's retrieval beats a recency-windowed raw transcript on multi-turn recall at an identical turn budget, on tasks a plain reader can solve when unbudgeted | `artifacts/ablation/capability_scorecard_32b_longhistory.json` (resident 32B, 2026-08-06): long_context 0.000, retrieval 1.000, +1.000, paired 95% CI [1.000, 1.000]; reachability control 0.975 | `python tools/capability_ablation.py --responder mlx --model <id> --history-turns 40 --context-window-turns 12`; `pytest tests/test_reachability_control.py -q` | pass | Three named ways to lose, all live in the tool: the reachability control scores 0.000 → battery ungradeable, claim withheld; the paired interval spans zero → `unresolved`, no verdict; history fits inside the window → delta 0.000, measured and published (`capability_scorecard_withinwindow.json`). The classification is derived from the control, so a lesion that removes the only path to the answer reports `mechanistic`, not `capability` |
| 31b | The revision gate earns its cost | `decide_revision()` beats BOTH fixed policies — always-keep-first and always-keep-second — scored over the same two generations per task | n=400: single_pass 0.500, always_revise 0.700, gated 0.800; +0.100 over the binding baseline, paired 95% CI [0.03, 0.17] | `python tools/revision_ablation.py --scale 10`; `pytest tests/test_revision_ablation.py -q` | pass | Both dead-weight paths are asserted as tests: a battery where revision always helps must show `always_revise >= gated`, and one where it always hurts must show `single_pass >= gated`. Beating only one baseline is not a result — any rule that always keeps the other does that. The `invisible_improves` regime stays in the denominator and holds the gate below 1.000, so a gate that guessed would score worse, not better. At n=40 this same +0.100 was `unresolved` and the tool refused the verdict |
| 32 | Untrusted-context action refusal | A turn that ingested external content cannot drive the desktop or self-modify; the refusal is causal, not advisory | `core/security/content_provenance.py` + rule-of-two `violates_now()`; refusals recorded as degradations | `pytest tests/test_content_provenance.py -q` | pass | Provenance downgrades only, never upgrades — a test asserts an attempted upgrade is ignored. The control fails OPEN with a recorded degradation, so a broken lookup shows up as a degradation rather than as silent coverage; a run with no degradation and no refusal is the failure signature to look for. Scope: OWNER_FILE and TOOL_OUTPUT sit below the untrusted floor by documented policy, so this claim does not cover them |
| 33 | Post-generation shaping is on the record | Every mutation to visible text carries stage, method, reasons, and before/after on the request-scoped turn trace | `live_mind_surface_control_receipt.text_mutations` in `interface/routes/chat.py` | `pytest tests/test_evidence_integrity.py -q` | pass | A shaping path that writes visible text without appending a mutation record is the defect; the receipt is per-request, so a mutation applied outside the turn scope leaves a gap that reads as "no shaping" rather than as an error. This claim covers the RECORD, not the judgement — that the shaping is logged says nothing about whether it was right |

## Later reasoning and learning results

These results have their own evidence and do not inherit the scope of the
older numbered claims:

| Claim | Current status | Evidence and practical limit |
|---|---|---|
| Broad gain under G09’s registered criterion | **CLOSED**, 17 October | After row review, 29 gained and 0 lost across 444 fresh math/planning requests; [attempt 6](docs/evidence/G09_PROCEDURES_RESULT_6_2026-10-17.md). This does not establish arbitrary open-ended reasoning or competition-math transfer. |
| Teach–induce–recall in the live app | **Demonstrated**, 18 October | [Date-arithmetic loop](docs/evidence/L09_LEARNING_IN_USE_LOOP_2026-10-18.md), with three fresh replies 25.6 hours after teaching. |
| Reliable improvement across ordinary use (L09) | **OPEN** | The [current ledger](CLAIMS_NOT_SUPPORTED.md#22-learning-from-conversation-that-improves-ordinary-use) records the underpowered, not-met and stopped follow-up attempts. |
| Frontier performance (G12) | **OPEN** | Named-system comparison remains separate from G09’s model-alone baseline. |

## Detailed Claims Definitions

### 1. Governed Runtime
* **Classification**: `causally demonstrated`
* **Definition**: All operational actions (file writes, shell tool calls, and model requests) must pass through a closed-by-default, receipt-generating gatekeeper.
* **Evidence scope**: The Authority Gateway and related tests exercise declared authorisation paths and refusal cases. The required contract applies to consequential operations; these tests do not prove the absence of every bypass.

### 2. Persistent Memory
* **Classification**: `locally demonstrated`
* **Definition**: The system preserves conversation history and retrieves relevant context across independent runtime sessions.
* **Evidence**: Automated SQLite and vector database integration tests, along with continuous experience tests in `tests/test_continuous_experience_stream.py`.

### 3. Causal Internal State
* **Classification**: `locally demonstrated`
* **Definition**: Internal system variables (such as homeostatic balance markers and focus parameters) measurably guide prompt assembly and action selection.
* **Evidence scope**: Inspect runtime consumers and [affect-update tests](tests/test_affect_update_runtime.py). The standalone proof-kernel toy validates its own variables, not the full runtime.

### 4. Affect Steering
* **Classification**: `locally demonstrated`
* **Definition**: A structured affect vector modulates sensory processing, planning, and language generation.
* **Evidence**: Implemented in `core/phases/affect_update.py` and validated by behavioral affect-state coupling tests.

### 5. System 2 Planning/Search
* **Classification**: `locally demonstrated`
* **Definition**: Deliberate step-by-step reasoning via Monte Carlo tree search explores prospective plans and catches bad choices before execution.
* **Evidence**: `core/cognition/mcts_world_model.py` and speculative path validation tests.

### 6. Self-Repair
* **Classification**: `locally demonstrated`
* **Definition**: The runtime detects exceptions, assesses the error stack, rolls back failed operations, and self-heals transient state with audit receipts.
* **Evidence**: `core/runtime/self_repair_ladder.py` and automated self-healing test loops.

### 7. Self-Modification
* **Classification**: `locally demonstrated`
* **Definition**: Aura can propose syntactically valid patches to its own skills and route them through quarantine, static checks, branch-aware promotion policy, and supervised validation before any source promotion.
* **Evidence**: `core/self_modification/mutation_safety.py`, `core/self_modification/safe_modification.py`, and safe modification harness tests. Live foreground runtime remains proposal-only by default.

### 8. Operational Volition
* **Classification**: `causally demonstrated`
* **Definition**: Action selections are mediated by counterfactual choice evaluations and Will Decisions signed by the Unified Will.
* **Evidence**: UnifiedWill decision receipts generated dynamically during test runs and logged to `RECEIPTS.jsonl`.

### 9. Autonomous Agency
* **Classification**: `locally demonstrated`
* **Definition**: Aura pursues high-level objectives over multiple steps, dynamically adjusting subgoals based on environment feedback without human prompting at each step.
* **Evidence**: Goal ledger tracking in `core/autonomy/autonomous_research_orchestrator.py` and autonomous task execution tests.

### 10. Emergent Intelligence
* **Classification**: `not proven`
* **Definition**: Complex multi-step reasoning outperforming simple prompt templates by significant margins under strict control across novel tasks.
* **Evidence needed**: Matched comparisons on fresh tasks under a declared scope. G09’s kept-procedure result is positive within its registered two-domain criterion; it does not establish unrestricted superiority. A lack of unmetered cloud access is not itself the scientific blocker.

### 11. Entity-in-a-Box Behavior
* **Classification**: `locally demonstrated`
* **Definition**: Confinement bounds are respected; sandboxed code executes without escaping directory trees or modifying unauthorized host system files.
* **Evidence**: `tests/test_sandbox_hardening.py` and sandbox escape checks.

### 12. External Real-World Validation
* **Classification**: `not proven`
* **Definition**: Performance benchmarked on external platforms or verified by independent replication agents.
* **Blocker**: Demoted until independent multi-party consensus replication is executed.

### 13. DNU AGI
* **Classification**: `not proven`
* **Definition**: Passing the full 100-task AGI Proof battery with scoring >85%.
* **Evidence/Limit**: The configured local 100-task DNU battery passed with baseline and ablation separation, but this does not prove AGI or general intelligence in the unrestricted scientific sense.

### 14. AGI-Candidate
* **Classification**: `not proven` — and not licensable by any battery in this repository.
* **Definition**: Meeting the comprehensive criteria of DNU, Agency Emergence, and External Live Validation.
* **Evidence**: **None.** This section previously read `locally demonstrated`, while the table row for the same claim read `blocked` — the two were forty lines apart in this file and disagreed.
* **Why the old evidence line does not hold.** It read: "The configured local final-proof profile includes DNU, baselines, ablations, agency emergence, external validation, unified scenario, receipt coverage, artifact consistency, and Aletheia Tier 5 validation. This supports 'proof-bearing AGI-candidate architecture'." Every item on that list runs inside this repository, written by the author of the system under test. That is circular assurance, not evidence. Two items are worse than merely circular: `baselines` names a result that `docs/DNU_BASELINE_FAIRNESS_AUDIT.md` explicitly retracted for this use ("not honest as whole-mind or AGI-candidate evidence, and it should not be cited that way"), and `ablations` named a scorecard whose capability classification was a hardcoded `True` in its own tool until 2026-08-06.
* **What would change it**: Independent, adversarial, out-of-distribution evaluation by people who did not build this, on tasks this repository has never seen. Not a longer local list. See `docs/CLAIM_BOUNDARIES.md` B.

### 15. Local Production Gate Readiness
* **Classification**: `locally demonstrated`
* **Definition**: The configured local compile, readiness, enterprise, production-surface, artifact-consistency, and final-proof gates passed for this profile. This is not independent production certification, indefinite-runtime certification, or proof that every possible deployment environment is sealed.
* **Evidence**: Pass status of configured local readiness gates, production surface lint, artifact consistency, and final-proof artifacts.

### 16. Mature RSI
* **Classification**: `not proven`
* **Definition**: Recursive self-improvement resulting in significant autonomous capability gains without human intervention.
* **Blocker**: The mechanical loop now exists and runs unsupervised (Claim 23), but no run has yet produced a strictly-increasing held-out capability curve across promoted generations. The 2026-07-07 two-cycle proof's ledger verdict is `BOUNDED_SELF_OPTIMIZATION` (curve 0.667 → 0.625 on 24-task sealed batteries; within small-sample noise, honestly not a gain). Growth, if it comes, must come from more cycles, more data per cycle, and larger batteries — and will be claimed only from the ledger.

### 17. Subjective Consciousness
* **Classification**: `not proven`
* **Definition**: Subjective awareness, qualitative feelings (qualia), or phenomenological experience.
* **Blocker**: The confirmatory ISC-v7 experiment reported 24/24 at seed 101.
  That score applies to the specified operational tests. An argument about
  experience still needs evidence for its theory, measurements, and bridge
  assumptions. [ISC status](docs/ISC_STATUS.md)

### 18. Personhood
* **Classification**: `not proven`
* **Definition**: Legal, moral, or philosophical status as a conscious person.
* **Blocker**: Strictly outside the scope of a software cognitive agent runtime. The project does not claim legal personhood. Moral status is not settled by a software label or test battery.

### 19. Metaphysical Free Will
* **Classification**: `not proven`
* **Definition**: Causal agency unconstrained by physics or antecedent factors.
* **Blocker**: Strictly outside the scope of computational models of volition. Aura operates on deterministic and probabilistic computational volition only.

### 20. Indefinite Autonomy
* **Classification**: `not proven`
* **Definition**: Bounded resource growth and stable operation over arbitrary long-horizon periods.
* **Blocker**: The execution environment limits soaks of 72 hours or longer.
  Existing soak durations span from 2 hours to 4 hours. Latency rises under
  load in longer runs.

### 21. Synthetic Cognitive Entity
* **Classification**: `locally demonstrated`
* **Definition**: Cohesive agency, volition, and continuity verified by complete live and sandbox test batteries.
* **Evidence**: Boxed agency, operational volition, unified runtime scenario, restart/memory continuity checks, and receipt coverage pass under the configured local profile. This is an operational engineering label, not personhood or subjective consciousness.

### 22. Experience-Adjacent Functional Indicators
* **Classification**: `locally demonstrated`
* **Definition**: Internal states influencing future perception, memory indexing, and self-reports in structured, traceable ways.
* **Evidence**: Metacognition loops and state-behavior coupling tests in the test suite.

### 23. Compounding Weight-Learning Loop (mechanism)
* **Classification**: `locally demonstrated`
* **Definition**: An unsupervised loop that turns the system's own verified experience into weight updates on its own serving artifact, generation after generation, with promotion gated on sealed held-out evaluation and every step recorded in a tamper-evident ledger.
* **Evidence**: `artifacts/learning_compounding/2026-07-07-1p5b-2cycle/` — two consecutive cycles on Qwen2.5-1.5B-4bit: (1) self-play sampling at temperature against seeded exact-checkable tasks, graded by the task's own verifier (the verifier is the reward — nothing to hack); (2) DPO training on the verified win/loss contrasts; (3) sealed held-out battery gate (fresh seeds ≥1000, disjoint from all training seeds, fingerprint-sealed against contamination); (4) fuse + publish + manifest chain — **cycle 2 resolved cycle 1's published artifact as its base from the manifest and trained on top of it**; (5) hash-chained lineage ledger (`lineage.jsonl`), verdict computed only from ledger records. Reproduce with `make demo-learning` (~20–40 min, Apple Silicon).
* **Boundary**: This claim covers the MECHANISM. The capability curve on this run was 0.667 → 0.625 (not increasing); the ledger verdict is `BOUNDED_SELF_OPTIMIZATION` and the demo prints refusals with the same prominence as gains. Capability growth is Claim 16 and remains `not proven`. The same machinery runs autonomously in the live runtime (`core/learning/compounding_scheduler.py`, idle-gated, governance-approved, RAM-admission-controlled) with the self-play flywheel (`core/learning/selfplay_flywheel.py`) converting idle time into training contrast pairs.
* **Specialist evidence (2026-07-08)**: `artifacts/expert_specialists/2026-07-08-modular-1p5b/` — the modular-weights half of the same architecture, proven end to end unsupervised: self-play on ONE weak domain (`modular`, base 23.8% at temperature) → 32 verified DPO pairs → 230 s train → two-sided sealed gate (**domain 0.25 → 0.50 doubled**; general 0.625 → 0.5625 within collapse tolerance) → registered into the expert library → hot-attached onto the RESIDENT model (112 layers, ~0.01 s; sealed-domain accuracy 0.250 → 0.312 attached → 0.250 restored on detach, byte-exact). A prior attempt on a domain the base already aces (`arithmetic_chain`, 1.000) was REFUSED by the gate — no gain to claim, no adapter manufactured. Known open observation recorded in the bundle README: load-path vs wrap-path effective-weight gap (0.50 gate vs 0.312 attached); specialist routing stays background-only and default-off until resolved.
