# Aura Architecture

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](docs/PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](docs/VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](docs/DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](docs/DOCUMENTATION_INDEX.md) · [Glossary](docs/GLOSSARY.md) · [Worked formulas](docs/FORMULAS.md)
<!-- reader-navigation:end -->

When you ask Aura to open a file, one part interprets the request, another
checks permission, and the tool reports what it observed. This reference
shows where work passes between those parts and where each decision is made.
It includes the algorithms, interfaces, and source files.
[Walk through a message](HOW_IT_WORKS.md) · [Install and start](README.md#quick-start)

The spec records the design as it evolved. Sections 1–17 cover the foundations
through July 2026. Later sections cover physical reach, Recursive Latent
Cortex, and the October work on knowledge and procedures. For generated views
of the source, see the [architecture map](docs/ARCHITECTURE_MAP.md), the
[runtime contract](docs/RUNTIME_CONTRACT.md), and the
[failure-mode registry](docs/FMEA.md). Regenerate these from their source
commands when the code changes.

The algorithms here describe software mechanisms. Use the
[behavioral proof standard](docs/BEHAVIORAL_PROOF_STANDARD.md) to evaluate
autonomy or behavior claims, and [ISC status](docs/ISC_STATUS.md) for the
separate subjecthood experiment and its scope.

## Table of Contents

0. [The Unified Will: decision authority](#0-the-unified-will-decision-authority)
   - [Initiatives](#01-initiative-synthesizer-one-origin-for-all-impulses) · [World state](#02-world-state-live-perceptual-feed) · [Drives](#03-drive-cross-coupling)
   - [Action simulation](#04-counterfactual-action-simulation) · [Goals at boot](#05-goal-resumption-at-boot) · [Proof surface](#06-proof-surface) · [Overt action loop](#07-overt-action-loop)
1. [System model](#1-system-model)
2. [The tick: the pipeline that produces one committed state](#2-the-tick)
3. [Bounded integration models inspired by IIT](#3-bounded-integration-models-inspired-by-iit)
4. [Affective modulation pipeline](#4-affective-modulation)
5. [Activation steering (CAA)](#5-activation-steering)
6. [Persistent emotional network](#6-persistent-emotional-network)
7. [STDP online learning](#7-stdp-online-learning)
8. [Memory architecture](#8-memory-architecture)
9. [The consciousness stack](#9-the-consciousness-stack)
10. [Personality persistence and anti-drift](#10-personality-persistence-and-anti-drift)
11. [Quantization and emergence](#11-quantization-and-emergence)
12. [Limitations and mitigations](#12-limitations-and-mitigations)
13. [Open research program](#13-open-research-program)
14. [Null hypothesis defeat: empirical evidence](#14-null-hypothesis-defeat)
15. [The reasoning, self-model, and resilience layer (June–July 2026)](#15-the-reasoning-self-model-and-resilience-layer)
16. [The triad fusions: kernel-checked proof, economic knowledge, declared runtime](#16-the-triad-fusions)
17. [The engineering spine: ten adoptions](#17-the-engineering-spine-ten-adoptions)
18. [The reality boundary: physical claims, self-knowledge, and untrusted code](#18-the-reality-boundary)
19. [Recursive Latent Cortex](#19-recursive-latent-cortex)
20. [Knowledge, kept procedures, and learning in use](#20-knowledge-kept-procedures-and-learning-in-use)
21. [Request interpretation and durable work](#21-request-interpretation-and-durable-work)
22. [Program building and board-game learning](#22-program-building-and-board-game-learning)
23. [Foreground scheduling and local resource limits](#23-foreground-scheduling-and-local-resource-limits)
24. [Autonomy, source repair, and feedback](#24-autonomy-source-repair-and-feedback)

---

## 0. The Unified Will: decision authority

**File**: `core/governance/will.py`

Every major action in Aura must be approved by `UnifiedWill.decide()`. This provides a single source of decision authority.

### Why it's centralized

Previously, six different systems tried to authorize actions, making it impossible to prove an action was approved. Centralizing this fixes the proof problem.

### Architecture

The Will gathers input from existing systems:

```
              User Input / Internal Impulse
                         |
                    UnifiedWill.decide()
                    /    |    |    \
         Identity  Affect  Substrate  Memory
         (CanonicalSelf) (VAD) (Field+Soma+Chem)  (Episodic)
                    \    |    |    /
                   WillDecision
                   (PROCEED / CONSTRAIN / DEFER / REFUSE)
                         |
              Action Execution (if approved)
```

### The five advisory inputs

1. **Identity alignment.** Prevents actions that contradict Aura's identity.
2. **Affect valence.** Negative emotions can delay exploration.
3. **Substrate state.** Low system coherence or high avoidance blocks non-essential actions.
4. **Memory relevance.** Checks if memory has relevant context.
5. **Priority / domain.** Low-priority tasks are delayed. User responses are prioritized.

### Provability

Each decision has a unique `receipt_id`. You can track any action using `will.verify_receipt(receipt_id)`.

### Wiring surfaces

Important actions require this Will approval. Code files like `core/runtime/will_transaction.py` ensure blocks are authorized before running.

### Freedom within constraints

The Will can choose to proceed, delay, or refuse actions based on identity rules and past experiences.

## 0.1 Initiative Synthesizer: one origin for all impulses

**File**: `core/initiative_synthesis.py`

Previously, many systems generated action impulses independently. The InitiativeSynthesizer now funnels them all into one place:

```
AgencyCore    ──┐
VolitionEngine──┤
DriveEngine   ──┤
GoalEngine    ──┼──→ InitiativeSynthesizer ──→ InitiativeArbiter ──→ UnifiedWill ──→ Execution
Sensors       ──┤         (collect, dedup,         (score on 8         (authorize)
Commitments   ──┤          merge, rank)             dimensions)
WorldState    ──┘
```

## 0.2 World State: live perceptual feed

**File**: `core/world_state.py`

Tracks live events:
- **User activity**: Idle time, message counts, mood.
- **System telemetry**: CPU, RAM, battery.
- **Environment**: Time, session length.
- **Salient event queue**: Important recent changes.
- **Standing beliefs**: Temporary facts (e.g., "user is frustrated").

## 0.3 Drive cross-coupling

**File**: `core/drive_engine.py`

Manages energy, curiosity, social, competence, and uptime value. They interact:
- **Low energy** → Prefers cheap actions.
- **Low curiosity** → Seeks new info.
- **Low social** → Seeks connection.
- **Low competence** → Seeks achievement.

## 0.4 Counterfactual action simulation

**File**: `core/simulation/internal_simulator.py`

Predicts outcomes before acting based on emotion, energy cost, stress risk, identity match, and active promises.

## 0.5 Goal resumption at boot

Aura resumes paused goals automatically after a restart. Default goals include self-maintenance and sensor checking so it always has tasks.

## 0.6 Proof surface

**Endpoint**: `GET /api/inner-state`

Returns internal data like recent decisions, emotions, goals, and system state to show how decisions are made.

## 0.7 Overt action loop

**File**: `core/runtime/overt_action_loop.py`

Aura performs real external tasks (like file operations) step-by-step, logging receipts and progress.

---

## 1. System model

Aura works in discrete "ticks". A tick reads data, processes it, and saves a new state version.

```
tick(objective) → lock → [phase₁ → phase₂ → ... → phaseₙ] → commit → unlock
```

**What is atomic, exactly.** The committed AuraState version is. Nothing larger is. The phrase "atomic unit of
cognition", used here before, invites a reader to expect transaction semantics the runtime does not provide:

| | |
|---|---|
| Atomic | The AuraState version. A commit is admitted whole or not at all: constitutional admission runs first, the version guard rejects a stale write, and one owner-side transaction publishes the new version. |
| **Not** atomic | The tick. A failing phase does not roll back the phases before it: the pipeline logs the failure and goes on, so phases 1 and 2 reach the commit even when phase 3 fails. |
| **Not** covered at all | Effects outside the state object: tool runs, files, queued tasks, memory stores, logs, anything a skill did. Those already happened, and have no undo. |

So the guarantee is that `commit(Sᵥ → Sᵥ₊₁)` is all or nothing, not "the tick is a transaction". A tick is a pipeline
that produces one candidate state, and the candidate is admitted whole.

Two loops run:
- **Foreground**: Quick user responses.
- **Background**: Slow monitoring and reflection.

### RobustOrchestrator: composition and concurrency

`RobustOrchestrator` (`core/orchestrator/main.py`) coordinates everything using 15 separate modules for tasks like booting, state management, and running tools. 

#### Synchronization locks
It uses locks to prevent conflicts during state updates, memory saving, and background tasks. The watchdog detects selected stalled conditions. Its thresholds do not impose
a universal upper bound on a freeze or guarantee recovery.

### Invariants
1. A state version is saved completely or not at all. A tick is not: see "What is atomic, exactly" above.
2. System prompts must not exceed 5000 tokens.
3. Memory saving failures don't stop the system from responding.
4. Raw numbers aren't shown in user chats.

### Inference pipeline
Uses a flexible routing system for AI models (`IntelligentLLMRouter`):
```
User Message → Orchestrator → LLM Router
  → PRIMARY: Local powerful model.
  │   ↓ (failure)
  → SECONDARY: API or deep solver.
  │   ↓ (failure)
  → TERTIARY: Fast fallback.
  │   ↓ (failure)
  → EMERGENCY: Simple static response.
```

---

## 2. The tick

### Phase pipeline

There are 29 phases (`core/runtime/pipeline_blueprint.py`). User actions only use 11 phases to respond quickly:

| # | Phase | Purpose |
|---|-------|---------|
| 1 | ProprioceptiveLoop | Check system health |
| 2 | SocialContextPhase | Identify user |
| 3 | SensoryIngestion | Take in audio/video data |
| 4 | MemoryRetrieval | Recall memories |
| 5 | AffectUpdate | Update emotions |
| 6 | MotivationPhase | Update drives |
| 7 | ExecutiveClosure | Predict and set goals |
| 8 | ConversationalDynamics | Track chat topics |
| 9 | CognitiveRouting | Classify the task type |
| 10 | UnityBinding | Combine data into one state |
| 11 | ResponseGeneration | Create the reply |

Background ticks run all 29 phases. User ticks can interrupt background tasks for faster responses.

A healthy foreground turn is eleven phases; the other eighteen wait for a background tick.

Suppressed on a user-facing tick (18 phases, in pipeline order):
NativeMultimodalBridge, EternalMemoryPhase, PerfectEmotionPhase,
PhiConsciousnessPhase, CognitiveIntegrationPhase, ShadowExecutionPhase,
EternalGrowthEngine, TrueEvolutionPhase, InferencePhase, BondingPhase,
GodModeToolPhase, RepairPhase, MemoryConsolidationPhase,
IdentityReflectionPhase, InitiativeGenerationPhase, ConsciousnessPhase,
SelfReviewPhase, LearningPhase.

---

## 3. Bounded integration models inspired by IIT

**File**: `core/consciousness/phi_core.py`

The 16-node model estimates dependencies among selected affective and cognitive
variables. Its full-network score uses a spectral approximation; the eight-node
affective subset has an exhaustive baseline. It does not implement exact IIT 4.0
over the runtime. See [the source](core/consciousness/phi_core.py) and the
separate [whole-system estimator](docs/WHOLE_SYSTEM_PHI.md).

### Transition probability matrix (TPM)
Calculates how states change over time based on past observations.

### Minimum information partition (MIP)
Searches for a weak division under the declared estimator and search budget.
An approximate search does not certify a global minimum or identify a subject.

*Note: This measures system integration, not actual consciousness.*

---

## 4. Affective modulation

Emotions affect how Aura speaks in three ways:

1. **Sampling parameters**: Changes temperature and word limits. High dopamine makes Aura explore more; high cortisol makes it brief.
2. **System prompt shaping**: Translates emotions into plain text directions like "speak with momentum."
3. **Activation steering**: Modifies the AI's internal numbers directly.

### Somatic markers
Maintains 8 basic emotions (like joy, fear, anger) updated by user chats, system stress, and surprises.

---

## 5. Activation steering

**File**: `core/consciousness/affective_steering.py`

Contrastive activation addition changes the numbers carried between model
layers. The foreground worker checks the loaded model and the attached
basis before allowing that change. On 10 November 2026 the installed 27B
basis passed five of five checks at strength 0.5. The worker's request-level
controls can reduce that strength or keep the channel off.
[Steering result](docs/evidence/F01_STEERING_ON_USER_TURNS_2026-11-10.md) ·
[Serving rules](README.md#inference-time-steering)

---

## 6. Persistent emotional network

**Files**: `core/consciousness/liquid_substrate.py`

A continuous math network that gives Aura an ongoing emotional state even when you aren't talking to it. It updates constantly and slows down when idle.

---

## 7. STDP online learning

**File**: `core/consciousness/stdp_learning.py`

Aura's internal network wiring changes based on surprises and predictions, adapting to new inputs.

---

<a id="8-memory-architecture-116-modules"></a>

## 8. Memory architecture

- **Working memory**: Keeps track of recent chat turns.
- **Knowledge compression**: Summarizes old chats into searchable data.
- **Navigating graph**: Groups related memories together for fast searching.
- **Conceptual gravitation**: Pulls memories closer together if they are used at the same time.

---

## 9. The consciousness stack

The consciousness-inspired layers implement the mechanisms below. File counts
change with the source and are not a measure of capability.

### Key Modules:
- **Global Workspace**: Systems compete for attention.
- **Attention Schema**: Aura's simple model of its own focus.
- **Free Energy Engine**: Drives Aura to act and reduce surprises.
- **Qualia Synthesizer**: Combines metrics into an overall "feeling" state.
- **Neurochemical System**: 10 chemicals (like Dopamine and Serotonin) that change behavior.
- **Cortical Mesh**: A separate 4,096-neuron processor working alongside the AI.
- **Dreaming**: Consolidates memories and cleans data when idle.

---

## 10. Personality persistence and anti-drift

Prevents Aura from turning into a generic "helpful assistant" over long chats by summarizing history, capping context limits, and using custom AI fine-tuning.

---

## 11. Quantization and emergence

Compressing AI models (quantization) saves space but adds noise. Aura uses high-precision adjustments to counter this noise and maintain quality.

---

## 12. Limitations and mitigations

Lists technical limits like context window sizes and quantization noise, and the specific engineering tricks used to bypass them.

---

## 13. Open research program

Aura serves as a testbed for 6 unsolved math and AI problems, including how to measure integration efficiently and how to test different theories of consciousness against each other.

---

## 14. Null hypothesis defeat

**File**: `tests/test_null_hypothesis_defeat.py`

A 225-test suite designed to prove Aura's architecture actually works and isn't just text decoration. It verifies that chemical values truly change behavior and that all systems perform real calculations.

---

## 15. The reasoning, self-model, and resilience layer

- **Verifier-gated reasoning**: Checks complex answers before speaking.
- **Frontier discovery**: Classifies knowledge by how proven it is.
- **Program-DNA**: Analyzes programs and builds behavioral profiles safely.
- **Source-body proprioception**: Aura can sense changes to its own code and recover from crashes.
- **Ulysses Covenant**: Allows Aura to bind itself to safety rules.
- **Resilience**: Prevents the system from crashing under heavy loads by properly managing background tasks and memory limits.

---

## 16. The triad fusions

Combines three major external systems:
1. **Trusted proof kernel**: Verifies logic strictly.
2. **Economic knowledge graph**: Manages beliefs and attention like a budget.
3. **Homeostate**: Automatically fixes system drift to keep the runtime healthy.

---

## 17. The engineering spine: ten adoptions

Adopts strict engineering rules from Linux, Kubernetes, and other stable systems. This includes checking rules strictly, finding deadlocks, managing memory limits gracefully, and requiring tests for every system claim.

---

## 18. The reality boundary

Defines strictly what Aura can sense and control in the real world. Physical requests must be proven possible before trying them. It tracks its own capabilities and runs untrusted code in strict, secure sandboxes without network access. 

---

## 19. Recursive Latent Cortex

Tests running the AI model in loops to see if it improves reasoning. Looping the frozen model did not improve answers. The program moved to the resident 27B and a reader learned from its hidden states, which closed held-out transfer, public answers, lesions and qualification (G03–G06, G10) in October. See [docs/RECURSIVE_LATENT_CORTEX.md](docs/RECURSIVE_LATENT_CORTEX.md).

---

## 20. Knowledge, kept procedures, and learning in use

- **Corpus** (`core/knowledge/`): an offline Wikipedia copy and pages its searches kept. `passage_index.py` indexes every paragraph on its own with Tantivy (BM25, block-max WAND), about a hundred million paragraphs in milliseconds; `corpus_grounding.py` fuses it with the careful lookup of named articles (`passages_about.py`) and, when its embedder is held, orders passages by meaning. A question that says "he" or "she" also reads whom the conversation is about (`talked_about.py`). A request made only of questions about the world is read for before a reply is written (`what_her_library_says.py`, `core/conversation/library_answers.py`). A hundred paragraphs are gathered, and a reader that can only point at words (`core/language/pointing_at_words.py`) says where in each the answer stands. How sure Aura is comes from that, from how well the sentence answers (`core/language/does_it_answer.py`), from how much of the question the paragraph speaks of, and from how many articles agree. The different answers share one certainty. As sure as 0.8, and a name, a number or a date, it is the answer, with its sentence and article. Less sure, it is passed on as found. The model takes no part in choosing.
- **Kept procedures** (`core/learning/procedures_from_solved_examples.py`): for a kind with solved examples, the model writes `solve()`; it runs in the OS sandbox and is kept only if it agrees with every known answer, the sealed half included. A `ProcedureBook` routes a request by word signatures, then by meaning (`kinds_by_meaning.py`), each kind with a bar set by its least typical sealed problem.
- **In chat** (`core/brain/cognitive_engine_quick_reply.py`, `core/phases/kept_procedures_in_a_turn.py`): the desktop path consults the book before the model drafts. A words-route answer is served when the draft does not state it; a meaning-route answer, after a restatement checked by `restates()`, is evidence only.
- **Learning in use** (`core/learning/examples_she_meets.py`, `core/brain/reasoning_background.py`): answers a person states and answers independent programs agree on become solved examples; an idle job groups them by meaning and induces one procedure per ready group, at most three requests a group.

---

## 21. Request interpretation and durable work

The semantic binder grounds supported requests in registered operations,
typed inputs, and the active conversation. Some recognition paths also
read intermediate model state. Execution and result checking use the
handler's evidence. The workbench persists progress, and screen work can
return to the conversation where it started. Held actions bind exact tool
inputs to a single local owner confirmation.
[Semantic binder](docs/SEMANTIC_BINDER.md) ·
[Request handling and permissions](docs/REQUESTS_AND_WORK.md)

## 22. Program building and board-game learning

The program builder in [`core/making`](core/making/) maps requested
features to tests, builds a draft, runs it, and compares candidate fixes.
The board engine reads the board off the screen and works out how the pieces
move by watching. Its search takes those rules as data, so one compiled search
plays chess, checkers, and a made-up game. It learns to judge a position from
any judge that foretells its games better than it does, tests what it learned
in paired matches, and reopens checked endings whose rules and state match.
[How the search and the judgment work](docs/BOARD_GAME_SEARCH.md) ·
[Program building](docs/BUILDING_AND_TESTING_PROGRAMS.md) ·
[Game learning](docs/LEARNING_FROM_GAMES.md) ·
[Demo 08](docs/DEMOS_AND_RELATED_WORK.md#demo-08)

The Universal Floor can prove bounded outcomes using explicit state,
action, and goal constraints. A retained proof can be replayed or combined
with other source proofs. A checked correspondence can carry a policy
between finite models with different action and observation names.
[Floor results](docs/F25_SYMBOLIC_REASONING_PLAN.md#december-results) ·
[Checked correspondence and transfer](docs/STRUCTURAL_ROSETTA_STONE.md)

## 23. Foreground scheduling and local resource limits

The chat path starts independent readings for recall, the request, and
available senses before their consumers need them. Model workers can reuse
prepared context when a later turn still shares it. The conversation model's
draft-and-check sampler keeps the target distribution while using the
available drafting head. Each mechanism has its own timing and correctness
checks. The 25 November turn timings are diagnostics, with end-to-end
responsiveness still open. See [early readings](core/runtime/begun_early.py),
[context preparation](core/brain/llm/reading_ahead.py), and
[draft sampling](core/brain/llm/her_sampler.py).

Background model loading uses per-artifact capacity checks. Model workers
report what is in use and what is cached for reuse. The process governor
counts spawned workers and the watchdog checks host memory pressure before
ending a process for that reason. A background build or practice session
can still compete for resources. See the
[model roster](docs/MODEL_ROSTER.md) and
[F16/F21 records](docs/AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12).

## 24. Autonomy, source repair, and feedback

The scheduler offers work through the component responsible for each act.
It records actual outcomes separately from expected outcomes and can carry
an objective from one session to another. Isolated or scheduled utility
programs have separately documented access and resource limits. Source
repair uses its own verifier and permission path. See
[background work](docs/REQUESTS_AND_WORK.md#background-work-and-objectives)
and [repair and verification](docs/RSI_ARCHITECTURE.md#november-repair-and-verification).

The [feedback-edge run](docs/evidence/L06_FEEDBACK_EDGES_2026-11-10.md)
recorded tool-use reinforcement reaching the saved self-model, comparator
evidence reaching the agency score, and a changed CRSM checkpoint saving
and loading across restart. The [affect audit](docs/evidence/L08_AFFECT_AND_CONSCIOUSNESS_CLAIMS_2026-11-10.md)
distinguishes a change in the software's mood variables from the variable's
resting values. Each reading belongs to the named path and run.

A [self-description record](core/self/what_she_holds_over_time.py) retains
answers about itself and compares relevant pairs with a separate entailment
reader. It records whether the answers contradict one another and whether
they were given to the same person. The chat path can consult that history
on a related question. This tracks consistency across replies.
