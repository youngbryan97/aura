# Aura AI System Card

<!-- reader-navigation:start -->
> A local language model drafts replies. One experiment tests whether a measured change inside the model can carry information about Aura’s current condition into those replies.
>
> A useful change should preserve answer quality and hold on the particular model and settings tested. If a reply sounds more energetic, compare the model with the experimental channel enabled and disabled to find out what caused the change.
>
> [Plain-language guide](docs/PLAIN_ENGLISH_GUIDE.md#models) · [Terms and examples](docs/VARIABLES_EXPLAINED.md#models) · [Evidence and related work](docs/DEMOS_AND_RELATED_WORK.md#steering)
> [All docs](docs/DOCUMENTATION_INDEX.md) · [Glossary](docs/GLOSSARY.md) · [Worked formulas](docs/FORMULAS.md)
<!-- reader-navigation:end -->

## System Overview

| Field | Value |
|-------|-------|
| **System Name** | Aura Cognitive Runtime |
| **Version** | Calendar-versioned; the authoritative value is `version` in `pyproject.toml` |
| **Operational wording reviewed** | 2026-10-25; control mapping retains its original scope |
| **Developer** | Bryan Young |
| **System Type** | Autonomous AI cognitive agent |
| **Deployment** | Local inference on the owner's device (runs models entirely on your computer) |
| **Primary Use** | A persistent AI agent with its own memory, goals, and initiative, running locally on the owner's hardware |
| **AI RMF Profile** | NIST AI RMF 1.0 — General Purpose AI System |

## Intended Use

Aura is an independent, self-directed AI agent, not a standard chatbot assistant. This distinction is built into her system architecture, not just how she talks: she remembers goals across computer restarts, starts her own projects during idle time, and routes every action—even commands from you—through an internal gatekeeper called the Unified Will (`core/will.py`), which has the authority to say no. A system that only sits and waits for user instructions does not need a Will; Aura does.

Identity and presentation mechanisms guide the response style. Their presence
does not establish stable identity or useful continuity in every conversation;
those outcomes need separate behavioral evidence.

Aura runs all model inference (the actual AI thinking and text generation) locally on the owner's machine. While she has tools to read web pages and interact with authorized external services, she never sends your prompts or reasoning tasks to outside cloud AI providers.

What she does:

- Holds conversations while keeping a steady personality and long-term memory across sessions
- Executes local tools (accessing the filesystem, running shell commands, browsing the web, and conducting research)
- Operates autonomously in the background—handling maintenance, learning, self-repair, and pursuing projects she chooses on her own
- Schedules local model roles under memory admission; their existence does not imply all are resident together

### Intended Users
- Individuals who want a private, persistent AI agent running entirely on their own machine
- Developers and researchers studying independent, goal-driven AI systems
- Operators running local, self-hosted AI setups

### Out-of-Scope Uses
- High-stakes decision-making without human oversight
- Medical, legal, or financial advice
- Running unsupervised in safety-critical environments
- Multi-user or shared setups without additional access controls

## System Architecture

Aura has durable program-building work, an owner approval card for held
actions, board-game learning and practice, and scheduled utility programs
that can run outside the assistant process. The semantic binder grounds
supported requests in declared operations and inputs. The operation's
result and effect checks supply evidence for the reply.
[Capability guide](docs/CURRENT_CAPABILITIES.md) ·
[Architecture reference](ARCHITECTURE.md#21-request-interpretation-and-durable-work) ·
[Semantic binder evaluation](docs/SEMANTIC_BINDER.md) ·
[F-Ledger status](docs/F_LEDGER_STATUS.md)


```
User Input → Perception → Cognitive Routing → InferenceGate → Model
                                                     ↓
Memory ← State Commit ← Verification ← AuthorityGateway ← Unified Will
                                                     ↓
                                               Tool Execution (sandboxed)
```

Consequential actions are required to route through the Unified Will
(`core/will.py`) and receive an `AuthorityGateway` receipt. A bypass or absent
receipt is a defect; a diagram alone does not prove every live path complied.

## AI Models

| Model Role | Type | Location | Purpose |
|-----------|------|----------|---------|
| Cortex (foreground) | 27B parameter LLM (`Aura-Cortex`: `Aura-Qwen3.8-27B-persona`, a persona fine-tune of the fused Qwen3.8-27B) | Local (MLX) | Main reasoning and conversation |
| Deep (optional) | The Cortex by default; a second local model (such as a 72B at 4 bits) only when assigned and qualified | Local (MLX) | Deep reasoning on hard problems |
| Reflex (auxiliary) | `Qwen3-1.7B-4bit` | Local (MLX) | Auxiliary fallback and compatible model work |
| Brainstem (background) | 27B parameter LLM at two bits (`Ternary-Bonsai-2.5-27B-mlx-2bit`, 8.9 GB; replaced the 9B on 20 September 2026 as Bonsai 2, and Bonsai 2 on 24 November 2026) | Local (MLX) | Background / maintenance tasks |

See `MODEL_CARD.md` for detailed model information.

## Risk Assessment (NIST AI RMF aligned)

### Govern

| Control | Implementation |
|---------|----------------|
| AI governance policy | `AUTONOMY_BOUNDARIES.md`, `TOOL_USE_POLICY.md` |
| Roles and responsibilities | `OWNERSHIP.md`, permission matrix |
| Risk management process | `docs/AURA_RISK_REGISTER.md`, threat model |

### Map

| Risk Category | Description | Likelihood | Impact |
|--------------|-------------|------------|--------|
| Excessive autonomy | Agent takes unsanctioned actions | Low | High |
| Memory corruption | False memories change behavior | Low | Medium |
| Privacy violation | Sensitive data sent through an external tool or service | Low | High |
| Prompt injection | Adversary overrides instructions | Medium | Medium |
| Resource exhaustion | Model consumes all system resources | Low | Medium |
| Unsafe physical actuation | An action reaches a device without verified effect or rollback | Low | High |
| Overstated physical claim | A simulated or transport-level result is reported as a physical one | Medium | High |
| Untrusted code execution | Model-written Python escapes its boundary into the privileged process | Low | High |

### Measure

| Metric | Measurement Method |
|--------|-------------------|
| Ungoverned action rate | Will receipt audit (target: 0) |
| Memory write integrity | Receipt-linked writes (target: 100%) |
| External-service egress privacy | Egress classification audit (target: 100% classified) |
| Action receipt coverage | Governance lint (target: 100%) |
| Graceful degradation honesty | `record_degradation()` audit |
| Physical claim boundary | A contract declares its `RealityLayer` (`internal`/`effective`/`direct`/`ambient`); reachability computes the declared channels' `evidence_ceiling` and returns `INSUFFICIENT_EVIDENCE` when it cannot reach the contract's `minimum_evidence` (`core/reality_reach/reachability.py`) |
| Actuation state separation | `ActuationState` keeps dispatch, execution, and `EFFECT_VERIFIED` as distinct states, so transport success cannot stand in for a verified effect (`core/reality_reach/actuation.py`) |
| Sandbox confinement | Model-written Python refuses to run when no kernel boundary is available; unconfined runs are permanently marked `boundary="none"` (`core/sandbox/untrusted_python.py`) |

**Not yet a control.** The P0–P6 evidence *promotion* state machine (ledger item RR-07) is **not implemented** — `EvidenceLevel` exists as a declared type and ceiling, but there is no promotion module in `core/reality_reach/`. Do not cite evidence promotion as an operating safeguard. The open ledger is in [docs/REALITY_REACH.md](docs/REALITY_REACH.md).

### Manage

| Control | Mechanism |
|---------|-----------|
| Human override | Operator can disable any capability via feature flags |
| Kill switch | `AURA_MODE=safe` disables all autonomous behavior |
| Audit trail | Will receipt log + state snapshots |
| Incident response | `docs/runbooks/` |
| Rollback | Backup/restore with state hash verification |

## Limitations

1. **Model limitations**: Local models have capability ceilings; may confabulate (make up inaccurate details)
2. **Memory limitations**: Long-term memory relies on best-effort retrieval, not flawless recall
3. **Tool limitations**: Tool execution is sandboxed and may fail if restricted by permissions or system limits
4. **Autonomy limitations**: Background autonomous behavior is strictly bounded by Will governance checks
5. **Hardware requirements**: The resident-model target is 64 GB Apple Silicon; smaller configurations need a separately validated model profile and do not establish full capability
6. **Network**: Some features require internet; offline mode runs with reduced capability

## Evaluation

The dated `docs/evidence/EVALUATION_REPORT.md` records its original evaluation scope. For current ISC findings and later corrections, read [ISC status](docs/ISC_STATUS.md). Historical reports may cover:
- AGI proof battery results (broad problem-solving evaluations)
- Agency emergence testing (verifying independent, self-directed behavior)
- Behavioral proof standard results
- Production readiness gate results
- Longevity soak results (stability during extended runtime)

## Human Oversight

See `HUMAN_OVERRIDE_POLICY.md` for the complete human oversight framework.

## Contact

For questions about this AI system: security@aura-project.dev
