# Recursive Self-Improvement (RSI) Architecture

<!-- reader-navigation:start -->
> Aura can learn a small program from examples. It keeps a program after it passes checks, then can call it again on a similar request.
>
> Keeping a checked method can save work the next time. A bad match can also send an answer off course. After learning how to count days between dates, Aura answered three new date questions using the method the next day.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#learning) · [Terms and examples](VARIABLES_EXPLAINED.md#learning) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#learning)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

*Source policy reconciled 25 October 2026. Earlier module counts retain their
15 September scope. Policy admission is separate from successful live repair.*

When part of Aura breaks, the repair system can inspect its source code,
draft a fix, and test the fix in isolation. It can then propose the verified
change for promotion. This guide calls that pipeline Recursive Self-Improvement
(RSI) and explains which changes it can make and who can approve them.

## What RSI Is and Is Not

**What RSI IS in Aura:**
- A bounded, read-only AST/source self-model over architecture files.
- A controlled pipeline for local code repair and validation using a deterministic shadow runtime and formal verifier.
- A fail-closed, constitutionally governed mechanism that explicitly isolates self-modification execution from production runtime.

**What RSI IS NOT:**
- **It is NOT unbounded or uncontrolled.** The process is constrained by formal safety rules, constitutional invariants, and mutation tiers.
- **Low-risk repair and broad source promotion have different policies.** The
  safe auto-repair policy defaults on for eligible Tier 0/1 changes, subject to
  their checks. The broader repair-lab promotion path requires explicit opt-in.
  A normal-runtime blanket prohibition would misdescribe the current source.
- **It does NOT remove governance or bypass safety.** Self-improvement that can rewrite its own constraints is considered an unbounded process; Aura explicitly prohibits this via Tier 3 sealed paths.

## Module Counts

As of 2026-09-15, the RSI architecture comprises **64** primary modules:
- `core/self_modification/`: ~41 files orchestrating the self-modification engine.
- `core/self_improvement/`: ~23 files defining the self-improvement lab and program DNA.

## Self-Modification Engine Architecture

The self-modification engine (`core/self_modification/self_modification_engine.py`) serves as the orchestrator for the entire self-improvement system. It integrates error intelligence, kernel refinement, structural mutation, and safety harnesses to evaluate and prepare patches safely.

### Mutation Constitution & Tiers

All modifications are subject to `mutation_constitution.py`, which consults `mutation_tiers.py` to classify every source path into risk tiers. Aura enforces four distinct tiers:
- **Tier 0 (Free Auto-Fix):** Low-risk test files, docs, generated tools, UI assets. Eligible for auto-apply.
- **Tier 1 (Shadow Validated Auto-Fix):** General core and skill code. Eligible for auto-apply only after shadow validation and regression checks.
- **Tier 2 (Propose-Only):** Consequential agency, memory, and substrate paths. Aura may draft the patch but cannot apply it without explicit human approval.
- **Tier 3 (Sealed):** Critical safety, governance, and self-modification roots. Completely **sealed** from runtime self-modification. Changes require external review, manual patches, and a cold restart.

### Shadow AST Healer & Shadow Runtime

Code modifications are strictly tested via the `ShadowASTHealer` and executed in a `ShadowRuntime`. This provides an isolated execution environment where potential patches are validated against test harnesses before they are ever considered for application or proposal. 

### Promotion Gate & Promotion Policy

[`promotion_policy.py`](../core/self_modification/promotion_policy.py) has
separate decisions. `safe_autonomous_repair_decision()` defaults enabled by
`AURA_ENABLE_SAFE_AUTO_REPAIR` and applies to eligible low-risk repairs after
their required gates. The broader autonomous promotion decision requires the
runtime, autonomous-promotion and repair-lab switches. Supervised promotion
has its own opt-in.

| Setting | Source default | Meaning |
|---|---|---|
| `AURA_ENABLE_SAFE_AUTO_REPAIR` | `True` | Eligible low-risk repair may proceed through its required gates; this does not grant all source paths authority |

[`mutation_constitution.py`](../core/self_modification/mutation_constitution.py)
checks mode, target tier, turn trust and owner approval. Production and live
manifests permit tier-gated self-modification; safe, simulated and test modes
refuse it. Its mode lookup currently permits tier checks to continue after
certain lookup errors, so this is not an unconditional fail-closed claim.
A policy admitting an attempt is not evidence that a particular repair was
applied safely or improved behavior; that needs a source-bound repair receipt.

The `LabPromotionGate` (`core/self_improvement/promotion_gate.py`) evaluates candidate patches for promotion. It assesses comparison reports, guardrail audits, hardcoding audits, and syntax validations. A patch is rejected outright if it violates governance bounds.

## Self-Improvement Lab & Program DNA

The self-improvement lab (`core/self_improvement/`) is a clean-room reimplementation and analysis engine.

### Program DNA & Interface Contracts

The `program_dna.py` module builds a lawful behavioral "DNA" profile from authorized sources (e.g., open source, user-owned, public observation). It reconstructs a program's blueprint without decompiling proprietary code. The predefined `interface_contract.py` states the public interfaces a change must preserve. Those contract checks supply a specific acceptance test for a candidate modification.

## Evidence, Consent, and Authorization

### Lineage Enclosure & Patch Genealogy
Aura maintains a hash-chained RSI generation lineage (`lineage_enclosure.py` and `patch_genealogy.py`). These records support reconstruction and review of recorded generations.
Coverage, persistence and verification of the actual lineage must be checked;
the existence of these modules does not prove every repair has a complete,
tamper-proof history.

### Repair Calibration & Standing Authorization
The systems behind `repair_calibration.py` and `standing_authorization.py` ensure that Aura's self-improvement loops act continuously but only within explicitly authorized boundaries. They calibrate confidence against formal proof obligations rather than arbitrary thresholds.

### Consent Invariants
The RSI pipeline observes strict `consent_invariant.py` checks. It cannot perform actions on external internet scopes without explicit opt-in, rejecting out-of-bounds propagation fail-closed and writing the refusal to the audit manifest.

## November repair and verification

A repair attempt can read the fault and relevant calls, try a targeted
change, and compare behavior before and after. The separate verifier
checks the patch under its own rules. It can refuse the change or hold it
for probation. Current code can keep evidence from repairs that were refused
and can carry a qualifying draft back onto the current source before it
runs the checks again.

On 20 November the verifier replayed 154 cases from rounds two to six.
It accepted outright zero of 125 bad patches and refused seven of 29 honest
repairs. Ten of the bad patches entered probation. The figures apply to
that revision and set. Later recordings include more red-team rounds
and a review of the repairs proposed during operation.
[Verifier replay](evidence/F16_CHANGE_VERIFIER_MEASURED_2026-11-20.md) ·
[Live repair record](evidence/F16_WHAT_HER_GOALS_SHOW_2026-11-22.md) ·
[Current acceptance ledger](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)

## Evidence Boundaries

- **PROVEN:** Bounded hash-chained lineage tracking, formal verifier preservation of public surfaces, deterministic shadow runtime evaluations.
- **SUPPORTED:** Bounded local process-pool scaling for evaluations, clean-room Program DNA reconstruction.
- **BOUNDED:** Tier-gated low-risk repair, broader source promotion through its
  separate opt-in policy, and BCI/neural-decode affect inputs capped as advisory
  context.
- **CONJECTURE:** Unbounded self-editing without regression (Aura formally rejects this).
- **REFUTED:** Bypassing governance constraints to rewrite safety files (Blocked by Tier 3 Sealed paths).
