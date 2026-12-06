"""core/consciousness/substrate_authority.py — The Narrow Waist

The substrate is no longer advisory. It is constitutional at the call sites
that consult it — and that qualifier is the honest version of a sentence
this docstring used to make without it.

SubstrateAuthority is the gate through which the significant actions listed
under "Integration points" below pass: it extends the constitutional core
with embodied, neurochemical, and field-level constraints. It does not
replace it.

What it is not — and what the previous wording claimed it was:

**Not "ALL significant actions".** It is called from the sites enumerated
below and nowhere else. Two of the integration points this docstring used to
list — memory writes and tool execution — had no call site at all; neither
``core/memory`` nor ``core/agency`` referenced this module. A list of
integration points that includes ones nobody wired is how "implemented"
comes to be read as "live".

**Not unbypassable.** Aura's cognitive code and her effectful code share one
Python process and one set of OS privileges. Any code path can call the
filesystem, the network, or a subprocess without asking this gate; what
stops it is convention, review, and the ratchets in ``make governance-lint``
— not the operating system. A genuinely non-bypassable reference monitor
would need privilege separation this runtime does not have: capabilities
held by a separate broker, the cognitive process unable to open, unlink,
connect or exec on its own, and an unforgeable receipt over IPC. That is a
real design, and it is not this one.

So: a strong, audited, in-process authority at named call sites. Not a
kernel.

The gate enforces three hard constraints:

  1. FIELD COHERENCE GATE — If the unified field's coherence drops below crisis
     threshold, non-critical actions are BLOCKED until binding recovers.
     The system literally cannot act when its experience is fragmented.

  2. SOMATIC VETO — If the somatic marker gate returns a strong-avoid verdict
     (approach_score < -0.5 with confidence > 0.4), the action is REJECTED.
     The body said no. That's final for non-critical actions.

  3. NEUROCHEMICAL CONSTRAINT — Extreme neurochemical states constrain what
     can pass:
       • Cortisol crisis (>0.85): only stability/safety actions pass
       • GABA collapse (<0.1): only rest/stabilize actions pass
       • Dopamine crash (<0.1): blocks exploration/novelty actions

Each constraint produces a SubstrateVerdict.  The verdicts are combined
into a final authorization decision.  Unlike the old advisory system,
this gate returns BLOCK/ALLOW/CONSTRAIN, and callers MUST respect it.

The authority also feeds back into the substrate: blocked actions trigger
frustration chemistry, allowed actions trigger anticipatory dopamine,
and constrained actions trigger norepinephrine (heightened vigilance).

Integration points — every one of these is a real ``authorize()`` call site,
and ``tests/test_substrate_authority_reach.py`` fails if one disappears or
if this list grows an entry nobody wired:

  - core/governance/will.py — the Will consults it before deciding
  - core/executive/authority_gateway.py — effect authorization
  - core/consciousness/consciousness_bridge.py — GWT candidate submission
  - core/consciousness/liquid_substrate.py — substrate-driven action
  - core/orchestrator/mixins/message_pipeline.py — the message pipeline
  - core/senses/sensory_instincts.py — instinctive sensory response
  - interface/routes/chat_foreground_lane.py — the chat turn

Not integrated, listed here because their absence is the interesting part:
memory writes and tool execution. Both were claimed above for a long time.
If either should be gated, wire it and add it to the list; until then the
list says what is true.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto

from core.runtime.errors import record_degradation

logger = logging.getLogger("Consciousness.SubstrateAuthority")


# ---------------------------------------------------------------------------
# Decision types
# ---------------------------------------------------------------------------

class AuthorizationDecision(Enum):
    ALLOW = auto()         # proceed normally
    CONSTRAIN = auto()     # proceed with reduced scope/priority
    BLOCK = auto()         # do not proceed
    CRITICAL_PASS = auto() # safety-critical override (always allow)


class ActionCategory(Enum):
    """What kind of action is being authorized."""
    RESPONSE = auto()       # sending a reply to the user
    MEMORY_WRITE = auto()   # episodic, semantic, belief mutation
    TOOL_EXECUTION = auto() # external tool / skill
    INITIATIVE = auto()     # autonomous goal / impulse
    EXPRESSION = auto()     # spontaneous output
    STATE_MUTATION = auto() # internal state change
    EXPLORATION = auto()    # novelty-seeking action
    STABILIZATION = auto()  # rest / recovery action


@dataclass
class SubstrateVerdict:
    """The combined decision from all substrate gates."""
    decision: AuthorizationDecision
    reason: str
    field_coherence: float       # current unified field coherence
    somatic_approach: float      # somatic marker approach score [-1, 1]
    somatic_confidence: float    # somatic confidence [0, 1]
    neurochemical_state: str     # "normal" | "cortisol_crisis" | "gaba_collapse" | "dopamine_crash"
    body_budget_available: bool
    constraints: list[str]       # specific constraints applied
    receipt_id: str = ""         # unique audit receipt ID for provenance matching
    timestamp: float = 0.0
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuthorityThresholds:
    # Field coherence
    field_crisis: float = 0.25          # below this → BLOCK non-critical
    field_warning: float = 0.40         # below this → CONSTRAIN

    # Somatic veto
    somatic_hard_veto: float = -0.5     # approach below this → BLOCK
    somatic_veto_confidence: float = 0.4 # only veto if confidence above this
    somatic_soft_avoid: float = -0.2    # approach below this → CONSTRAIN

    # Neurochemical crisis
    cortisol_crisis: float = 0.85
    gaba_collapse: float = 0.10
    dopamine_crash: float = 0.10
    norepinephrine_overload: float = 0.90

    # Categories exempt from somatic/field gates (only critical_pass overrides ALL)
    stabilization_exempt_from_field: bool = True  # rest/recovery can proceed during incoherence


# ---------------------------------------------------------------------------
# Main authority
# ---------------------------------------------------------------------------

class SubstrateAuthority:
    """The single mandatory gate for all significant actions.

    Usage:
        authority = SubstrateAuthority()
        verdict = authority.authorize(
            content="explore this topic",
            source="curiosity_engine",
            category=ActionCategory.EXPLORATION,
            priority=0.6,
            is_critical=False,
        )
        if verdict.decision == AuthorizationDecision.BLOCK:
            # DO NOT PROCEED
        elif verdict.decision == AuthorizationDecision.CONSTRAIN:
            # proceed with reduced scope
        else:
            # proceed normally
    """

    def __init__(self, thresholds: AuthorityThresholds | None = None):
        self.thresholds = thresholds or AuthorityThresholds()

        # External refs (set by bridge)
        self._field_ref = None          # UnifiedField
        self._somatic_ref = None        # SomaticMarkerGate
        self._neurochemical_ref = None  # NeurochemicalSystem
        self._interoception_ref = None  # EmbodiedInteroception

        # Stats
        self._total_requests: int = 0
        self._allowed: int = 0
        self._constrained: int = 0
        self._blocked: int = 0
        self._critical_passes: int = 0

        # Recent verdicts for audit
        self._recent_verdicts: list[SubstrateVerdict] = []
        self._MAX_VERDICTS = 100

        # The neurochemical state last said, and since when (time.monotonic()).
        self._chem_state_said = "normal"
        self._chem_state_since = 0.0

        logger.info("SubstrateAuthority initialized (mandatory gate)")

    @staticmethod
    def _is_user_facing_source(source: str) -> bool:
        normalized = str(source or "").strip().lower().replace("-", "_")
        if not normalized:
            return False
        direct = {"user", "api", "voice", "gui", "websocket", "ws", "external", "direct"}
        if normalized in direct:
            return True
        tokens = {token for token in normalized.split("_") if token}
        return bool(tokens & direct)

    @staticmethod
    def _is_internal_substrate_source(source: str) -> bool:
        normalized = str(source or "").strip().lower().replace("-", "_")
        return normalized in {"substrate_stimulus", "substrate", "liquid_substrate"}

    # ── Main authorization ───────────────────────────────────────────────

    def authorize(
        self,
        content: str,
        source: str,
        category: ActionCategory,
        priority: float = 0.5,
        is_critical: bool = False,
    ) -> SubstrateVerdict:
        """Authorize or reject an action based on substrate state.

        This is the SINGLE NARROW WAIST. Every significant action passes here.
        Returns a SubstrateVerdict that callers MUST respect.

        is_critical: Safety-critical actions (e.g., emergency shutdown,
                     user safety) always pass. This is the ONLY bypass.
        """
        t0 = time.time()
        self._total_requests += 1

        # Generate receipt ID for provenance tracking
        from .authority_audit import _make_receipt_id
        receipt_id = _make_receipt_id(t0, source, content)

        # ── Critical override (the ONLY bypass) ─────────────────────
        if is_critical:
            self._critical_passes += 1
            verdict = SubstrateVerdict(
                decision=AuthorizationDecision.CRITICAL_PASS,
                reason="safety-critical action — unconditional pass",
                field_coherence=self._get_field_coherence(),
                somatic_approach=0.0,
                somatic_confidence=0.0,
                neurochemical_state="not_checked",
                body_budget_available=True,
                constraints=[],
                receipt_id=receipt_id,
                timestamp=time.time(),
                latency_ms=(time.time() - t0) * 1000,
            )
            self._record(verdict, content, source, category, priority)
            return verdict

        # ── Collect substrate state ──────────────────────────────────
        field_coherence = self._get_field_coherence()
        somatic_approach, somatic_confidence, body_budget = self._get_somatic_state(content, source, priority)
        chem_state, chem_channel, chem_constraints = self._get_neurochemical_constraints(category)
        self._say_a_chemical_state_turning(chem_state, chem_channel, chem_constraints)
        user_facing_request = self._is_user_facing_source(source)

        constraints: list[str] = list(chem_constraints)
        reasons: list[str] = []

        # ── Gate 1: Field coherence ──────────────────────────────────
        field_decision = AuthorizationDecision.ALLOW
        if field_coherence < self.thresholds.field_crisis:
            is_exempt = (
                category == ActionCategory.STABILIZATION and self.thresholds.stabilization_exempt_from_field
            )
            if is_exempt:
                field_decision = AuthorizationDecision.CONSTRAIN
                constraints.append(f"field_crisis_override: coherence={field_coherence:.3f} (exempt_category={category.name})")
            else:
                field_decision = AuthorizationDecision.BLOCK
                reasons.append(f"field_coherence={field_coherence:.3f} < crisis={self.thresholds.field_crisis}")
        elif field_coherence < self.thresholds.field_warning:
            field_decision = AuthorizationDecision.CONSTRAIN
            constraints.append(f"field_warning: coherence={field_coherence:.3f}")

        # ── Gate 2: Somatic veto ─────────────────────────────────────
        somatic_decision = AuthorizationDecision.ALLOW
        if (somatic_approach < self.thresholds.somatic_hard_veto and
                somatic_confidence >= self.thresholds.somatic_veto_confidence):
            somatic_decision = AuthorizationDecision.BLOCK
            reasons.append(f"somatic_veto: approach={somatic_approach:.3f}, confidence={somatic_confidence:.3f}")
        elif somatic_approach < self.thresholds.somatic_soft_avoid:
            somatic_decision = AuthorizationDecision.CONSTRAIN
            constraints.append(f"somatic_avoid: approach={somatic_approach:.3f}")

        # ── Gate 3: Neurochemical constraints ────────────────────────
        chem_decision = AuthorizationDecision.ALLOW
        if chem_state in ("cortisol_crisis", "gaba_collapse"):
            # During crisis, direct user asks can still use tools/memory, but
            # only in a constrained mode. Autonomous memory writes stay blocked
            # so background loops cannot preserve bad state while the substrate
            # is explicitly saying "stabilize first."
            if category not in (ActionCategory.STABILIZATION, ActionCategory.RESPONSE):
                if category == ActionCategory.MEMORY_WRITE and user_facing_request:
                    chem_decision = AuthorizationDecision.CONSTRAIN
                    constraints.append(
                        f"neurochemical_{chem_state}: user_facing_memory_write_constrained"
                    )
                elif category == ActionCategory.TOOL_EXECUTION and (user_facing_request or priority > 0.6):
                    chem_decision = AuthorizationDecision.CONSTRAIN
                    constraints.append(
                        f"neurochemical_{chem_state}: {category.name.lower()}_constrained_by_priority"
                    )
                elif (
                    category == ActionCategory.STATE_MUTATION
                    and self._is_internal_substrate_source(source)
                ):
                    chem_decision = AuthorizationDecision.CONSTRAIN
                    constraints.append(
                        f"neurochemical_{chem_state}: internal_state_mutation_constrained"
                    )
                else:
                    chem_decision = AuthorizationDecision.BLOCK
                    reasons.append(f"neurochemical_{chem_state}: category={category.name} blocked")
            else:
                constraints.append(f"neurochemical_{chem_state}: constrained to {category.name}")
        elif chem_state == "dopamine_crash":
            if category == ActionCategory.EXPLORATION:
                chem_decision = AuthorizationDecision.BLOCK
                reasons.append("dopamine_crash: exploration blocked")
        elif chem_state == "norepinephrine_overload":
            # Hypervigilance: constrain but don't block
            chem_decision = AuthorizationDecision.CONSTRAIN
            constraints.append("norepinephrine_overload: hypervigilant mode")

        # ── Body budget gate ─────────────────────────────────────────
        budget_decision = AuthorizationDecision.ALLOW
        if not body_budget:
            if category in (ActionCategory.TOOL_EXECUTION, ActionCategory.EXPLORATION):
                budget_decision = AuthorizationDecision.CONSTRAIN
                constraints.append("body_budget_deficit: high-cost actions constrained")

        # ── Combine decisions (most restrictive wins) ────────────────
        all_decisions = [field_decision, somatic_decision, chem_decision, budget_decision]

        if AuthorizationDecision.BLOCK in all_decisions:
            final = AuthorizationDecision.BLOCK
            self._blocked += 1
        elif AuthorizationDecision.CONSTRAIN in all_decisions:
            final = AuthorizationDecision.CONSTRAIN
            self._constrained += 1
        else:
            final = AuthorizationDecision.ALLOW
            self._allowed += 1

        reason = "; ".join(reasons) if reasons else "all gates passed"

        verdict = SubstrateVerdict(
            decision=final,
            reason=reason,
            field_coherence=field_coherence,
            somatic_approach=somatic_approach,
            somatic_confidence=somatic_confidence,
            neurochemical_state=chem_state,
            body_budget_available=body_budget,
            constraints=constraints,
            receipt_id=receipt_id,
            timestamp=time.time(),
            latency_ms=(time.time() - t0) * 1000,
        )
        self._record(verdict, content, source, category, priority)

        # ── Feedback into substrate ──────────────────────────────────
        # A block the chemistry made alone does not feed the chemistry. Each block
        # fed frustration, frustration surges cortisol, and cortisol over its
        # crisis line is what made the block: once over, she could not come
        # back down while anything asked. Day run 4's fourth start, 9 and 10
        # November 2026, held her initiative and expression for six hours.
        blocked_by_the_chemistry_alone = (
            final == AuthorizationDecision.BLOCK
            and chem_decision == AuthorizationDecision.BLOCK
            and field_decision != AuthorizationDecision.BLOCK
            and somatic_decision != AuthorizationDecision.BLOCK
        )
        if not blocked_by_the_chemistry_alone:
            self._neurochemical_feedback(final, category)

        if final == AuthorizationDecision.BLOCK:
            logger.info("SubstrateAuthority BLOCKED: %s/%s — %s",
                        source, category.name, reason)
        elif final == AuthorizationDecision.CONSTRAIN:
            logger.debug("SubstrateAuthority CONSTRAINED: %s/%s — %s",
                         source, category.name, ", ".join(constraints))

        return verdict

    # ── Substrate state readers ──────────────────────────────────────

    def _get_field_coherence(self) -> float:
        if self._field_ref is None:
            return 0.6  # neutral default if field not booted
        try:
            return self._field_ref.get_coherence()
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("substrate_authority", exc)
            logger.debug("Field coherence read failed: %s", exc)
            return 0.5

    def _get_somatic_state(self, content: str, source: str,
                           priority: float) -> tuple[float, float, bool]:
        """Returns (approach, confidence, budget_available)."""
        if self._somatic_ref is None:
            return 0.0, 0.0, True  # neutral default

        try:
            verdict = self._somatic_ref.evaluate(content, source, priority)
            return verdict.approach_score, verdict.confidence, verdict.budget_available
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("substrate_authority", exc)
            logger.debug("Somatic state read failed: %s", exc)
            return 0.0, 0.0, True

    def _get_neurochemical_constraints(self, category: ActionCategory) -> tuple[str, str | None, list[str]]:
        """Read the crisis category, channel and observed level."""
        if self._neurochemical_ref is None:
            return "normal", None, []

        try:
            chems = self._neurochemical_ref.chemicals
            cortisol = chems["cortisol"].effective
            gaba = chems["gaba"].effective
            dopamine = chems["dopamine"].effective
            ne = chems["norepinephrine"].effective

            constraints = []

            if cortisol > self.thresholds.cortisol_crisis:
                return "cortisol_crisis", "cortisol", [f"cortisol={cortisol:.3f}"]
            if gaba < self.thresholds.gaba_collapse:
                return "gaba_collapse", "gaba", [f"gaba={gaba:.3f}"]
            if dopamine < self.thresholds.dopamine_crash:
                return "dopamine_crash", "dopamine", [f"dopamine={dopamine:.3f}"]
            if ne > self.thresholds.norepinephrine_overload:
                return "norepinephrine_overload", "norepinephrine", [f"norepinephrine={ne:.3f}"]

            return "normal", None, constraints
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("substrate_authority", exc)
            logger.debug("Neurochemical constraint read failed: %s", exc)
            return "normal", None, []

    def _say_a_chemical_state_turning(self, chem_state: str, channel: str | None, constraints: list[str]) -> None:
        """Say when a neurochemical crisis begins, with her levels and what moved them, and when it ends.

        Her cortisol was in neither the state log nor the health route, so on day run 4 two crises could be dated only
        by their first block, and their cause not at all. A standing condition is said as it starts and as it ends.
        """
        previous = getattr(self, "_chem_state_said", "normal")
        if chem_state == previous:
            return
        now = time.monotonic()
        lasted = now - float(getattr(self, "_chem_state_since", 0.0) or now)
        self._chem_state_said, self._chem_state_since = chem_state, now
        if chem_state == "normal":
            logger.info("SubstrateAuthority: neurochemical %s ended after %.0f s.", previous, lasted)
            return
        moved = ""
        try:
            from .neurochemical_system import what_moved_it

            events = what_moved_it(self._neurochemical_ref, channel) if channel is not None else {}
            moved = ", ".join(
                f"{event} {count}x ({total:+.2f})"
                for event, (count, total) in sorted(events.items(), key=lambda kv: -abs(kv[1][1]))
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("substrate_authority", exc, action="said a crisis without the events that moved it")
        logger.warning(
            "SubstrateAuthority: neurochemical %s began (%s); recent measured changes to %s when applied: %s.",
            chem_state, "; ".join(constraints) or "no reading", channel, moved or "none recorded",
        )

    # ── Neurochemical feedback ───────────────────────────────────────

    def _neurochemical_feedback(self, decision: AuthorizationDecision,
                                 category: ActionCategory):
        """The substrate responds to its own decisions."""
        if self._neurochemical_ref is None:
            return
        try:
            if decision == AuthorizationDecision.BLOCK:
                self._neurochemical_ref.on_frustration(0.15)
            elif decision == AuthorizationDecision.ALLOW:
                self._neurochemical_ref.apply_chemical_event("authorized_action", ("dopamine", 0.03))
            elif decision == AuthorizationDecision.CONSTRAIN:
                self._neurochemical_ref.apply_chemical_event("authorized_action", ("norepinephrine", 0.05))
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("substrate_authority", exc)
            logger.debug("Neurochemical feedback failed: %s", exc)

    # ── Audit ────────────────────────────────────────────────────────

    def _record(self, verdict: SubstrateVerdict, content: str = "",
                source: str = "", category: ActionCategory = ActionCategory.RESPONSE,
                priority: float = 0.5):
        self._recent_verdicts.append(verdict)
        if len(self._recent_verdicts) > self._MAX_VERDICTS:
            self._recent_verdicts = self._recent_verdicts[-self._MAX_VERDICTS:]

        # Runtime audit trace — exact provenance fields from the original authorize() call
        try:
            from .authority_audit import get_audit
            get_audit().record_receipt(
                receipt_id=verdict.receipt_id,
                content=content[:80] if content else "",
                source=source,
                category=category.name if hasattr(category, 'name') else str(category),
                priority=priority,
                decision=verdict.decision.name,
                reason=verdict.reason,
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("substrate_authority", exc)
            logger.debug("Substrate authority audit record failed: %s", exc)

    def get_status(self) -> dict:
        return {
            "total_requests": self._total_requests,
            "allowed": self._allowed,
            "constrained": self._constrained,
            "blocked": self._blocked,
            "critical_passes": self._critical_passes,
            "block_rate": round(self._blocked / max(1, self._total_requests), 4),
            "current_field_coherence": round(self._get_field_coherence(), 4),
            "has_field": self._field_ref is not None,
            "has_somatic": self._somatic_ref is not None,
            "has_neurochemical": self._neurochemical_ref is not None,
        }

    def get_recent_blocks(self, n: int = 10) -> list[dict]:
        """Return recent BLOCK verdicts for audit."""
        blocks = [v for v in self._recent_verdicts if v.decision == AuthorizationDecision.BLOCK]
        return [
            {
                "timestamp": v.timestamp,
                "reason": v.reason,
                "field_coherence": round(v.field_coherence, 4),
                "somatic_approach": round(v.somatic_approach, 4),
                "neurochemical_state": v.neurochemical_state,
                "constraints": v.constraints,
            }
            for v in blocks[-n:]
        ]
