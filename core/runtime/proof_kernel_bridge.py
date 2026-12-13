"""Live bridge from Aura runtime state into the standalone proof kernel.

The proof kernel stays honest about its claim scope, but it is no longer a
synthetic sidecar only. This bridge samples live runtime evidence, runs the
same homeostasis/global-workspace primitives when available, and registers a
receipt-like snapshot that activation audit can verify.
"""
from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.resource_observation import get_resource_observer

_PROOF_KERNEL_BRIDGE_ERRORS = (
    AttributeError,
    ConnectionError,
    ImportError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


@dataclass
class ProofKernelRuntimeSnapshot:
    generated_at: float
    live_inputs: dict[str, Any]
    proof_metrics: dict[str, Any]
    claim_scope: dict[str, list[str]]
    active: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProofKernelBridge:
    """Runs bounded proof-kernel probes over live Aura runtime evidence."""

    def __init__(self) -> None:
        self.last_snapshot: ProofKernelRuntimeSnapshot | None = None

    async def sample(self) -> ProofKernelRuntimeSnapshot:
        live_inputs = await asyncio.to_thread(self._collect_live_inputs)
        errors: list[str] = []
        proof_metrics: dict[str, Any] = {}
        try:
            kernel = self._load_kernel()
            observed_signals = {
                name: reading
                for name, reading in (
                    ("health_error_rate", live_inputs["degradation_pressure"]),
                    ("resource_anxiety", live_inputs["resource_pressure"]),
                    ("thermal_load", live_inputs["thermal_pressure"]),
                    ("sovereignty_score", live_inputs["governance_score"]),
                )
                if reading is not None
            }
            signals = kernel.ExternalSignals(**observed_signals)
            proof_metrics["assumed_signals"] = {
                name: value for name, value in asdict(signals).items() if name not in observed_signals
            }
            homeostasis = kernel.HomeostasisEngine()
            proof_metrics["homeostasis"] = await homeostasis.pulse(signals)
            workspace = kernel.GlobalWorkspace()
            await workspace.submit(
                kernel.CognitiveCandidate(
                    content="runtime evidence sample",
                    source="proof_kernel_bridge",
                    priority=max(0.2, 1.0 - signals.health_error_rate),
                    content_type=kernel.ContentType.META,
                )
            )
            winner = await workspace.run_competition()
            proof_metrics["workspace"] = workspace.get_snapshot()
            proof_metrics["winner_source"] = winner.source if winner else None
        except _PROOF_KERNEL_BRIDGE_ERRORS as exc:
            record_degradation("proof_kernel_bridge", exc, severity="warning", action="reported bridge snapshot as degraded")
            errors.append(f"{type(exc).__name__}: {exc}")

        snapshot = ProofKernelRuntimeSnapshot(
            generated_at=time.time(),
            live_inputs=live_inputs,
            proof_metrics=proof_metrics,
            claim_scope={
                "supports": [
                    "live runtime evidence is sampled",
                    "homeostatic and attention proxies are computed over live inputs",
                    "activation audit can prove the bridge is registered",
                ],
                "does_not_support": [
                    "proof of subjective experience",
                    "LLM-final proof obligations",
                    "environment mastery by itself",
                ],
            },
            active=not errors and bool(proof_metrics),
            errors=errors,
        )
        self.last_snapshot = snapshot
        return snapshot

    def status(self) -> dict[str, Any]:
        if self.last_snapshot is None:
            return {"active": False, "reason": "not_sampled"}
        return self.last_snapshot.to_dict()

    @staticmethod
    def _load_kernel() -> Any:
        try:
            import aura_operational_cognition as kernel  # type: ignore

            return kernel
        except (ImportError, AttributeError, RuntimeError):
            root = Path(__file__).resolve().parents[2] / "proof_kernel" / "src"
            if root.exists() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
            import aura_operational_cognition as kernel  # type: ignore

            return kernel

    @staticmethod
    def _collect_live_inputs() -> dict[str, Any]:
        inputs: dict[str, Any] = {
            "degradation_pressure": None,
            "resource_pressure": None,
            "thermal_pressure": None,
            "governance_score": None,
        }
        try:
            from core.runtime.errors import get_degradation_tracker

            recent = get_degradation_tracker().recent(limit=50)
            critical = sum(1 for rec in recent if rec.severity == "critical")
            degraded = sum(1 for rec in recent if rec.severity in {"degraded", "warning"})
            inputs["degradation_pressure"] = min(1.0, (critical * 0.2 + degraded * 0.05))
        except _PROOF_KERNEL_BRIDGE_ERRORS as exc:
            record_degradation("proof_kernel_bridge", exc, severity="debug", action="omitted degradation pressure")
        observer = get_resource_observer()
        try:
            memory = observer.memory(include_process_tree=False)
            inputs["memory_observation"] = memory.to_dict()
            if memory.available and memory.total_bytes > 0 and 0.0 <= memory.percent <= 100.0:
                inputs["resource_pressure"] = memory.percent / 100.0
        except _PROOF_KERNEL_BRIDGE_ERRORS as exc:
            record_degradation("proof_kernel_bridge", exc, severity="debug", action="omitted memory pressure")
        try:
            thermal = observer.thermal()
            inputs["thermal_observation"] = thermal.to_dict()
            if not thermal.blind and 0 <= thermal.level <= 3:
                inputs["thermal_pressure"] = thermal.level / 3.0
        except _PROOF_KERNEL_BRIDGE_ERRORS as exc:
            record_degradation("proof_kernel_bridge", exc, severity="debug", action="omitted thermal pressure")
        return inputs


_bridge: ProofKernelBridge | None = None


def get_proof_kernel_bridge() -> ProofKernelBridge:
    global _bridge
    if _bridge is None:
        _bridge = ProofKernelBridge()
    return _bridge


async def start_proof_kernel_bridge() -> ProofKernelBridge:
    bridge = get_proof_kernel_bridge()
    await asyncio.wait_for(bridge.sample(), timeout=5.0)
    try:
        from core.container import ServiceContainer

        ServiceContainer.register_instance("proof_kernel_bridge", bridge, required=False)
    except (ImportError, AttributeError, RuntimeError) as exc:
        record_degradation("proof_kernel_bridge", exc, severity="debug", action="sampled but did not register")
    return bridge


__all__ = [
    "ProofKernelBridge",
    "ProofKernelRuntimeSnapshot",
    "get_proof_kernel_bridge",
    "start_proof_kernel_bridge",
]
