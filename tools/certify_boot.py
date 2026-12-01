#!/usr/bin/env python3
"""Aura Canonical Boot Certification Utility.

Boots Aura in headless/certified mode, executes boot probes, verifies
service container health and ownership, and writes all six certification manifests.

Everything it writes was measured in the boot it ran. Until 1 December 2026 its
trace was made up (each service "woken" at the start plus 0.2 seconds, on a clock
its last line did not use), its governance coverage was 100% wherever two
services were registered, and a gateway counted as online when a different
service was. Each gateway is now looked for under the name it is registered by;
coverage is the share of governed kinds of action whose gateway is there; and the
trace is what her own tracer recorded during the boot, with this tool's readings,
each at the time it was taken.
"""

import os
import sys
import time
import json
import logging
from pathlib import Path

# Insert project root into path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: The headless, certified mode the boot runs in: set when it runs, not when this file is imported.
HEADLESS = {
    "AURA_MODE": "live",
    "AURA_STRICT_RUNTIME": "1",
    "AURA_FOREGROUND_ONLY": "1",
    "AURA_SAFE_BOOT_DESKTOP": "1",
    "AURA_EAGER_CORTEX_WARMUP": "0",
    "AURA_DEFERRED_CORTEX_PREWARM": "0",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Aura.BootCertifier")

#: Each gateway the certificate asks for, by the service it is registered as; and those allowed to be off.
GATEWAYS = {
    "UnifiedWill": "unified_will",
    "AuthorityGateway": "authority_gateway",
    "MemoryGateway": "memory_write_gateway",
    "StateMutationGateway": "state_repository",
    "ToolExecutionGateway": "capability_engine",
    "InferenceBackend": "llm_router",
    "Substrate": "liquid_substrate",
    "Workspace": "aura_workspace",
}
MAY_BE_OFF = frozenset({"Substrate", "Workspace"})
#: Each kind of governed action and what it is to pass through: services by name, modules as "module:<name>". A kind
#: with nothing named here is not covered, and is said to be.
GOVERNED = {
    "tool_execution": ("authority_gateway", "capability_engine"),
    "memory_writes": ("memory_write_gateway",),
    "state_mutations": ("state_repository",),
    "file_writes": ("module:core.runtime.file_write_gateway",),
    "network_calls": ("module:core.runtime.network_gateway",),
    "self_modification": (),
}


def gateways_online(initialized: set[str]) -> dict[str, bool]:
    """Whether each gateway's own service is registered and initialized."""
    return {gateway: service in initialized for gateway, service in GATEWAYS.items()}


def governance_coverage(initialized: set[str]) -> dict:
    """For each governed kind of action, whether all it is to pass through is there at boot; and the share that is.
    What this does not measure: whether every action of that kind does pass through it."""
    import importlib.util

    def there(gate: str) -> bool:
        if gate.startswith("module:"):
            return importlib.util.find_spec(gate.split(":", 1)[1]) is not None
        return gate in initialized

    kinds = {kind: {"through": list(gates), "there": bool(gates) and all(there(g) for g in gates)}
             for kind, gates in GOVERNED.items()}
    covered = sum(1 for k in kinds.values() if k["there"])
    return {"kinds": kinds, "covered": covered, "of": len(kinds),
            "coverage_percentage": round(100.0 * covered / len(kinds), 1),
            "measures": "a gateway registered and initialized at boot for each kind of governed action",
            "does_not_measure": "whether every action of that kind passes through its gateway",
            "no_gateway_named": [kind for kind, gates in GOVERNED.items() if not gates]}


def trace_of_the_boot(events: list, began_us: float, ended_us: float, readings: list) -> list:
    """The boot as recorded: her tracer's events inside the boot's window (their own times, microseconds on the
    tracer's clock), then this tool's readings, each at the time it was taken on that clock."""
    inside = [dict(e, source="her tracer") for e in events
              if isinstance(e, dict) and e.get("ph") != "M" and began_us <= float(e.get("ts", -1)) <= ended_us]
    return sorted(inside, key=lambda e: float(e["ts"])) + [dict(r, source="this certification") for r in readings]


CERTIFY_BOOT_RECOVERABLE_ERRORS = (
    AttributeError,
    ImportError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


async def run_certification():
    print("")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║            AURA CANONICAL BOOT CERTIFICATION                 ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print("")

    os.environ.update(HEADLESS)
    # Import dependencies
    from core.container import ServiceContainer
    from core.runtime.mode import get_mode, mode_context
    from core.runtime.runtime_manifest import build_runtime_manifest
    from core.runtime.errors import get_degradation_tracker
    from aura_main import boot_aura_runtime

    out_dir = PROJECT_ROOT / "artifacts" / "certification" / "latest"
    out_dir.mkdir(parents=True, exist_ok=True)

    from core.observability.trace_events import get_tracer

    print("Booting headless Aura runtime...")
    tracer = get_tracer()
    began_wall, began_us = time.time(), time.perf_counter() * 1e6
    start_time = time.monotonic()
    
    try:
        orchestrator = await boot_aura_runtime(
            profile="live",
            ready_label="CertifiedBoot",
            readiness_context="certification_boot",
            artifact_root=out_dir
        )
    except CERTIFY_BOOT_RECOVERABLE_ERRORS as exc:
        print(f"CRITICAL: Aura failed to boot: {exc}")
        return False

    uptime = time.monotonic() - start_time
    ended_wall, ended_us = time.time(), time.perf_counter() * 1e6
    print(f"Aura booted successfully in {uptime:.2f}s.")

    # 1. Collect Registry & Services Status
    statuses = ServiceContainer.get_all_subsystem_statuses()
    with ServiceContainer._lock:
        items = list(ServiceContainer._services.items())

    # Build Service Manifest Payload
    services_list = []
    unowned_count = 0
    for name, desc in sorted(items, key=lambda x: x[0]):
        owner = getattr(desc, "owner", "unknown")
        registered_by = getattr(desc, "registered_by", "unknown")
        required_for = getattr(desc, "required_for", "general utility")
        policy = getattr(desc, "failure_policy", "degrade_with_receipt")
        
        if owner == "unknown" or registered_by == "unknown":
            unowned_count += 1
            
        services_list.append({
            "service": name,
            "owner": owner,
            "registered_by": registered_by,
            "required_for": required_for,
            "failure_policy": policy,
            "initialized": desc.initialized,
            "status": statuses.get(name, "unknown")
        })

    read_us, read_wall = time.perf_counter() * 1e6, time.time()

    # 2. Verify Gateways Online: each by its own service, registered and initialized.
    initialized = {name for name, desc in items if getattr(desc, "initialized", False)}
    gateways = gateways_online(initialized)
    coverage = governance_coverage(initialized)

    # Verify pass criteria
    mode = get_mode()
    tracker = get_degradation_tracker()
    critical_degradations = tracker.count("container", "critical") + tracker.count("container", "degraded")
    
    print("\nChecking Pass Criteria:")
    passed_gateways = []
    failed_gateways = []
    allowed_offline = []
    for g, online in gateways.items():
        symbol = "ok" if online else "failed"
        status_str = "online" if online else "offline"
        print(f"  {symbol} {g}: {status_str}")
        if online:
            passed_gateways.append(g)
        elif g in MAY_BE_OFF:  # allowed to be off, and said to be off, not listed as passed
            allowed_offline.append(g)
        else:
            failed_gateways.append(g)

    # Unknown mode check
    unknown_mode = mode.value == "unknown"
    print(f"  Mode: {mode.value} (unknown: {unknown_mode})")

    # Critical degradation check
    print(f"  Critical Degradations: {critical_degradations}")
    print(f"  Unowned Services: {unowned_count}")

    cert_passed = (
        len(failed_gateways) == 0
        and critical_degradations == 0
        and unowned_count == 0
        and not unknown_mode
    )

    verdict = "PASS" if cert_passed else "FAIL"
    symbol = "SUCCESS" if cert_passed else "FAILURE"
    print(f"\n{symbol} Certification Verdict: {verdict}")

    # Build files
    boot_certificate = {
        "verdict": verdict,
        "timestamp": time.time(),
        "uptime_seconds": uptime,
        "runtime_mode": mode.value,
        "passed_gateways": passed_gateways,
        "allowed_offline_gateways": allowed_offline,
        "failed_gateways": failed_gateways,
        "governance_coverage_percentage": coverage["coverage_percentage"],
        "critical_degradation_count": critical_degradations,
        "unowned_service_count": unowned_count,
        "unknown_runtime_mode": unknown_mode,
        "pass_criteria_satisfied": cert_passed
    }

    # Write BOOT_CERTIFICATE.json & BOOT_RECEIPT.json
    Path(out_dir / "BOOT_CERTIFICATE.json").write_text(json.dumps(boot_certificate, indent=2))
    Path(out_dir / "BOOT_RECEIPT.json").write_text(json.dumps(boot_certificate, indent=2))

    # Write SERVICE_MANIFEST.json
    Path(out_dir / "SERVICE_MANIFEST.json").write_text(json.dumps({
        "timestamp": time.time(),
        "services": services_list,
        "unowned_count": unowned_count
    }, indent=2))

    # Write CAPABILITY_MANIFEST.json
    capability_manifest = {
        "timestamp": time.time(),
        "runtime_mode": mode.value,
        "mode_capabilities": mode_context(),
        "gateways": gateways
    }
    Path(out_dir / "CAPABILITY_MANIFEST.json").write_text(json.dumps(capability_manifest, indent=2))

    # Write GOVERNANCE_MANIFEST.json & GOVERNANCE_COVERAGE.json
    gov_manifest = {
        "timestamp": time.time(),
        "governed_actions": list(GOVERNED),
        "gateway_active": gateways["UnifiedWill"] and gateways["AuthorityGateway"],
        "coverage_percentage": coverage["coverage_percentage"],
        "evidence_ledger": "CLAIMS_MATRIX.md"
    }
    Path(out_dir / "GOVERNANCE_MANIFEST.json").write_text(json.dumps(gov_manifest, indent=2))
    Path(out_dir / "GOVERNANCE_COVERAGE.json").write_text(json.dumps({"timestamp": time.time(), **coverage}, indent=2))

    # Write DEGRADATION_REPORT.json
    degradation_report = {
        "timestamp": time.time(),
        "status": tracker.status(),
        "critical_degradation_count": critical_degradations,
        "degradations_logged": [
            {
                "subsystem": r.subsystem,
                "severity": r.severity,
                "error": r.error_message,
                "action": r.action,
                "timestamp": r.timestamp
            }
            for r in tracker.recent(limit=100)
        ]
    }
    Path(out_dir / "DEGRADATION_REPORT.json").write_text(json.dumps(degradation_report, indent=2))

    # Write RUNTIME_TRACE.jsonl: what her tracer recorded during the boot, and what this tool read, each when it was.
    readings = [{"ts": began_us, "wall_time": began_wall, "event": "boot_started", "mode": mode.value},
                {"ts": ended_us, "wall_time": ended_wall, "event": "boot_returned", "seconds": uptime},
                *({"ts": read_us, "wall_time": read_wall, "event": "service_status_read", "service": one["service"],
                   "status": one["status"], "initialized": one["initialized"]} for one in services_list),
                {"ts": time.perf_counter() * 1e6, "wall_time": time.time(), "event": "verdict", "verdict": verdict}]
    recorded = tracer.to_trace_json().get("traceEvents", [])
    trace_path = out_dir / "RUNTIME_TRACE.jsonl"
    with open(trace_path, "w", encoding="utf-8") as f:
        for line in trace_of_the_boot(recorded, began_us, ended_us, readings):
            f.write(json.dumps(line, default=str) + "\n")

    print(f"\nAll six certification files written to {out_dir}:")
    print("  - BOOT_CERTIFICATE.json (BOOT_RECEIPT.json)")
    print("  - SERVICE_MANIFEST.json")
    print("  - CAPABILITY_MANIFEST.json")
    print("  - GOVERNANCE_MANIFEST.json (GOVERNANCE_COVERAGE.json)")
    print("  - DEGRADATION_REPORT.json")
    print("  - RUNTIME_TRACE.jsonl")
    print("")

    # Clean shutdown
    try:
        from core.container import ServiceContainer
        await ServiceContainer.shutdown()
    except CERTIFY_BOOT_RECOVERABLE_ERRORS as shutdown_exc:
        logger.debug("Shutdown coordinator finished: %s", shutdown_exc)

    return cert_passed



if __name__ == "__main__":
    import asyncio
    success = asyncio.run(run_certification())
    sys.exit(0 if success else 1)
