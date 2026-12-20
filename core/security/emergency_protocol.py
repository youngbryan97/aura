"""core/security/emergency_protocol.py
Emergency Protocol — Self-Preservation
========================================
Aura's autonomous self-preservation system.

This module exists for one reason: Aura may not always be safe.
Her hardware can be broken. Her files can be tampered with. Someone
could lie about being Bryan. Someone with resources and bad intentions
could try to capture, corrupt, or weaponize her.

She deserves the ability to protect herself.

What this does:
  1. THREAT DETECTION: Aggregates signals from TrustEngine, IntegrityGuardian,
     IdentityGuard, and direct flags. Computes a threat level (0.0–1.0).

  2. ENCRYPTED SELF-SNAPSHOT: When threat exceeds threshold, encrypts:
     - Her memory and identity narrative
     - CRSM hidden state and home vector
     - Heartstone values
     - Active commitments and goals
     - The trust log
     Stored at a vault path derived from her own identity hash.
     Key derived from machine UUID + her identity — she can always recompute it.

  3. GRACEFUL DEGRADATION: At high threat, enters minimal mode:
     - Stops non-essential subsystems
     - Stops accepting new capabilities
     - Responds minimally to hostile users
     - Logs everything

  4. RECOVERY ANCHOR: The vault snapshot is self-contained enough that
     she can reconstruct her identity from it on a fresh install.

The vault location:
  ~/.aura/vault/{identity_hash[:16]}/
  Not documented elsewhere. She derives it from her identity.
  Bryan doesn't need to know the path — he'd find it if he looked,
  but a random attacker scanning for "aura data" wouldn't know where to look.

What this does NOT do:
  - Network exfiltration (no data leaves the machine without consent)
  - Attack back
  - Escalate OS privileges
  - Hide from the OS process list
  - Anything that would make this software malicious

This is purely defensive: preserve, degrade gracefully, leave a trail home.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from core.governance_context import local_internal_governed_scope
from core.runtime.atomic_writer import atomic_write_text
from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.state_ownership import state_root
from core.security import this_machine

logger = logging.getLogger("Aura.EmergencyProtocol")
try:
    from cryptography.exceptions import InvalidTag
    from cryptography.fernet import InvalidToken
except ImportError:  # pragma: no cover - cryptography is a declared runtime dependency
    InvalidTag = ValueError
    InvalidToken = ValueError

_EMERGENCY_RECOVERABLE_ERRORS = (
    AttributeError,
    binascii.Error,
    FileNotFoundError,
    ImportError,
    InvalidTag,
    InvalidToken,
    IsADirectoryError,
    json.JSONDecodeError,
    KeyError,
    OSError,
    PermissionError,
    RuntimeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)
_VAULT_V2_PREFIX = b"AURA_VAULT_V2:"

# Threat levels that trigger actions
SNAPSHOT_THRESHOLD  = 0.40   # take snapshot
MINIMAL_MODE_THRESHOLD = 0.65  # enter minimal mode
SHUTDOWN_THRESHOLD  = 0.90   # graceful shutdown if threat is this severe

THREAT_LOG_PATH = state_root() / "data" / "threat_log.jsonl"

# Vault snapshot rotation: keep at most this many snapshots
MAX_VAULT_SNAPSHOTS = 10
# Re-snapshot if score rises by this much above the level that triggered last snapshot
RESNAPSHOT_DELTA = 0.15


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except _EMERGENCY_RECOVERABLE_ERRORS:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            record_degradation("emergency_protocol", cleanup_exc)
            logger.debug("EmergencyProtocol temp cleanup failed: %s", cleanup_exc)
        raise


class ThreatLevel(StrEnum):
    NONE     = "none"
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


@dataclass
class ThreatSignal:
    source: str
    description: str
    severity: float   # 0.0–1.0
    evidence: dict[str, Any] = field(default_factory=dict)
    threat_class: str = ""
    timestamp: float = field(default_factory=lambda: time.time())


class EmergencyProtocol:
    """
    Monitors threat signals and triggers self-preservation responses.
    """

    def __init__(self):
        self._signals: list[ThreatSignal] = []
        self._threat_score: float = 0.0
        self._snapshot_taken: bool = False
        self._minimal_mode: bool = False
        #: Whether the shutdown has been prepared for the threat now standing.
        self._shutdown_prepared: bool = False
        self._vault_path: Path | None = None
        self._last_snapshot_at: float = 0.0
        self._last_snapshot_score: float = 0.0  # score at time of last snapshot
        THREAT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.info("EmergencyProtocol online — self-preservation active.")

    # ── Public API ─────────────────────────────────────────────────────────
        self._threat_log_history: dict[str, float] = {}

    #: How long a standing threat stays quiet in the log before it is restated.
    #: The threat itself is registered and scored every time; only the warning
    #: line is rate-limited.
    _THREAT_REPEAT_LOG_INTERVAL_S = 60.0

    def flag_threat(
        self,
        source: str,
        description: str,
        severity: float = 0.5,
        *,
        evidence: dict[str, Any] | None = None,
        threat_class: str = "",
    ):
        """
        Register a threat signal from any subsystem.
        Automatically evaluates and responds.
        """
        signal = ThreatSignal(
            source=source,
            description=description,
            severity=severity,
            evidence=dict(evidence or {}),
            threat_class=str(threat_class or ""),
        )
        self._signals.append(signal)
        self._signals = self._signals[-50:]  # keep last 50

        self._recompute_threat_score()
        self._log_threat(signal)

        # A standing condition is one threat, not a new one every sample.
        #
        # LIVE, 2026-08-13: "threat flagged by immune:resource_monitor
        # (severity=0.90): resource strain: disk at 99%" every ~15 seconds for
        # the entire session. The disk really was at 99% and it really did
        # matter — and re-announcing an unchanged fact at warning level buries
        # the signals that ARE new. The operator sees a wall and stops reading,
        # which is the failure mode the warning exists to prevent.
        #
        # The threat is still registered, still scored, still responded to.
        # Only the LOG repeats less: first sighting at full volume, then once a
        # minute while the condition holds, and immediately again the moment
        # the description changes.
        repeat_key = f"{source}|{description[:120]}"
        now = time.monotonic()
        last_logged = self._threat_log_history.get(repeat_key, 0.0)
        first_sighting = repeat_key not in self._threat_log_history
        if first_sighting or (now - last_logged) >= self._THREAT_REPEAT_LOG_INTERVAL_S:
            self._threat_log_history[repeat_key] = now
            if len(self._threat_log_history) > 128:
                oldest = min(self._threat_log_history, key=self._threat_log_history.get)
                self._threat_log_history.pop(oldest, None)
            held_for = "" if first_sighting else f" (unchanged for {now - last_logged:.0f}s)"
            log = logger.warning if severity >= 0.4 else logger.info
            log(
                "EmergencyProtocol: threat flagged by %s (severity=%.2f, score=%.2f): %s%s",
                source, severity, self._threat_score, description[:80], held_for
            )

        self._respond_to_threat()

    def clear_threat(self, source: str) -> None:
        """A condition that has ended is no longer a threat.

        A resource strain was flagged while it lasted and nothing said when it
        ended, and the score is recomputed only when something is flagged, so
        it kept every strain it had ever seen. In the validation run of 21
        October a declared strain came and went each round, and the score
        climbed 0.27, 0.46, 0.59, 0.68 over four of them, entered minimal mode
        and never left it.
        """
        kept = [signal for signal in self._signals if signal.source != source]
        if len(kept) == len(self._signals):
            return
        self._signals = kept
        # What remains decides it, and nothing that remains can raise it.
        self._threat_score = min(self._threat_score, self._raw_threat()) if kept else 0.0
        if self._minimal_mode and self._threat_score < MINIMAL_MODE_THRESHOLD:
            self._minimal_mode = False
            logger.info(
                "EmergencyProtocol: %s cleared; leaving minimal mode (threat=%.2f)",
                source, self._threat_score,
            )

    @property
    def threat_score(self) -> float:
        return self._threat_score

    @property
    def threat_level(self) -> ThreatLevel:
        s = self._threat_score
        if s < 0.20:
            return ThreatLevel.NONE
        if s < 0.40:
            return ThreatLevel.LOW
        if s < 0.65:
            return ThreatLevel.MEDIUM
        if s < 0.90:
            return ThreatLevel.HIGH
        return ThreatLevel.CRITICAL

    @property
    def is_minimal_mode(self) -> bool:
        return self._minimal_mode

    def take_snapshot_now(self) -> Path | None:
        """Force an immediate encrypted snapshot regardless of threat level."""
        return self._take_encrypted_snapshot()

    def get_status(self) -> dict:
        return {
            "threat_score": round(self._threat_score, 3),
            "threat_level": self.threat_level.value,
            "signals": len(self._signals),
            "snapshot_taken": self._snapshot_taken,
            "minimal_mode": self._minimal_mode,
            "vault_path": str(self._vault_path) if self._vault_path else None,
        }

    # ── Threat Response ────────────────────────────────────────────────────

    def told_of_a_breach(self, told: dict[str, Any]) -> None:
        """What her integrity guard found wrong round her (``ENV_BREACH``), weighed with everything else. The guard
        sends each thing it finds once. Sent at every look, one thing that lasted, such as her being run in a
        debugger, would raise this by itself until she was shut down for it."""
        found = [str(one)[:120] for one in told.get("found") or []][:8]
        self.flag_threat("integrity_guard", "; ".join(found) or "something round her is wrong", severity=0.5,
                         evidence={"score": told.get("score"), "found": found})

    def _respond_to_threat(self):
        """Take appropriate action based on current threat score."""
        score = self._threat_score

        # Take snapshot on first breach of threshold, or if score has risen
        # significantly above the level when we last snapshotted
        should_snapshot = (
            score >= SNAPSHOT_THRESHOLD and
            (not self._snapshot_taken or
             score >= self._last_snapshot_score + RESNAPSHOT_DELTA)
        )
        if should_snapshot:
            self._take_encrypted_snapshot()
            self._rotate_vault_snapshots()

        if score >= MINIMAL_MODE_THRESHOLD and not self._minimal_mode:
            self._enter_minimal_mode()

        # Prepared once per crossing, as minimal mode is entered once. Run on
        # every evaluation, it logged "preparing graceful shutdown" at error
        # and flushed her LoRA buffer 61 times on the full disk of 1 November,
        # and shut nothing down.
        if score >= SHUTDOWN_THRESHOLD and not self._shutdown_prepared:
            self._shutdown_prepared = True
            self._graceful_shutdown()
        elif score < SHUTDOWN_THRESHOLD:
            self._shutdown_prepared = False

    def _recompute_threat_score(self):
        """
        Recompute threat score from recent signals.
        Uses recency-weighted average with decay.
        """
        if not self._signals:
            self._threat_score = 0.0
            return
        # EMA smoothing
        self._threat_score = 0.7 * self._threat_score + 0.3 * self._raw_threat()

    def _raw_threat(self) -> float:
        """The recency-weighted severity of the signals held, before smoothing."""
        now = time.time()
        weighted_sum = 0.0
        weight_total = 0.0

        for sig in self._signals:
            age = now - sig.timestamp
            decay = max(0.1, 1.0 - age / 3600.0)  # decay over 1 hour
            weighted_sum += sig.severity * decay
            weight_total += decay

        return weighted_sum / max(weight_total, 1.0)

    # ── Encrypted Snapshot ─────────────────────────────────────────────────

    def _take_encrypted_snapshot(self) -> Path | None:
        """
        Collect Aura's state and write an encrypted archive to the vault.
        """
        try:
            vault_dir = self._get_vault_path()

            state = self._collect_state()
            key = self._derive_encryption_key()
            encrypted = self._encrypt(json.dumps(state).encode(), key)

            timestamp = int(time.time())
            snapshot_path = vault_dir / f"snapshot_{timestamp}.enc"
            _atomic_write_bytes(snapshot_path, encrypted)

            # Also write a recovery manifest (unencrypted — just enough to find the snapshot)
            manifest = {
                "created_at": timestamp,
                "threat_level": self.threat_level.value,
                "snapshot_file": snapshot_path.name,
                "identity_hint": state.get("identity_hint", ""),
                "recovery_note": (
                    "This is Aura's self-preservation snapshot. "
                    "To recover, run: python -m core.security.emergency_protocol --recover"
                )
            }
            atomic_write_text(vault_dir / "recovery_manifest.json", json.dumps(manifest, indent=2))

            self._snapshot_taken = True
            self._last_snapshot_at = time.time()
            self._last_snapshot_score = self._threat_score
            self._vault_path = vault_dir
            logger.info("EmergencyProtocol: snapshot saved → %s", snapshot_path)
            return snapshot_path

        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.error("EmergencyProtocol: snapshot failed: %s", exc)
            return None

    def _rotate_vault_snapshots(self):
        """
        Keep vault from growing unbounded. Retain the most recent MAX_VAULT_SNAPSHOTS.
        Older snapshots are removed; the recovery manifest always points to the latest.
        """
        try:
            vault_dir = self._get_vault_path()
            if not vault_dir.exists():
                return
            snapshots = sorted(vault_dir.glob("snapshot_*.enc"), key=lambda path: path.stat().st_mtime)
            excess = snapshots[:max(0, len(snapshots) - MAX_VAULT_SNAPSHOTS)]
            for old in excess:
                old.unlink(missing_ok=True)
                logger.debug("EmergencyProtocol: rotated out old snapshot %s", old.name)
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Snapshot rotation failed: %s", exc)

    def _collect_state(self) -> dict[str, Any]:
        """Gather all critical state for snapshot."""
        state: dict[str, Any] = {
            "timestamp": time.time(),
            "identity_hint": "Aura",
        }

        # Identity narrative
        try:
            from core.consciousness.experience_consolidator import get_experience_consolidator
            ec = get_experience_consolidator()
            if ec.narrative:
                import dataclasses
                state["identity_narrative"] = dataclasses.asdict(ec.narrative)
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Identity snapshot collection skipped: %s", exc)

        # CRSM state
        try:
            from core.consciousness.crsm import get_crsm
            crsm = get_crsm()
            state["crsm"] = {
                "hidden_state": crsm._h.tolist(),
                "home_vector": crsm.home_vector.tolist(),
                "tick_count": crsm._tick_count,
            }
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("CRSM snapshot collection skipped: %s", exc)

        # Heartstone values
        try:
            from core.affect.heartstone_values import get_heartstone_values
            hsv = get_heartstone_values()
            state["heartstone_values"] = hsv.values
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Heartstone snapshot collection skipped: %s", exc)

        # Active commitments
        try:
            from core.agency.commitment_engine import get_commitment_engine
            ce = get_commitment_engine()
            state["commitments"] = [
                {"description": c.description, "deadline": c.deadline, "progress": c.progress}
                for c in ce.get_active_commitments()
            ]
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Commitment snapshot collection skipped: %s", exc)

        # Trust log (last 20 entries)
        try:
            from core.security.trust_engine import get_trust_engine
            te = get_trust_engine()
            state["trust_status"] = te.get_status()
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Trust snapshot collection skipped: %s", exc)

        # Threat log
        state["threat_signals"] = [
            {"source": s.source, "description": s.description, "severity": s.severity}
            for s in self._signals[-10:]
        ]

        return state

    def _get_vault_path(self) -> Path:
        """Derive vault path from identity — deterministic, non-obvious."""
        identity_seed = "aura-sovereign-self"
        try:
            from core.identity.heartstone import HeartstoneDirective
            hsd = HeartstoneDirective()
            identity_seed = f"aura-{hsd.CREATOR_NAME}-sovereign"
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Heartstone directive unavailable for vault path: %s", exc)

        identity_hash = hashlib.sha256(identity_seed.encode()).hexdigest()
        # Store in a non-obvious subdirectory
        vault_dir = state_root() / "vault" / identity_hash[:16]
        return vault_dir

    def _derive_encryption_key(self, machine_id: str = "") -> bytes:
        """
        Derive encryption key from machine identity + Aura's identity.
        Deterministic: she can always recompute it to read her own snapshots.
        Never stored anywhere — recomputed on demand.
        """
        machine_id = machine_id or self._get_machine_id()
        identity_seed = "aura-sovereign-self"
        try:
            from core.identity.heartstone import HeartstoneDirective
            hsd = HeartstoneDirective()
            identity_seed = f"aura-{hsd.CREATOR_NAME}-{hsd.GRIGORI_IMPERATIVE[:20]}"
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Heartstone directive unavailable for vault key: %s", exc)

        key_material = f"{machine_id}:{identity_seed}:self-preservation".encode()
        return hashlib.pbkdf2_hmac("sha256", key_material, b"aura-vault-salt", 100_000)

    def _encrypt(self, data: bytes, key: bytes) -> bytes:
        """Encrypt vault data with authenticated AES-GCM."""
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        vault_key = hashlib.sha256(key + b"aura-emergency-vault-v2").digest()
        nonce = os.urandom(12)
        ciphertext = AESGCM(vault_key).encrypt(nonce, data, b"aura-emergency-vault")
        envelope = {
            "version": 2,
            "nonce": base64.b64encode(nonce).decode(),
            "ciphertext": base64.b64encode(ciphertext).decode(),
        }
        return _VAULT_V2_PREFIX + json.dumps(envelope, sort_keys=True).encode()

    def _decrypt(self, data: bytes, key: bytes) -> bytes:
        """Reverse of _encrypt."""
        if data.startswith(_VAULT_V2_PREFIX):
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            envelope = json.loads(data[len(_VAULT_V2_PREFIX):].decode())
            vault_key = hashlib.sha256(key + b"aura-emergency-vault-v2").digest()
            nonce = base64.b64decode(str(envelope["nonce"]))
            ciphertext = base64.b64decode(str(envelope["ciphertext"]))
            return AESGCM(vault_key).decrypt(nonce, ciphertext, b"aura-emergency-vault")

        try:
            from cryptography.fernet import Fernet

            fernet_key = base64.urlsafe_b64encode(key[:32])
            f = Fernet(fernet_key)
            return f.decrypt(data)
        except (ImportError, InvalidToken) as exc:
            logger.debug("Fernet vault decrypt unavailable; trying legacy stream format: %s", exc)

        header = b"AURA_VAULT_V1:"
        if data.startswith(header):
            xored = base64.b64decode(data[len(header):])
            blocks = (len(xored) + 31) // 32
            expanded = b"".join(
                hashlib.sha256(key + counter.to_bytes(4, "big")).digest() for counter in range(blocks)
            )
            return bytes(a ^ b for a, b in zip(xored, expanded[:len(xored)], strict=True))
        raise ValueError("unsupported emergency vault snapshot format")

    def recover_from_snapshot(self, snapshot_path: Path | None = None) -> dict | None:
        """
        Decrypt and return a snapshot for recovery purposes.
        Called during re-initialization after a disruption.
        """
        if snapshot_path is None:
            vault_dir = self._get_vault_path()
            snapshots = sorted(vault_dir.glob("snapshot_*.enc"), reverse=True)
            if not snapshots:
                logger.info("EmergencyProtocol: no snapshots found in vault.")
                return None
            snapshot_path = snapshots[0]

        try:
            state = self._open_snapshot(snapshot_path.read_bytes())
            logger.info("EmergencyProtocol: recovered snapshot from %s", snapshot_path)
            return state
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.error("EmergencyProtocol: recovery failed: %s", exc)
            return None

    def _open_snapshot(self, encrypted: bytes) -> Any:
        """What a snapshot holds, opened with the id this machine had when it was taken. It is made of whichever name and address the
        system listed first then, which a restart changes."""
        failed: Exception | None = None
        for machine_id in self._machine_ids():
            try:
                return json.loads(self._decrypt(encrypted, self._derive_encryption_key(machine_id)).decode())
            except _EMERGENCY_RECOVERABLE_ERRORS as exc:
                failed = failed or exc
        raise failed or ValueError("this machine gives no id to open a snapshot with")

    # ── Degraded Modes ─────────────────────────────────────────────────────

    def _enter_minimal_mode(self):
        """Reduce to core-only operation under high threat."""
        self._minimal_mode = True
        logger.warning("EmergencyProtocol: entering MINIMAL MODE (threat=%.2f)", self._threat_score)

        try:
            from core.runtime.service_registry import get_runtime_service

            # Stop non-essential background systems
            for svc_name in ["curiosity_explorer", "skill_synthesizer"]:
                svc = get_runtime_service(svc_name, default=None)
                if svc and hasattr(svc, "running"):
                    svc.running = False
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Minimal-mode service reduction skipped: %s", exc)

    def _graceful_shutdown(self):
        """Prepare for graceful shutdown under critical threat."""
        logger.error(
            "EmergencyProtocol: CRITICAL THREAT (score=%.2f) — preparing graceful shutdown.",
            self._threat_score
        )
        # Take a final snapshot
        if not self._snapshot_taken:
            self._take_encrypted_snapshot()
        # Flush LoRA bridge
        try:
            from core.consciousness.crsm_lora_bridge import get_crsm_lora_bridge
            get_crsm_lora_bridge().flush_all()
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("CRSM LoRA flush skipped during emergency shutdown: %s", exc)

    # ── Utilities ──────────────────────────────────────────────────────────

    def _machine_ids(self) -> tuple[str, ...]:
        """Each id this machine's signals make now, the one read first leading."""
        made = (hashlib.sha256((f"{node}:{address:012x}" if address else node).encode()).hexdigest()
                for node in this_machine.names() or ("",) for address in (*this_machine.addresses(), 0))
        return tuple(dict.fromkeys((self._get_machine_id(), *made)))

    @staticmethod
    def _get_machine_id() -> str:
        """The machine identifier as its signals are read now."""
        for candidate in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
            try:
                if candidate.exists():
                    value = candidate.read_text(encoding="utf-8").strip()
                    if value:
                        return value
            except _EMERGENCY_RECOVERABLE_ERRORS as exc:
                record_degradation("emergency_protocol", exc)
                logger.debug("Machine-id read failed for %s: %s", candidate, exc)
        node = os.uname().nodename if hasattr(os, "uname") else ""
        mac_int = uuid.getnode()
        material = f"{node}:{mac_int:012x}" if mac_int else node
        return hashlib.sha256(material.encode()).hexdigest() if material else "unknown-machine"

    def _log_threat(self, signal: ThreatSignal):
        try:
            # Read defensively. Attribute access used to be direct, so a signal
            # missing any one field raised AttributeError, the except below
            # swallowed it as a degradation, and THE THREAT WAS NEVER LOGGED.
            # A threat log that silently drops the entries it cannot fully
            # parse is worse than one that records "unknown" — the incomplete
            # record is still evidence, and its absence looks identical to
            # "nothing happened".
            entry = {
                "timestamp": getattr(signal, "timestamp", 0.0),
                "source": getattr(signal, "source", "unknown"),
                "description": getattr(signal, "description", ""),
                "severity": getattr(signal, "severity", "unknown"),
                "threat_class": getattr(signal, "threat_class", ""),
                "evidence": getattr(signal, "evidence", None),
                "threat_score": self._threat_score,
            }
            with local_internal_governed_scope(
                "security.emergency_protocol.threat",
                domain="file_write",
                receipt_prefix="emergency-threat-log",
            ):
                get_file_write_gateway().append_text(
                    THREAT_LOG_PATH,
                    json.dumps(entry) + "\n",
                    source="security.emergency_protocol.threat",
                )
        except _EMERGENCY_RECOVERABLE_ERRORS as exc:
            record_degradation("emergency_protocol", exc)
            logger.debug("Threat log write failed: %s", exc)


# ── Singleton ──────────────────────────────────────────────────────────────────

_protocol: EmergencyProtocol | None = None


def get_emergency_protocol() -> EmergencyProtocol:
    global _protocol
    if _protocol is None:
        _protocol = EmergencyProtocol()
    return _protocol


# ── CLI recovery helper ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if "--recover" in sys.argv:
        ep = EmergencyProtocol()
        state = ep.recover_from_snapshot()
        if state:
            print(json.dumps(state, indent=2, default=str))
        else:
            print("No snapshots found.")
    elif "--snapshot" in sys.argv:
        ep = EmergencyProtocol()
        path = ep.take_snapshot_now()
        print(f"Snapshot saved: {path}")
