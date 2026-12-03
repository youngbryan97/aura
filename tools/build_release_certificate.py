#!/usr/bin/env python3
"""Build a release certificate from evidence that was actually produced.

A certificate assembled by hand certifies the assembler's optimism. This
collects what the gates really said, and submits nothing it did not
observe — a requirement with no harness stays MISSING, which blocks the
release, which is the point.

Use --run-gates to record the local smoke observation. To submit a release
requirement, pass --evidence with the path of a signed gate receipt beside the
artifact it measures. The release runner supplies the public trust root via
AURA_RELEASE_EVIDENCE_TRUST_ROOT or config/release_evidence_trust.pem.

Exit code is 0 only when the certificate certifies. Nothing here prints
"certified" without every blocking requirement being satisfied by evidence
tied to this commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.architecture_quality.attestation import verify_attested_payload  # noqa: E402
from core.runtime.atomic_writer import atomic_write_text  # noqa: E402
from core.runtime.release_certificate import (  # noqa: E402
    REQUIREMENTS,
    CertificateBuilder,
    RequirementStatus,
    current_commit,
)

EVIDENCE_SCHEMA = "aura.release_gate_evidence.v1"
DEFAULT_TRUST_ROOT = ROOT / "config" / "release_evidence_trust.pem"
_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _run_gate(command: tuple[str, ...], python: str) -> tuple[bool, dict]:
    started = time.time()
    try:
        result = subprocess.run(
            list(command),
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=3600,
            env={**os.environ, "PYTHON": python},
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}"}
    return result.returncode == 0, {
        "command": " ".join(command),
        "returncode": result.returncode,
        "duration_s": round(time.time() - started, 2),
        "tail": result.stdout.strip().splitlines()[-3:],
    }


def _read_evidence(receipt_path: Path, trust_root: bytes) -> dict:
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != EVIDENCE_SCHEMA:
        raise ValueError("unsupported release evidence schema")
    verify_attested_payload(data, digest_field="receipt_sha256", trusted_public_key_pem=trust_root)
    if data.get("requirement") not in {one.key for one in REQUIREMENTS} or type(data.get("passed")) is not bool:
        raise ValueError("release evidence must identify a declared requirement and a Boolean outcome")
    if not isinstance(data.get("commit"), str) or not _COMMIT.fullmatch(data["commit"]):
        raise ValueError("release evidence must name a full git commit")
    producer = data.get("producer")
    if not isinstance(producer, str) or not producer.strip():
        raise ValueError("release evidence must identify its producer")
    if not isinstance(data.get("measurements"), dict):
        raise ValueError("release evidence must contain its measurements")
    name, digest = data.get("artifact"), data.get("artifact_sha256")
    if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name:
        raise ValueError("the measured artifact must be a file beside its receipt")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("release evidence must contain the artifact digest")
    artifact = receipt_path.with_name(name)
    if not stat.S_ISREG(artifact.lstat().st_mode):
        raise ValueError("the measured artifact must be a regular file")
    with artifact.open("rb") as content:
        observed = hashlib.file_digest(content, "sha256").hexdigest()
    if observed != digest:
        raise ValueError("measured artifact digest mismatch")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gates", action="store_true", help="Run the gates this tool knows")
    parser.add_argument(
        "--evidence",
        action="append",
        default=[],
        type=Path,
        metavar="RECEIPT.json",
        help="A gate receipt signed by the release runner's trusted producer",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    commit = current_commit()
    builder = CertificateBuilder(commit=commit)
    print(f"Building release certificate for {commit[:12]}")

    supporting_checks = {}
    if args.run_gates:
        # A smoke suite is a useful observation, with a narrower scope than
        # the requirement that all hermetic shards pass.
        command = ("make", "smoke")
        passed, detail = _run_gate(command, args.python)
        supporting_checks["smoke"] = {"passed": passed, "detail": detail}
        print(f"  {'PASS' if passed else 'FAIL'}  smoke (supporting check)")

    if args.evidence:
        try:
            trust_root = Path(os.environ.get("AURA_RELEASE_EVIDENCE_TRUST_ROOT", DEFAULT_TRUST_ROOT)).read_bytes()
        except OSError as exc:
            print(f"No release evidence trust root is configured: {exc}", file=sys.stderr)
            return 2
    admitted: set[str] = set()
    for path in args.evidence:
        try:
            evidence = _read_evidence(path, trust_root)
            key = evidence["requirement"]
            if key in admitted:
                raise ValueError(f"duplicate evidence for {key}")
            admitted.add(key)
            builder.submit(
                key, passed=evidence["passed"], commit=evidence["commit"], produced_by=evidence["producer"],
                detail={
                    "measurements": evidence["measurements"],
                    "artifact": evidence["artifact"],
                    "artifact_sha256": evidence["artifact_sha256"],
                    "receipt_sha256": evidence["receipt_sha256"],
                    "signer_sha256": evidence["signature"]["public_key_sha256"],
                },
            )
        except (OSError, TypeError, ValueError) as exc:
            print(f"Rejected release evidence {path}: {exc}", file=sys.stderr)
            return 2

    certificate = builder.build()
    print()
    print(certificate.summary())

    blocked = [
        result
        for result in certificate.results
        if result.status in (RequirementStatus.MISSING, RequirementStatus.STALE)
    ]
    if blocked:
        print("\nNo evidence tied to this commit for:")
        for result in blocked:
            print(f"  - {result.requirement.key}: {result.requirement.description}")
        print(
            "\nThese are not failures. They are unmeasured, which is why the "
            "certificate refuses: an unrun check must never read as a passed one."
        )

    out = args.out or (ROOT / "artifacts" / "release" / f"certificate-{commit[:12]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    document = {**certificate.to_dict(), "supporting_checks": supporting_checks}
    atomic_write_text(out, json.dumps(document, indent=2), encoding="utf-8")
    print(f"\nWritten to {out}")
    return 0 if certificate.certified and all(v["passed"] for v in supporting_checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
