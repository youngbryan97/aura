"""A release is what it is known to survive, not what happened to be green.

"The current checkout worked during this run" and "this release survives
its declared operating envelope" are different claims, and only the second
is worth shipping on. A green suite says nothing about the 64GB profile,
long conversations, model death and reload, or upgrade and rollback.

The defining behaviour under test is REFUSAL. A requirement with no
evidence must block, never quietly count as satisfied — this codebase's
recurring defect is the absence of a check reported as a passed check, and
a release certificate is where that would do the most damage.
"""
from __future__ import annotations

import pytest

from core.runtime.release_certificate import (
    REQUIREMENTS,
    CertificateBuilder,
    RequirementStatus,
    load_certificate,
    write_certificate_async,
)


def _complete(commit: str = "abc123def456") -> CertificateBuilder:
    builder = CertificateBuilder(commit=commit)
    for requirement in REQUIREMENTS:
        builder.submit(requirement.key, passed=True, produced_by="harness")
    return builder


# --------------------------------------------------------------- the refusal


def test_a_certificate_with_no_evidence_refuses():
    certificate = CertificateBuilder(commit="abc123").build()
    assert not certificate.certified
    assert all(
        result.status is RequirementStatus.MISSING for result in certificate.results
    )


def test_missing_evidence_is_never_silently_satisfied():
    """Every blocking requirement must be individually accounted for."""
    certificate = CertificateBuilder(commit="abc123").build()
    blocking = {r.key for r in REQUIREMENTS if r.blocking}
    named = {r.requirement.key for r in certificate.blocking_failures}
    assert named == blocking


@pytest.mark.parametrize("omitted", [r.key for r in REQUIREMENTS if r.blocking])
def test_omitting_any_single_requirement_blocks_the_release(omitted):
    """No requirement is inferred from its neighbours passing."""
    builder = CertificateBuilder(commit="abc123")
    for requirement in REQUIREMENTS:
        if requirement.key != omitted:
            builder.submit(requirement.key, passed=True, produced_by="harness")
    certificate = builder.build()
    assert not certificate.certified
    assert omitted in {r.requirement.key for r in certificate.blocking_failures}


def test_a_fully_evidenced_build_certifies():
    """The control: certification must be reachable, or this only ever says no."""
    certificate = _complete().build()
    assert certificate.certified
    assert certificate.summary().startswith("CERTIFIED")


def test_a_failed_requirement_blocks_just_as_hard_as_a_missing_one():
    builder = _complete()
    builder.submit("memory_ceiling", passed=False, produced_by="soak")
    assert not builder.build().certified


def test_failed_and_missing_stay_distinguishable():
    """'We looked and it broke' and 'we did not look' need different responses."""
    builder = CertificateBuilder(commit="abc123")
    builder.submit("memory_ceiling", passed=False, produced_by="soak")
    statuses = {r.requirement.key: r.status for r in builder.build().results}
    assert statuses["memory_ceiling"] is RequirementStatus.FAILED
    assert statuses["chaos_injection"] is RequirementStatus.MISSING


# ---------------------------------------------------------------- staleness


def test_evidence_from_another_commit_is_stale_not_valid():
    """A shard result from forty commits ago is not evidence about this build."""
    builder = CertificateBuilder(commit="new-commit")
    for requirement in REQUIREMENTS:
        builder.submit(
            requirement.key, passed=True, commit="old-commit", produced_by="harness"
        )
    certificate = builder.build()
    assert not certificate.certified
    assert all(r.status is RequirementStatus.STALE for r in certificate.results)


def test_an_unidentifiable_build_can_never_be_certified():
    """Unknown commit means nothing can be tied to it."""
    builder = CertificateBuilder(commit="unknown")
    for requirement in REQUIREMENTS:
        builder.submit(requirement.key, passed=True, produced_by="harness")
    assert not builder.build().certified


def test_the_stale_note_names_both_commits():
    # Real 40-char hashes: the note shows the first 12 of each, so a test
    # using short stand-ins would be asserting against the truncation
    # rather than against the message.
    new_commit = "a" * 40
    old_commit = "b" * 40
    builder = CertificateBuilder(commit=new_commit)
    builder.submit("hermetic_shards", passed=True, commit=old_commit)
    result = next(
        r for r in builder.build().results if r.requirement.key == "hermetic_shards"
    )
    assert old_commit[:12] in result.note
    assert new_commit[:12] in result.note


# ------------------------------------------------------------------ waivers


def test_a_waiver_requires_a_reason_and_a_named_person():
    """An anonymous waiver is a requirement quietly deleted."""
    builder = _complete()
    with pytest.raises(ValueError, match="reason"):
        builder.waive("chaos_injection", reason="", waived_by="bryan")
    with pytest.raises(ValueError, match="named person"):
        builder.waive("chaos_injection", reason="no chaos harness yet", waived_by="")


def test_a_properly_attributed_waiver_unblocks_and_is_recorded():
    builder = CertificateBuilder(commit="abc123")
    for requirement in REQUIREMENTS:
        if requirement.key != "chaos_injection":
            builder.submit(requirement.key, passed=True, produced_by="harness")
    builder.waive("chaos_injection", reason="no chaos harness yet", waived_by="bryan")
    certificate = builder.build()
    assert certificate.certified
    waived = next(
        r for r in certificate.results if r.requirement.key == "chaos_injection"
    )
    assert waived.status is RequirementStatus.WAIVED
    assert "bryan" in waived.note


# ------------------------------------------------------------------- misuse


def test_evidence_for_an_undeclared_requirement_is_refused():
    """A certificate paddable with irrelevant evidence certifies nothing."""
    with pytest.raises(KeyError):
        CertificateBuilder(commit="abc123").submit("something_i_made_up", passed=True)


def test_a_truthy_string_is_not_a_result():
    with pytest.raises(TypeError):
        CertificateBuilder(commit="abc123").submit("hermetic_shards", passed="yes")


def test_waiving_an_undeclared_requirement_is_refused():
    with pytest.raises(KeyError):
        CertificateBuilder(commit="abc123").waive(
            "invented", reason="r", waived_by="bryan"
        )


# ------------------------------------------------------------------ the artifact


def test_the_certificate_says_why_it_refused():
    certificate = CertificateBuilder(commit="abc123").build()
    summary = certificate.summary()
    assert summary.startswith("NOT CERTIFIED")
    assert "missing" in summary


def test_the_certificate_names_the_runtime_that_built_it():
    payload = _complete().build().to_dict()
    assert payload["runtime"]["runtime_instance_id"]
    assert payload["runtime"]["runtime_profile"] == "test"


def test_the_certificate_is_serializable_and_carries_its_reasoning():
    import json

    payload = _complete().build().to_dict()
    json.dumps(payload)
    assert len(payload["requirements"]) == len(REQUIREMENTS)
    assert all("status" in entry for entry in payload["requirements"])
    assert all("produced_by" in entry for entry in payload["requirements"])


def test_the_envelope_covers_more_than_the_test_suite():
    """Raw test count was never the remaining maturity problem."""
    keys = {requirement.key for requirement in REQUIREMENTS}
    for expected in (
        "conversation_soak",
        "contention_soak",
        "memory_ceiling",
        "worker_cancellation",
        "model_death_reload",
        "install_upgrade_rollback",
        "no_blank_responses",
        "learning_evidence",
    ):
        assert expected in keys


@pytest.fixture
def signed_gate_receipt(tmp_path):
    import hashlib
    import json

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from core.architecture_quality.attestation import attest_payload
    from tools.build_release_certificate import EVIDENCE_SCHEMA

    key = Ed25519PrivateKey.generate()
    trust = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    signer = tmp_path / "signer.pem"
    signer.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    artifact = tmp_path / "soak.log"
    artifact.write_bytes(b"Measured 200 turns; recorded 200 completed replies.\n")
    data = attest_payload({
        "schema": EVIDENCE_SCHEMA,
        "commit": "a" * 40,
        "requirement": "conversation_soak",
        "passed": True,
        "producer": "isolated conversation soak",
        "measurements": {"completed_turns": 200},
        "artifact": artifact.name,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }, digest_field="receipt_sha256", signing_key_path=signer)
    receipt = tmp_path / "soak.json"
    receipt.write_text(json.dumps(data))
    return receipt, artifact, trust


def test_release_evidence_requires_both_signer_and_artifact(signed_gate_receipt):
    import json

    from tools.build_release_certificate import _read_evidence

    receipt, artifact, trust = signed_gate_receipt
    assert _read_evidence(receipt, trust)["measurements"] == {"completed_turns": 200}
    data = json.loads(receipt.read_text())
    receipt.write_text(json.dumps({**data, "commit": "b" * 40}))
    with pytest.raises(ValueError, match="attestation mismatch"):
        _read_evidence(receipt, trust)
    receipt.write_text(json.dumps(data))
    artifact.write_bytes(b"Substituted unverified artifact.")
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        _read_evidence(receipt, trust)


def test_release_cli_keeps_smoke_separate_and_binds_the_receipt_revision(tmp_path, monkeypatch, signed_gate_receipt):
    import json
    import sys

    from tools import build_release_certificate as cli

    receipt, _artifact, trust = signed_gate_receipt
    trust_path = tmp_path / "trust.pem"
    trust_path.write_bytes(trust)
    monkeypatch.setenv("AURA_RELEASE_EVIDENCE_TRUST_ROOT", str(trust_path))
    monkeypatch.setattr(cli, "current_commit", lambda: "b" * 40)
    monkeypatch.setattr(cli, "_run_gate", lambda *_args: (True, {"returncode": 0}))
    out = tmp_path / "certificate.json"
    monkeypatch.setattr(sys, "argv", ["certify", "--run-gates", "--evidence", str(receipt), "--out", str(out)])
    assert cli.main() == 1
    payload = json.loads(out.read_text())
    assert payload["supporting_checks"]["smoke"]["passed"]
    assert not payload["certified"]
    results = {v["key"]: v for v in payload["requirements"]}
    assert results["hermetic_shards"]["status"] == "missing"
    assert results["conversation_soak"]["status"] == "stale"
    assert results["conversation_soak"]["evidence_commit"] == "a" * 40
    assert results["conversation_soak"]["detail"]["artifact_sha256"]
    monkeypatch.setattr(sys, "argv", ["certify", "--evidence", "memory_ceiling=pass:peak_gb=10"])
    assert cli.main() == 2


@pytest.mark.asyncio
async def test_a_certificate_written_is_read_back_as_it_was(tmp_path):
    """Until 15 December 2026 the write lacked the schema the gateway requires, so it raised and was recorded as a
    degradation, and the reader would have handed on the gateway's envelope in place of the certificate."""
    certificate = _complete().build()
    where = await write_certificate_async(certificate, path=tmp_path / "certificate.json")
    assert where == str(tmp_path / "certificate.json")
    assert load_certificate(where) == certificate.to_dict()
