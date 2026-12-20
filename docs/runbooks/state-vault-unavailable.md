# Runbook: State Vault Unavailable

<!-- reader-navigation:start -->
> Aura checks whether parts are making progress, keeps state that can be restored, and has procedures for recovery.
>
> A mistaken restart can interrupt work or leave two large processes competing for memory. If a reply takes a long time, first check whether its worker is still making progress. A stalled worker needs a different response.
>
> [Plain-language guide](../PLAIN_ENGLISH_GUIDE.md#reliability) · [Terms and examples](../VARIABLES_EXPLAINED.md#reliability) · [Evidence and related work](../DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](../DOCUMENTATION_INDEX.md) · [Glossary](../GLOSSARY.md) · [Worked formulas](../FORMULAS.md)
<!-- reader-navigation:end -->

**Diagnostic scope:** bundle members and field names below are examples to
locate in the actual output, not a guaranteed schema on every revision.
Collectors can report missing services or errors. A separate CLI process may
observe its own container and PID rather than the resident runtime. Match
source/process identity and retained live logs before attributing a reading.
See [diagnostic collection](../../core/runtime/diagnostics_bundle.py).

## Symptoms
- `gateway.json[registered]` shows `state_repo.ready=false` and possibly `state_machine.ready=false`.
- `receipts.json[counts][state_mutation]` has stopped advancing while turns continue to log.
- `logs/` contains `state vault unavailable`, `lock contention`, or `WAL checkpoint failed` errors.
- `audit_chain/info.json[verify]` may show new `body missing` entries for state_mutation receipts (write failed but chain entry was appended first).
- Subsequent `aura doctor --bundle` runs report the same readiness state.

## Diagnosis
- Confirm AURA_STRICT_RUNTIME mode (env: AURA_STRICT_RUNTIME)
- Confirm the deployed revision and last rollback point: `make release-status`
- Identify the failing source owner and choose its named regression in an
  isolated checkout. A placeholder selector is not a test receipt; report the
  selected and passing counts. Set a separate `AURA_LOG_DIR`.
- Check ServiceManifest results in boot logs (`_enforce_service_manifest`)

## Encrypted semantic memory

The live integrity report includes `memory_vault.state` and, when a
recovery attempt fails, `memory_vault.failure`. Check that the report belongs
to the running signed revision.

| Failure | Meaning |
| --- | --- |
| `key_unavailable` | The key provider did not supply a usable key. |
| `existing_payload_unverified` | The existing vault has no authenticated read. Verify the owner’s key custody and the snapshot together. |
| `storage_unreadable` | The vault file could not be read as text. Check its owning path and access. |
| `storage_changed` | The file changed during recovery. Check for an overlapping restore or writer before retrying. |
| `record_collection_invalid` | Authentication succeeded and the decoded record collection failed validation. |
| `initialization_failed` | Recovery failed outside the recorded stages. Check the attributed runtime error. |

The key is made from the stored shares and from a seed of this machine's names
and network addresses. macOS can list its addresses in another order after a
restart. The authenticated store can retain its device seed in macOS Keychain
for later starts. Aura checks the current vault's authenticated payload
before reporting readiness. If it stays at `existing_payload_unverified`,
verify a matching snapshot and its authorized recovery material together.

A vault that an earlier version set aside (`event_horizon.json.quarantine-*`)
can be evaluated in a separate archive recovery. Opening the current vault
does not import archived records.

Preserve the existing encrypted file during diagnosis. Backups must include
the affected store and be tested with matching authorized key material.
An unavailable vault blocks proof certification even when conversation can
continue. Existing process taints also require a clean, authorized restart.

To authenticate a backup, place its `vault` directory and associated key
custody files together in a private scratch directory. Run the operator
command against the `vault` subdirectory.

```sh
aura verify-memory --vault-snapshot-dir /path/to/scratch/vault
```

If the default key custody cannot authenticate the snapshot, an operator
with the original recovery phrase or hint answer can test that material
using hidden input in a local terminal.

```sh
aura verify-memory --vault-snapshot-dir /path/to/scratch/vault --prompt-for-vault-recovery
```

The verification reports whether the configured key custody authenticated
the collection and whether its records decoded. The verifier leaves the
snapshot, key stores and installed vault intact. A verified snapshot still
needs a separate restoration and live readiness check.

## Safe mitigation
- Preserve the failure evidence. If rollback is justified, identify a verified
  source/state pair and follow [the recovery procedure](disaster-recovery.md)
  during an authorised maintenance window.
- If restart is necessary, obtain an authorised maintenance window, identify
  the resident/campaign owner and use the supported graceful lifecycle. The
  internal `_boot_runtime_orchestrator` helper is not a shell recovery command.
  Confirm one replacement process; do not load a second Cortex.
- Re-run conformance suite to confirm invariants hold post-mitigation

## Unsafe mitigation (last resort)
- Do not kill a PID merely because a lock file names it. Verify process
  identity and ownership first; preserve diagnostics and prefer graceful stop.
- Deleting the state vault destroys evidence and data. It is not ordinary
  recovery; use a verified backup or a scratch-copy repair first.

## Rollback
- Reverse to previous release channel (use `evaluate_release` outputs to compare gates)
- If self-repair patch caused regression, run `validate_patch` on the prior known-good source

## Verification
- `aura doctor --bundle` and inspect `bundle_manifest.json` plus the fields named in Symptoms above
- Conformance suite: `python -m pytest tests/test_server_runtime_hardening.py -q -k "conformance"`
- Atomic-write proof: `python -m pytest tests/test_server_runtime_hardening.py -q -k "atomic_writer"`

## Postmortem checklist
- Add regression test under tests/
- Update docs/AURA_RISK_REGISTER.md
- Update docs/AURA_EXECUTION_TRACKER.md if invariant gaps were discovered
