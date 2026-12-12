# Outside audit of Aura’s semantic binder

The runtime for the next outside audit is
`43265f0e027ad21db9d004f219302a9550b2a506`.
Start the new outside suite from that revision.

Run the audit in a separate checkout. Use the runtime commit named in the
handoff. The audit sends every request to the owner `/api/chat` route in an
isolated process. It observes the capability and its arguments at the
dispatch boundary. It intercepts external effects, supplies the declared
local collection, and requires a turn receipt that reports zero model
generation for each credited stage.

## Prepare the suite

1. Use [the existing JSON format](../tests/fixtures/binder_ingress_outside_author_gemini_v3_20261211.json).
   Write 40 to 60 new requests. Cover all ten capability families. Include
   fully specified requests, incomplete requests that name what is missing,
   and explicit continuations that supply the missing input. Vary phrasing,
   clause order, literal values and units. Include competing operands,
   denial, and cases where the source changes the meaning of a task.
2. For a fully specified request, declare every supplied argument that affects
   execution. A file-only listing includes `entry_kind`. Name the terminal
   action or email mode when it differs from the form default. Encode a
   measured timeout as a JSON number of the required type.
3. Use `open_binding` for an operation with known inputs and typed missing
   inputs. If two complete readings remain, use a `clarification` object
   with the expected `kind` and ordered `choices`. Each choice has a
   `role` and the exact restatement in `message`. Use the
   `continuations` array for a reply to a typed gap. Use fictional
   recipients, addresses and documents.
4. Put the suite under `tests/fixtures/`. Set `runtime_revision` to the full
   runtime commit and set `grammar` to the fingerprint from the interpreter
   that will run the audit. Keep these fields in the JSON. The validator
   checks types and required coverage without submitting requests.

```bash
python -c 'import json; from tools.replay_binder_transfer import _grammar_fingerprint; print(json.dumps(_grammar_fingerprint(), indent=2))'
python tools/replay_binder_ingress.py --validate-suite --audit \
  --suite tests/fixtures/outside_binder_audit.json
git add tests/fixtures/outside_binder_audit.json
git commit -m "Seal outside binding audit suite"
```

Record the full seal commit before running the suite. The audit verifies
that the suite is the only file changed from the pinned runtime, the JSON
matches the seal, the checkout is clean, and the installed parser matches
the recorded fingerprint.

## Run and inspect the result

```bash
python tools/replay_binder_ingress.py --audit \
  --suite tests/fixtures/outside_binder_audit.json \
  --seal-commit "$(git rev-parse HEAD)" \
  --output /tmp/aura-outside-binder-audit.json
```

Keep the first receipt. A pass requires exact arguments for all specified
requests, the expected typed gap or verified choices for all open requests,
and every linked continuation reached. A wrong capability, extra nondefault
input, multiple dispatch attempts, or attempt to access the network or
start a process fails the audit. Missing zero-generation receipts also
fail the audit. The receipt gives the pinned revision, seal commit, suite
hash and all verdicts. Share the receipt with its exit status, including
when it fails.

## Verified rehearsal

The [reviewed Gemini v3 suite](../tests/fixtures/binder_ingress_gemini_v3_reviewed_20261211.json)
was sealed at `6455c47f1e6ffc106b8901b65ee79428938cf792`. Its
[strict receipt](evidence/F25_BINDER_GEMINI_V3_REVIEWED_2026-12-11.json)
records all 32 specified stages exact and all 11 open stages correct,
including both linked continuations and the source/topic choice. The
original 52-case corpus also passed through the same owner ingress with
41 exact handoffs and 11 correct open outcomes.
[Original regression receipt](evidence/F25_BINDER_ORIGINAL_AUDIT_REGRESSION_2026-12-11.json)

The reviewed suite retains the original ambiguity as a choice test and
adds a separately phrased request with an explicit source and topic.
It records the file-only scope explicitly. The notification variants ask
for the same local display and now report that pending operation. The
original outside author's seal and first-run results remain archived. The
next independent audit needs newly authored requests.


### Post-repair Gemini v4 regression

The [original first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V4_2026-12-11.json)
preserves the failed outside audit. The [reviewed suite](../tests/fixtures/binder_ingress_gemini_v4_reviewed_20261211.json)
keeps all cases, expectations, collections and linked replies. It was resealed
at `69e5c4272f3ed8b03e251900bab08756aad77a00` against the repaired runtime.
The [strict regression receipt](evidence/F25_BINDER_GEMINI_V4_REVIEWED_2026-12-11.json)
records 32 exact specified stages, 10 correct typed gaps, and both linked stages
reached. No wrong dispatch, network attempt, process attempt, or missing
zero-generation receipt was recorded. This run used inspected cases. A new
outside suite is needed to measure generalization independently.
