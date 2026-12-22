# Outside audit of Aura’s semantic binder

<!-- reader-navigation:start -->
> A test states what will be measured, what it will be compared with, and what counts as a pass.
>
> Source code, a passing test, and a useful result in practice each answer a different question. To see whether memory helps, try the same tasks with memory enabled and disabled. Keep every success and failure.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#measurement) · [Terms and examples](VARIABLES_EXPLAINED.md#measurement) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#measurement)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

The first independent Gemini v15 audit passed on
`0132895dd6658a6100089cd1e1deb8fc87323af1`, which contains binder revision
`5274697f612cced142ed8c7cd6d4988268efc7f2`. It covered all ten families in
40 initial requests and two linked replies. The
[first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V15_2026-12-12.json)
records 42 passing stages, zero wrong dispatches, and zero language-model
generations. Future outside assessments should pin the revision under test.

Run the audit in a separate checkout. Use the runtime commit named in the
handoff. The audit sends every request to the owner `/api/chat` route in an
isolated process. It observes the capability and its arguments at the
dispatch boundary. It intercepts external effects, supplies the declared
local collection, and requires a turn receipt that reports zero model
generation for each credited stage.

The replay prepares the local grammars using the same function as server
startup. Its receipt lists the grammars that loaded and the preparation
time separately from request latency. The frozen first-run v15 receipt
predates this preparation record.

The [semantic binder guide](SEMANTIC_BINDER.md) summarizes the implementation
and separates the first outside run from replays of the published suite.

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

For a larger audit, use 60 initial requests with four specified requests
and two expected open outcomes per family. Mix ordinary and specialist
language within each family. Change the wording, action placement, and
relationship between clauses as well as the topic. Include minimal pairs
that differ in a source, qualifier, ownership, or negation and require
different handoffs. Include linked continuations in several families.
Keep the complete request set with the outside author until the first run.
Review the expected values against the registered input and effect contracts
before sealing, including file endpoint semantics, exact field types, and
terminal literal invocation boundaries. Allow alternative gold values only
when they have the same effect under the contract.

```bash
python -c 'import json; from tools.replay_binder_transfer import _grammar_fingerprint; print(json.dumps(_grammar_fingerprint(), indent=2))'
python tools/replay_binder_ingress.py --validate-suite --audit \
  --suite tests/fixtures/outside_binder_audit.json
git add tests/fixtures/outside_binder_audit.json
git commit -m "Seal outside binding audit suite"
```

Record the full seal commit before running the suite. The audit verifies
that the suite is the only file changed from the pinned runtime, the JSON
matches the seal, the checkout is clean, and the installed parsers match
the recorded fingerprint. Generate a new fingerprint for this runtime. It
includes the local Universal Dependencies models and package versions.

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

A single clean first run satisfies the outside-transfer acceptance test
for this release. Preserve any failed first run. Further tuning uses a
reviewed regression. Recheck the signed desktop separately on the same
binder code with harmless representative requests and match the displayed
answers or typed questions to their turn receipts. The isolated audit
measures the real ingress up to dispatch, with side effects intercepted.
Report the result for the declared contract scope and the tested cases.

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


### Post-repair Gemini v5 regression

The [first independent receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V5_2026-12-11.json)
keeps the original grades. The package name and counted interrogative now
bind in both that corpus and their focused regression cases. The [reviewed suite](../tests/fixtures/binder_ingress_gemini_v5_reviewed_20261211.json)
also expects the documented copy endpoint and asks the terminal to open
a literal filename. The original glob remains a refusal.

The reviewed suite was sealed at `aa4a0f8cf4370231bdc97cd85833738c3003fe2b`.
Its SHA-256 is `80be20d01944ada052f08448cd28ccecce1761e2d13df2c097b0d63556b624fb`.
The [strict receipt](evidence/F25_BINDER_GEMINI_V5_REVIEWED_2026-12-11.json)
records 32 exact stages and 10 correct typed gaps, including both linked
continuations, with zero wrong dispatches, network or process attempts, or
missing generation receipts. A fresh independent suite remains the transfer test.


### Post-repair Gemini v6 regression

The [original first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V6_2026-12-11.json)
keeps the independent verdicts. The [regression suite](../tests/fixtures/binder_ingress_gemini_v6_reviewed_20261211.json)
changes only the runtime pin and authoring label. Every request, collection,
expected result, and continuation is unchanged.

The runtime is `b9af672584ed22ccb6a1ab6e6ff874a3057678cc`. The seal is
`1952772d8ef99579043d50ea386669f582b7fbd8`. The suite SHA-256 is
`7e7d61a247d56fe050f73ee7859e08b71963a6db77e6611bf5b2082081d28407`.
The [strict replay receipt](evidence/F25_BINDER_GEMINI_V6_REVIEWED_2026-12-11.json)
has SHA-256 `9672d12c084f87360e87a4f90370d73719e0936b32a1827764f03030c42ed9e0`.

The replay exited 0. All 32 specified stages were exact, all 10 intentional
gaps were preserved, and both linked stages were reached. There were zero
wrong dispatches, blocked network or process attempts, or missing
zero-generation receipts. This run exercises dispatch in the isolated
owner HTTP ingress and intercepts effects. Fresh v7 cases will test transfer
after the repairs.

### Post-repair Gemini v7 regression

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V7_2026-12-11.json)
retains the independent verdict. The [resealed regression](../tests/fixtures/binder_ingress_gemini_v7_reviewed_20261211.json)
keeps every request, collection, expected argument, and continuation. Its
runtime is `4c2e055beb86143aaf9923fe9acb3f7acefbec8f`, seal is
`ecfe37c9bc4c23aed23bf2c9f64cfc2db20e81d9`, and suite SHA-256 is
`096c5206c090a65040159ff548785c5301252b0838493d6fceb44f9ad989957e`.
The [strict replay receipt](evidence/F25_BINDER_GEMINI_V7_REVIEWED_2026-12-11.json)
has SHA-256 `c6d5480db40b203e8e0316e47b3442f55a8f4f2186c05af9adb866b739388df5`.

The strict replay exited 0 with 32 exact stages, 10 expected open stages,
both continuations reached, and zero wrong dispatches. No blocked network
or process attempts or missing zero-generation receipts were recorded.

An independently parsed delivery clause reserves its result setting before
the inquiry binds the topic. If the source and setting cannot both bind,
the request stays unresolved. The depiction and inquiry readers share the
prepositional complement rule, and a literal gerund topic can keep its exact
span. A package's declared type and environment delimit its candidate name.
The installed distribution inventory still establishes identity. An unknown
deictic operand can supply a conditional path question, with its identity
left open for an explicit reply. The binder no longer infers an operand's
kind by treating its noun as a file extension.

To measure transfer, vary literals and clause position under the same
contract. Pair each supported request with an unsupported or quoted control.
Fresh v8 cases should keep both the literal span and each separate setting
in the expected arguments. Record abstentions and wrong dispatches as well
as exact results.

### Post-repair Gemini v8 regression

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V8_2026-12-11.json)
records one incomplete inbox search. The [resealed regression](../tests/fixtures/binder_ingress_gemini_v8_reviewed_20261211.json)
uses the same requests, collections, expected arguments and linked replies.
Its runtime is `5c017ed04b46239679309223e360dd03580c6a29`, seal is
`05d3ee912ee009a6b20757917cddb6861c88fb92`, and suite SHA-256 is
`ecde8799f2fd90986c3bbcc1506d96323f1b1adc25a17559c2eb5fa8fbf6bf75`.
The [strict replay receipt](evidence/F25_BINDER_GEMINI_V8_REVIEWED_2026-12-11.json)
has SHA-256 `41403b0c7e93c4876fa733c23af64a8d458ee38c69a3abad4aa214c021a0c4b2`.

The strict replay exited 0 with 32 exact specified stages, 10 correct typed
gaps, and both linked continuations reached. It recorded zero wrong dispatches,
blocked network or process attempts, or missing zero-generation receipts.

When the primary parse cannot complete a caller-owned collection query, the
reader can consult an alternate dependency parse. Both readings must identify
the same predicate and the same caller-owned object at the original offsets.
The second reading must establish a directed request and account for the
full sentence under the existing query contract. The query text comes from the
original operand span. The focused tests exercise mailbox and journal queries,
along with denial, another owner's collection, and an additional action.
The next independent measurement uses fresh v9 cases.

### Post-repair Gemini v9 regression

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V9_2026-12-11.json)
records one incomplete package request and one missed endpoint question.
The [resealed regression](../tests/fixtures/binder_ingress_gemini_v9_reviewed_20261212.json)
keeps the requests, expected arguments, typed gaps, and linked replies.
It records the updated grammar fingerprint. Its runtime is
`ee5fecf1278a3974a5aa8e8063cd982110c2ae33`, seal is
`1bd0ab2c271209863bc3118d4c8eae3e75fc5fd7`, and suite SHA-256 is
`8cdf56f5e189aaec16292cfe5f661e179bc3b6d79f315c38d509fa34130018f0`.
The [strict receipt](evidence/F25_BINDER_GEMINI_V9_REVIEWED_2026-12-12.json)
has SHA-256 `2bcc500ab75bfe3ed362fbf17a6ad9a45df601c5a896b650df1f20820204b85c`.

The strict replay exited 0. All 32 specified stages and 10 typed gaps
matched their expectations. Both linked replies reached their expected
operations. The replay recorded zero wrong dispatches, blocked network or
process attempts, and missing zero-generation receipts.

Unified ingress retries an empty binding when the primary dependency tree
shows a bare action misplaced as the subject of its operand. An alternate
parse must establish one directed action at that same location. The binder
then checks the full request against the registered capability contracts.
The third parser supplies a reading only when its projection preserves the
original text and offsets. The endpoint reader uses nominal dependency
roles to retain participial modifiers within the stated purpose. It asks
for the URL before any request can run.

### Post-repair Gemini v10 regression

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V10_2026-12-12.json)
records one incomplete inquiry in a named collection. The
[resealed regression](../tests/fixtures/binder_ingress_gemini_v10_reviewed_20261212.json)
keeps the original cases, expected arguments, collections, linked replies,
and parser fingerprint. Its runtime is `66fc7ffbe23a294592eb1e30781566fc732532d7`,
seal is `89f697538a673ddf0cd5a708372bc1f102d1b6f6`, and suite SHA-256 is
`3527120128c0c61f13d4a882c4bac9627107b6c520ac37e72c77daa7ca3ee00c`.
The [strict receipt](evidence/F25_BINDER_GEMINI_V10_REVIEWED_2026-12-12.json)
has SHA-256 `5beb9d2fa04bc50bd5201ff2806adbdb336b790015e5d11565015f44bf9c1c1f`.

The replay exited 0. All 32 specified stages and 10 typed gaps matched, and
both linked replies reached their expected operations. There were zero wrong
dispatches, blocked network or process attempts, and missing generation receipts.

Recovery can begin when a complete fronted phrase precedes an act that the
primary parser treated as a noun. The alternate reading must retain that
phrase and establish the same action position. Source matching uses the noun
and possessive terms observed in the full request and resolves the collection
against the registered catalog. A fronted qualifier keeps recovery on explicit
source contracts. Focused tests cover two collections, denials, conditional
requests, and a collection absent from the catalog.

### Post-repair Gemini v11 regression

The [first independent receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V11_2026-12-12.json)
records one incomplete library topic and one unbound depiction. The
[resealed regression](../tests/fixtures/binder_ingress_gemini_v11_reviewed_20261212.json)
retains all requests, expected arguments, catalog fixtures, linked replies,
and parser assets. Its runtime is `716ff6bbfbd2b2e3465ca624f618596df4b9bfeb`,
seal is `131432c8def9dd50e6521013518532e7b1cfe35b`, and suite SHA-256 is
`a072919aa37ac3a129d6b5c490d4ed88ffb681d12649afc97110bb4fc40f5df0`.
The [strict receipt](evidence/F25_BINDER_GEMINI_V11_REVIEWED_2026-12-12.json)
has SHA-256 `d7e90ace07b7ab98e71c2b6dc39cd2b42dd262998a51e45b7211a3a040e80b87`.

The replay exited 0. All 32 specified stages and 10 expected gaps matched
through owner chat, including both linked replies. It recorded zero wrong
dispatches, blocked network or process attempts, and missing generation receipts.

An alternate reading can establish a missing inquiry topic when it retains
the proven source, settings, and exact topic span. An alternate depiction
must retain the action, artifact, relation, and subject at their original
positions and place the non-finite modifier within that subject. The existing
artifact contract still accounts for the full request before it can run.

The signed desktop runtime on `97f58423912f1b2620123b44314183a36a2fe30a`
also executed both repaired requests. The native chat library request
returned two local entries on turn `8582ff4584c944a68991e9e62839cb56`
through `bound_inquiry_observed`. The first entry's relevance was weak.
The owner chat API image request returned a generated image and completed
delivery on turn `8249c8e7434a4fedbeed5742a4db4b98` through
`bound_operation_observed`. Both receipts recorded zero conversational
model generations. The image turn spent 0.12 seconds binding and 39.92
seconds in the image tool.

### Post-repair Gemini v12 regression

The [first independent receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V12_2026-12-12.json)
records three incomplete inquiries. The
[resealed suite](../tests/fixtures/binder_ingress_gemini_v12_reviewed_20261212.json)
retains the requests, expected arguments, collection records, and linked
replies. Its runtime is `363e53b26a9eb97a4650884353a41443b2c6c9e8`,
seal is `456a536c54bc6a143de8e76f5ec64d495f64dfc3`, and suite SHA-256 is
`d4260962a7c9fa5de315dec0f8e539233e415d23bad029843d6e75438fe219f1`.
The [strict receipt](evidence/F25_BINDER_GEMINI_V12_REVIEWED_2026-12-12.json)
has SHA-256 `228eab0d243e05c16f55c40f53d6c0d1369fdf95428524b86a14681728fc4ff3`.

The replay exited 0 with all 32 specified stages and 10 expected gaps
through owner chat, including both linked replies. It recorded zero wrong
dispatches, blocked process or network attempts, and missing zero-generation
receipts. The next outside audit uses fresh requests.

The inquiry reader can now recover a detached participial constituent as
part of the topic when an alternate parse verifies the exact topic, original
predicate, source, and settings. Coordinated result delivery continues to
bind separately. An explicit fronted source and a declared phrasal predicate
can also carry an unquoted nominal topic with a resolved scope.

### Post-repair Gemini v13 regression

The [first independent receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V13_2026-12-12.json)
records an incomplete local-library topic. The verified exclusion had been
masked with spaces. The Universal Dependencies adapter now preserves those
spaces and their offsets. An alternate parse may supply the missing topic
when it verifies the entire span, governing act, source, and settings.

The [reviewed suite](../tests/fixtures/binder_ingress_gemini_v13_reviewed_20261212.json)
retains the requests and expectations from that audit. It pins runtime
`53f7e4c109fac5e84d73225d2f82f69fdf1d92be` and was sealed at
`204b44bf50ebcaacaac54873bc8a298ee3d3bf49`. The suite SHA-256 is
`4f3ca6b0a8dd9b3cfb082f095e0e2a36c0af3a212198e4c7400c3dfda5afef73`.
The [strict regression receipt](evidence/F25_BINDER_GEMINI_V13_REVIEWED_2026-12-12.json)
has SHA-256 `09b19681478732fae4bda0086aea01b33506320bdf9492ebe10b4f39466db0d8`.
All 32 specified stages and 10 expected gaps passed through the same owner
ingress, including both linked replies. The run recorded zero wrong
dispatches, blocked process or network attempts, and missing zero-generation
receipts. Fresh independent validation remains open.

The v14 runtime also preserves contiguous prepositional object spans when
Universal Dependencies attaches a preceding delimiter to the object. It
reparents the delimiter to the original governor while preserving the
request and character offsets. The complete reviewed v13 suite also passed
as a unified regression on this revision.

### Post-repair Gemini v14 regression

The [first independent receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V14_2026-12-12.json)
records one incomplete library inquiry. The first parser detached a noun
from its topic after the delivery clause was read separately. Recovery now
checks the full contiguous operand against the same source, governing act,
and settings. A nominal grammar check can verify a bounded query when
parsers disagree about its attachment. The independently delimited
dimension group on an artifact is also checked against the registered
quantities and units.

The [reviewed suite](../tests/fixtures/binder_ingress_gemini_v14_reviewed_20261212.json)
keeps every original request, expectation, linked reply, and document. Its
seal is `aeb3deac4d3e7a3c4b5484b76b1f2ae09ff51533`. The
[strict receipt](evidence/F25_BINDER_GEMINI_V14_REVIEWED_2026-12-12.json)
records 32 exact specified stages and 10 correct typed gaps, including
both linked replies. It records zero wrong handoffs, attempted network
or process calls, or missing zero-generation receipts.
