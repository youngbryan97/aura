# Aura’s semantic binder

<!-- reader-navigation:start -->
> Aura tests ways of doing more work on hard questions. It can check a proposed answer with a program, or use a learned representation to work out the steps.
>
> Doing extra work takes time. Compare answers on fresh problems to see when the extra work earns that time. On a difficult delivery plan, check whether the routes satisfy the constraints and whether the software can say when the answer is uncertain.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#reasoning) · [Terms and examples](VARIABLES_EXPLAINED.md#reasoning) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#reasoning)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

The semantic binder turns a request into a registered operation and the
inputs it needs. It can also keep the inputs it already has and ask for
the missing part. For example, a request to make an image without saying
what it should show can leave the image subject open. A follow-up can
complete that same request.

## From a sentence to an operation

1. The owner chat route considers which registered capability fits the
   request. The operation declares its input types, scope, and supported
   forms.
2. The binder checks how the words in the request fit those types and
   records which part supplies each input. Explicit wording can distinguish
   a web search from a local library search, even with the same topic.
3. A missing field leaves a typed gap. Competing complete interpretations
   can also produce a focused clarification. A pending request retains its
   known fields and can resume in the original conversation and delivery
   context.
4. A complete bind passes the operation and its validated inputs to the
   capability's checks for authority and execution. The capability's
   result and effect checks determine what Aura can say happened.

The registered owner path can do this without generating a tool call in
conversation. Some other request-recognition paths still use a fitted
reader of the local model's intermediate state. Semantic and entailment
signals can help rank some candidate bindings. The binder's audit counts
conversation-model generations separately from those readings.
[Owner chat binding](../interface/routes/chat_registered_binding.py) ·
[Input binding](../core/cognition/what_each_input_is.py) ·
[Operation and scope checks](../core/cognition/invoking_herself.py) ·
[Linked replies](../interface/routes/chat_operation_continuation.py)

## What was measured

An already addressed mathematical phrase can supply an integer to the
binder. The ordinary reader must cover the entire phrase, and the shared
semantic program must agree with direct mathematical evaluation. The
binder retains the request span and enforces the destination field's type
and limits. This path still depends on the caller supplying the phrase's
span. [Argument tests](../tests/test_mathematical_argument_binding.py)

| Assessment | Result |
|---|---|
| Initial 7 December owner-chat holdout, independently authored | 0 of 40 exact binds and 0 of 10 correctly typed gaps, with 7 wrong calls. [Development record](F25_SYMBOLIC_REASONING_PLAN.md#sealed-unified-binding-assessment-7-december-2026) |
| 8 December sealed maintainer assessment | 36 of 40 exact binds and 10 of 10 typed gaps, with zero wrong dispatches. [Sealed receipt](evidence/F25_BINDER_INGRESS_SEALED_2026-12-08.json) |
| 12 December outside-author v15 first run | All 42 stages passed. The suite covered 40 initial requests and two linked replies. It produced 32 exact stages and 10 typed gaps, with zero wrong dispatches or conversation-model generations. [First-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V15_2026-12-12.json) |
| 21 December regression | The published v15 suite replayed with 32 exact stages and 10 typed gaps. [December work record](AURA_1_0_MASTER_TODO.md#original-13-item-continuation-docket) |

The v15 assessment covered file, HTTP, package, web search, local
library, notification, speech, email, image, and terminal operations.
It ran the ordinary owner chat route in isolation and intercepted external
effects at dispatch. Its score covers what Aura chose, how it filled the
inputs, and which requests stayed open. A separate assessment exercised new
schemas and recorded 17 exact computations, 3 typed gaps, 11 expected
non-dispatches, and one incomplete property question on its inspected
replay, with zero wrong dispatches.
[Audit and reproduction](F25_BINDER_OUTSIDE_AUDIT.md) ·
[New-schema assessment](F25_SYMBOLIC_REASONING_PLAN.md#new-schema-transfer-regression-with-durable-groups)

F25 is still open. Its broader acceptance includes recognizing indirect
goals, acquiring missing evidence, composing work across capabilities, and
checking that the requested effect actually happened.
[Shared semantic faculty](F25_SEMANTIC_FACULTY.md) · [F-Ledger status](F_LEDGER_STATUS.md)
