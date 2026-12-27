# F25 shared semantic faculty

<!-- reader-navigation:start -->
> Aura tests ways of doing more work on hard questions. It can check a proposed answer with a program, or use a learned representation to work out the steps.
>
> Doing extra work takes time. Compare answers on fresh problems to see when the extra work earns that time. On a difficult delivery plan, check whether the routes satisfy the constraints and whether the software can say when the answer is uncertain.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#reasoning) · [Terms and examples](VARIABLES_EXPLAINED.md#reasoning) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#reasoning)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura needs to preserve the same meaning when a goal moves between
conversation, memory, observation, planning, calculation, and action.
The [outside binder audit](F25_BINDER_OUTSIDE_AUDIT.md) exercises one part of
that path. It checks that supplied words become exact arguments or typed
gaps at owner chat dispatch. A separate evaluation must follow a meaning
through more than one capability and into a checked outcome.

## What can be established from the runtime

The [service wiring audit](../core/runtime/service_wiring_audit.py) locates
registrations. The [capability catalogue](../core/cognition/what_she_can_do.py)
derives candidate field connections from declared inputs, outputs, types, and
preconditions. The [procedure trace](../core/cognition/procedure_trace.py)
records which prior writer supplied a field a consumer actually read. Aura's
[operational self-report](../core/conversation/her_operational_self.py) can
describe those retained observations within the conversation. This covers
traced procedure reads with retained writer records. A guard can read a field
and stop a procedure before execution. A backend can read a field and return
a result that still needs checking.

The shortest-plan search builds a lower bound from the registered
procedures that could produce each unmet requirement. Independent sets of
producers need separate invocations. Shared producers are charged by the
maximum number of requirements one invocation can cover. Dependencies
and outcomes still require the ordinary execution checks. In a matched
12-requirement run, the planner found the shortest plan in 78 expansions
instead of 24,565. With 18 requirements and a budget of 172 expansions,
it found a plan in 171. A separate test executed the resulting 18-step
plan across three backends and checked each required value.

Named capability reports give observed connections room ahead of declarations
that have only passed type compatibility. Retained pragmatic observations also
require the admitted principal, surface, conversation, and exact turn. Older
lexical exposures remain in the learning store.

The event graph indexes retained events by owner so a procedure report reads
its own events directly. In a local timing run with 20,000 retained events and
100 procedure events, 300 procedure queries took 151 ms before indexing and
1.7 ms after. These are median times across five synthetic runs. The paired
graph tests also check that an evicted event leaves the index and that a wide
parent set stops at the requested ancestry limit.

There is currently no defensible percentage for Aura as a whole. The catalogue
has a denominator for declared connections. The retained event graph has a
bounded record of some executions, with no corresponding inventory of every
runtime data dependency. A verified outcome, and a paired run showing what
changes when an input is removed, answer stronger questions than a registration
or a read.

The procedure planner now records a verification event when an execution
reaches the final typed goal check. Aura can report how many retained
attempts in the admitted conversation met those requirements, how many
have a complete trace, and how many successful traces show one backend
reading another backend's result on the path to the goal. The paired test
substitutes a backend that returns the same value without reading the
upstream result. Both executions meet the typed goal, but only the first
contributes a cross-backend read. An evicted trace loses evidence credit.
Checking whether a state field exists records a dependency on its presence.
A backend must obtain the value itself to receive credit for passing that
value across backends.
This measures retained procedure paths. It leaves independent semantic
correctness, other faculties, and persistence across restarts open.

The sensor pump keeps acquisition identity through screen, text, audio,
and speech projections. Two projections of one reading contribute at most
the stronger reading to a proposition. Reopening an existing audio or OCR
snapshot does not extend its evidence window. In a paired test, keeping the
same screen projection and text projection under a single acquisition
preserves a conflict with the audio reading. Giving the projections
separately observed acquisitions allows their corroboration to resolve it.
Downstream world updates check that the fused proposition still credits
the acquisition they are copying. A contested proposition withdraws the
pump's earlier belief and preserves evidence written by another owner.
The affect and timing paths use the same acquisition check for microphone
activity. The paired substrate test supplies a contradictory reading while
the microphone channel is still available. The voice signal stops affecting
affiliation and novelty, and the timing record keeps it unknown.
The desktop pump records text changes and foreground changes against their
respective captures. Editing text or opening another window in the same
application can affect novelty. Only an observed change of applications
creates an app switch in world history.

One-shot camera readings are visible in the conversation, principal and
surface that admitted the look. They can inform a later turn in that
sitting. A current camera claim requires the current turn's sensory
receipt. The observation controls check both paths and read the runtime's
camera state from an independent conversation.

Chat effect ledgers accept an effect only after the receipt is admitted to
the exchange that owns the ledger. The same check applies to direct tool
calls and desktop steps. A refused receipt or a receipt attached to a
different bound exchange cannot certify a turn outcome.
Each desktop step has its own dispatch identity before durable storage is
attempted. If storage fails, two operations at the same step index still
have separate observed outcomes in the ongoing exchange. The durable
receipt identifier is present only after a successful write.
An aggregate is omitted from the conversation's tool account only when its
identified step receipts already give the same disposition and evidence
grade. Another dispatch using the same tool still has its own account.
The highlight adapter reports a refusal before dispatch separately from a
failure whose effect cannot be confirmed after invoking the overlay.

The observed-task evaluator's worker receipt is replayed from the supplied
traces without reading or updating the outcome library. The replay checks
the fitted model, coverage, baseline comparison, and rendered answer.
Changing a held-out count and recomputing its digest still fails the replay.

| Surface | Current connection | Evidence still needed |
| --- | --- | --- |
| Conversation and binding | [Owner ingress](../interface/routes/chat_registered_binding.py) carries exact inputs and typed gaps into registered dispatch. [Indirect meaning](../core/cognition/indirect_meaning.py) represents scoped claims, rival readings, and evidence that could distinguish them. | Ground an indirect goal through the ordinary chat route. Verify the selected evidence source, conversation scope, and behavior when that source is unavailable. |
| Capability composition | [Procedure planning](../core/cognition/procedure_planning.py) regresses typed goal obligations through registered methods. [Execution](../core/cognition/procedure_execution.py) checks preconditions and records output and input provenance. | Drive a newly phrased goal through two capabilities, then replay it with a required producer removed or replaced by one with an incompatible output type. |
| Exact reasoning and possibility | [Floor](../core/cognition/floor_procedure.py) runs through the procedure system. [Possibility sets](../core/cognition/what_could_still_be.py) and [regime proofs](../core/cognition/floor_regime.py) preserve domains and exclusions symbolically. | Use an ordinary observation to constrain a proof, then change the observation and show which downstream conclusion must be reconsidered. |
| Learning and transfer | [Semantic program execution](../core/learning/semantic_program_runtime.py) can execute typed goals against observed inputs. [Semantic development](../core/cognition/semantic_development.py) retains scoped observations and evaluations. | Reuse a learned procedure on a fresh task in another domain and after restart. Check the result independently and test a case outside the original assumptions. |
| Memory and world | The [memory facade](../core/memory/memory_facade.py) exposes retained records. [Perceptual intake](../core/perception/perceptual_pump.py) gathers live observations. | Link a durable identity and a fresh observation to the same request. Measure stale memory, disagreement, two possible identities, and absent observation. |
| Perception and action | [Window perception](../core/perception/what_a_window_offers.py) exposes observed controls, their bounds, and whether they are in view. | Bind an intended effect to a current target. Verify recovery when the control moves, becomes occluded, or loses focus. |
| Making and repair | [Making](../core/making/maker.py) builds and checks artifacts. [Autopoiesis](../core/cognitive/autopoiesis.py) measures faults and repair results. | Carry a typed goal into a build or repair, observe its result, and assess the goal against the resulting state. Measure an ordinary recovery through restart. |
| Affect and self-knowledge | [Policy coupling](../core/being/policy_coupler.py) implements modulation. [Operational self-report](../core/conversation/her_operational_self.py) reads capability and run evidence. | Show a measured state change reallocating computation under the same task and resource budget. Verify the resulting difference and the receipt Aura uses to explain it. |
| Inquiry and verification | [Inquiry](../core/epistemics/inquiry_engine.py) uses typed readings and [checked answers](../core/epistemics/checked_answer.py). | Supply conflicting sources and an inaccessible preferred source. Check that the request, selected authority, uncertainty, and resulting claim stay attributable. |

Generation updates activity telemetry. The closed loop takes conversational
payoff from the measured appraisal of the exact delivered reply. Only a
recent exchange with a matching response digest may contribute, once per
delivery operation. A plain draft, a replaced reply, and stale delivery
records leave the substrate unchanged. Action feedback treats a success
without independent verification as provisional.

The registered calculation planner can connect several result fields from
one observation to later pure computations. Each link must have a unique
source and destination under the declared types and requested roles. Chat
and durable Work verify the complete output against the producer's model
before using it. A change profile, for example, returns adjacent changes
and a scalar net change together. The vector can feed a subsequent series
calculation even when the scalar travels in the same result.

For the request-to-operation path and its outside assessment, see the
[semantic binder guide](SEMANTIC_BINDER.md). The [December Floor results](F25_SYMBOLIC_REASONING_PLAN.md#december-results)
and [checked transfer guide](STRUCTURAL_ROSETTA_STONE.md) describe the
computation and correspondence work.

## Ground indirect requests before acting

Carry the utterance span, identified speaker, conversation and turn, proposed
goal, and unresolved references in the typed interpretation. Keep competing
readings when current evidence leaves them possible. Use retained evidence
with the correct scope and freshness. Preserve the difference between a
reported preference and an observed effect, between a missing observation
and a contradictory one, and between identifying an object and authorizing
a change to it.

A proposed reading can identify an evidence gap. Source access must follow
the source's own scope and authority checks, even for a read. A later change
needs the verified capability, fully supplied arguments, and authorization
for those arguments. A confirmation must attach to the same target and
proposed effect. If a linguistic resource is consulted, its output can
supply candidate meanings for this process. Selection, source access,
authority, execution, and acceptance require Aura's own evidence.

The interpretation comparison keeps refuted readings in its report and
removes their predictions from the evidence request. A reading with an
unavailable source anchor cannot supply a probe. For each proposition,
the planner counts which readings would survive each measured value and
prefers the probe with the fewest possible survivors in the worse
outcome. A reading without a prediction survives either outcome. The
counts describe how a measurement can narrow the proposed readings.
For a bounded set of scoped Boolean propositions, the planner also searches
the possible sequences. It finds the smallest number of observations that
would separate the supplied readings in the worst case, when such a
strategy exists. The first observation can differ from the one that
immediately leaves the fewest candidates. The strategy remains conditional
on the supplied readings and on the availability of measured answers.
The same planner can choose coordinates to inspect from a single frozen
capture. In a four-state test, a selector determines which other
coordinate to inspect. That strategy needs at most two exact readings.
Every fixed set of coordinates that distinguishes all four states needs
three. A strategy from one capture cannot carry observations across a
change of state.

The inquiry scheduler checkpoints a library observation before asking
the publication checker to judge the claim. Restart resumes that check
and verifies the saved document ID and note digest against the library.
A later source outage leaves the earlier witness available. An updated
note cannot supply the earlier publication observation.

Ordinary inquiry keeps the result of each source attempt, including a
database read failure. In the lookup regression, a failed library read
left the web and memory witnesses available. Retrying the same question
read only the missing source and kept the other witnesses' original
scope. The separate hypothesis proposal reader also keeps available local
leads when one store or the optional language consultation fails. A lead
can suggest a hypothesis. Independent observations still establish it.

Test the three motivating requests in that order:

1. On a cluttered desktop request, identify the requested workspace with
   scoped observation. Use any retained prior organization as evidence
   for a proposal, and attribute the count or grouping to the observation.
2. On an indirect inbox request, keep the person and item unresolved until
   scoped correspondence or contact evidence distinguishes them. Preserve
   the open reference if two plausible results survive.
3. On a low-effort music or puzzle request, retain both alternatives, time
   and effort preferences, and current availability. Verify that a past
   preference can be reconsidered and that a missing resource does not
   strand the other admissible option.

Measure response latency, wrong source or action, typed gap accuracy, and
how often the proposed action leads to the independently observed outcome.
Use fresh tasks with legitimate ambiguity and replay matched interventions.
The binder audit and these cross-faculty trials answer different questions.

## Native results inside an open reply

In signed build `a00f52d9f`, the ordinary chat route returned exact integer
and rational answers in 0.030 and 0.053 seconds over HTTP. Both turn receipts
recorded preparation, foreground queue and delivery separately. A workshop
request took 1.178 seconds and delivered the checked remaining range, the
guarantee verdict and the requested packing advice. All three replies used
zero model generations and survived scoped readback. These timings are of
individual requests on the warmed runtime.
[Signed receipt](evidence/F25_SIGNED_NATIVE_DELIVERY_AND_OUTCOME_INVENTORY_2026-12-20.json)

The turn can keep a checked result even when the request also needs
interpretation or outside evidence. Supporting evidence records its producer,
source, result and scope under the exact request. The conversation receives
that evidence and keeps the other questions open. When generation cannot
serve the turn, the runtime can still show what it established.

The desktop ingress regression gives Aura a calculation alongside an open
capacity-planning question. A separately asked calculation and the same
calculation written with explicit math delimiters both supply the exact
result to the open turn. The arithmetic establishes no capacity policy.
The same request shape can carry a checked symbolic equation solution or a
Floor proof. The handoff retains the proof digest with the result and keeps
its applicability conditional on the written assumptions and domain.
An isolated operational self-report test uses the same handoff for observed
architecture while leaving a second question open. A whole arithmetic request
still returns its computed answer directly. An owner question can carry
a named project's recorded design and check results into a broader
discussion. A question about how Aura would use the project supplies
no authority to operate it. If generation is unavailable, those checked
observations can still form a delivered partial reply.

A fenced `aura-problem` block can give a specialist its existing typed
inputs alongside a broader question. The `aura.native_problem.v1` envelope
contains `schema`, `backend`, and `inputs`. The route reads the worker
contract registered by the faculty, validates the complete input, and
runs the bounded worker. The same handoff has been exercised with a
checked deduction, a logical counterexample, a unit conversion, and
uncertainty propagation. The reply carries the result and its method,
including the assumptions of the uncertainty calculation. The turn
still leaves any application to the situation open. A request to read
a file or fetch an address and solve the observed problem now uses the
same contracts. The result receipt binds to the complete source and its
read receipt. The unit and uncertainty workers withhold a checked result
when the calculation overflows or a required derivative cannot be measured.
Conditional estimates keep the supplied intervals and compatible units.
Python syntax findings identify parser acceptance or the reported location
of a syntax error.

A December 20 signed check at `06c8f5d7a` answered a practical inventory
question with the exact range of 12 to 21 metres, a counterexample to a
15-metre guarantee, and the requested packaging and labeling guidance.
The reply took 0.232 seconds, required zero model generations, and replayed
only in its original conversation. The runtime reported certification
ready. [Signed composition](evidence/F25_SIGNED_CERTIFIED_PRACTICAL_COMPOSITION_2026-12-20.json)

A later cold-start replay returned the exact result `15688` but took over
60 seconds while conversation dependencies warmed and chess workers occupied
the host. Its preparation receipt covered 0.50 seconds, leaving most of that
delay unattributed. The delivery path now preserves the exact bytes supplied
by the checked arithmetic reader and skips the redundant reasoning and
desktop-objective checks. The regression still requires an exact computation
receipt. [Arithmetic ingress controls](../tests/test_server_conversation_lane.py)

When a read and computation precede an independent question, the
conversation uses the checked finding and continues from that question.
The same source is read once across replay. Missing or invalid input leaves
an explicit unresolved computation. A complete typed request can be
delivered directly, and a resumed task can pass a checked finding to its
next step under the original source receipt.

## Irony, amusement, and play

The pragmatic reader now retains a separately delivered verbatim echo as
evidence of repetition. An independent observation still has to contradict
the echoed claim, and the audience must have received the relevant sources.
The finding exposes a candidate for interpretation. Speaker attitude and
intent remain open. The same evidence can support other readings, including
a sincere repetition or a correction. [Wilson and Sperber](https://www.phon.ucl.ac.uk/home/PUB/WPL/02papers/wilson_sperber.pdf).

A comparison keeps one entry for the same two attributed readings even
when each appears in multiple messages. A later observation from a
different source can still agree or disagree. Explicit withholding stays
separate from both. [Attribution checks](../tests/test_pragmatic_evidence.py)

Keep the audience's evidence, the speaker's stance toward an attributed
claim, and the consequences of the situation available independently. The
benign-violation experiments found that amusement can coexist with disgust
in moral scenarios. An appraisal should retain the evidence for both
responses. A listener may understand the echo without finding it playful.
Shared laughter can also convey affiliation, which is a separate observation
from the meaning of an utterance. [McGraw and Warren](https://journals.sagepub.com/doi/abs/10.1177/0956797610376073), [Bryant et al.](https://pubmed.ncbi.nlm.nih.gov/27071114/).

The [irony faculty](../core/interiority/faculties/f10_irony_humor.py) evaluates
one proposed account of amusement from recognizing a mistaken assumption.
The test harness supplies a retracted commitment. In production the input
still needs a prior commitment, a revision based on a new observation within
the same scope, and assessed stakes. The theory motivates this connection
as one path to amusement. [Hurley, Dennett, and Adams](https://mitpress.mit.edu/9780262294812/inside-jokes/).

## Browser decisions

Browser pursuit takes moves from the current page through an exact operation
binding or a native specialist. A named control needs one observed match and
the same match on a fresh read. The existing interaction authority still
owns execution. A page without a grounded next action leaves the goal open.
Measured form answers keep their selected controls through narration. Only
confirmed selections enter the browser's record of self-reports. Completion
comes from the checked click, play or viewing outcome in the same pursuit.

## Self-initiated competency development

Expose the semantic faculty as native operations that Aura can invoke on an
unresolved observation, failed prediction, missing plan prerequisite, or
unfamiliar construction during her own work. Give each operation typed
inputs, outputs, scope, and budget. The same operations can serve a user
request or a goal Aura has already admitted under her own goal authority.

| Operations | What they produce |
| --- | --- |
| Interpret and ground | Candidate meanings, attributable observations, conflicting readings, and the evidence gap that would distinguish them. |
| Abstract, formalize, and relate | Candidate invariants, computable representations, and proposed correspondences with stated assumptions. |
| Compose and investigate | Candidate procedures with typed inputs and effects, a way to test the predicted result, and evidence about the alternatives. |
| Generalize, acquire, and integrate | An independently evaluated version, the conditions under which it transfers, and a registry entry subject to existing admission and rollback. |
| Reflect and develop | A measurable competency gap and a bounded development plan whose observations can revise the original goal. |

Start with [procedure planning](../core/cognition/procedure_planning.py). A
goal with no producer for a required field can supply the target for
development. An unavailable backend, an exhausted search budget, and an
unobserved input need their own recovery paths. Keep the original goal and
its evidence address so that acquisition can trigger a new plan against the
current state. Future triggers can come from prediction errors, disputed
memory, G03 relations, G09 transfer observations, Floor formalization gaps,
Making requirements, unidentified percepts, self-knowledge, and valuation.

Spoken operation sequences now preserve explicit ordering across sentences
and comma-separated directives. A registered read sequence binds each
complete clause through its own contract. The task executor checks those
contracts again before dispatch and records the order as dependencies.
Requests that put a prerequisite after its dependent operation can still
bind the earlier action. The general planner uses that execution order
when it selects read capabilities and binds their results. A conditional
request with no verified trigger stays open at chat ingress and task
planning.
Declared result consumers still have to bind a unique typed output from an
earlier step. A [signed-app trial](evidence/F25_SIGNED_ORDERED_OPERATIONS_2026-12-17.json)
ran both local reads in order and withheld a dependent read when the
earlier file was absent. Both replies appeared in durable delivery.
Task plans can bind a calculation to the compatible result of one of several
readers. The plan records that dependency and keeps any separately stated
ordering. Two readers with compatible outputs leave the calculation open.
Writing and remembering still need one identified result.
Indirect objectives and environments with no usable operation or
observation remain open.

A signed-app trial on December 18 read a written equation and a typed
unit conversion in separate files. The conversion returned 20 m/s, and
the equation remained open. The [ingress regressions](../tests/test_chat_binding_clarification.py)
now accept a single equation as notation or a complete written problem
and use the same exact worker as a direct equation request. Each calculation retains its file observation and
its own checked receipt. A regression with an extra action directive leaves
that calculation open while the independent conversion completes. Subsequent
[signed-app checks](evidence/F25_SIGNED_SOURCE_COMPUTATIONS_2026-12-18.json)
recognized both forms, returned the exact roots −7 and 7 and the conversion
to 20 m/s in 2.992 and 1.729 seconds, and retained both terminal replies.
Both runs completed without model generation. The runtime reported that its
encrypted memory vault was unavailable.

The planner now retains compatible providers outside the admitted scope
separately from providers whose backend is unavailable. It can report a
shared missing provider after every terminal path requires the same
unobserved input and the search is exhaustive. The intersection includes all
visited terminal paths even when the detailed report has reached its size
limit. An incomplete search or an invalidated registration leaves the
conclusion unknown. The Floor exposes the distinction in planning failures.
Claims of absence also require a current procedure inventory. A partial or
pending learner-store refresh, an expired inventory, or a registration change
during search leaves absence unknown. Known procedures can still yield a
positive plan while coverage is incomplete.

When a shortest-plan search returns to identical prerequisites and
verification obligations, it retains the cycle and the inputs that would
allow planning to leave it. The recorded contracts identify the circular
providers. The regression also supplies an observed seed and finds an
acyclic plan.

Use existing memory and evidence to search for a candidate. Use G09 for
procedures, the Universal Floor for supported proofs and counterexamples, and
Making for isolated prototypes. Represent prerequisite acquisitions as a
dependency graph keyed by the capability sought and its conditions of use.
Reject cycles, bound depth and cumulative cost, and retain unresolved
prerequisites when the available evidence or budget runs out. A candidate
stays experimental until independent checks establish where it works.
Promotion requires a versioned contract, evidence of transfer, and a rollback
path through existing authority. Development itself supplies no additional
permission to read, mutate, or promote. Model output can supply linguistic
candidates. Aura's runtime owns the tests and every promotion decision.

The native [trace investigator](../core/cognition/finite_trace_acquisition.py)
can use a resettable simulator's public action history as its state
representation. It distinguishes histories that expose the same controls
but lead to different outcomes. It can stop after replaying a route that
reaches the requested terminal state twice, even when cyclic paths leave
the wider model open. Changing readings retain the discrepancy and stop
the proof. The adapter still supplies the local controls and reset
capability. A second observation port can now be recruited when a
history leaves the available controls open. The learned procedure uses the
controls as candidates, tries them through the ordinary instrument, and
meters both channels against the original acquisition budget. A simulator
trial with hidden controls used two targeted reads and replayed its successful
route. It left the wider model open.

A [measurement bridge](../core/cognition/grounded_finite_trace.py) can
ground observations expressed as intervals in a declared set of state
anchors. It requires a unique covering anchor, scoped captures and repeated
action results. A conflicting successor, overlapping trial, missing
inventory or ambiguous anchor leaves a gap. A stricter run can require
separate repeated control inventories from the instrument instead of using
the inventories declared by the anchors. The
[pixel adapter](../core/agency/measure_pixel_transitions.py) measures regions
in frozen framebuffer captures from acknowledged control trials. The same
finite checking path uses the resulting state and action observations.
The [window adapter](../core/agency/measure_window_transitions.py) measures
unique accessibility controls without taking actions. A
[signed-app trial](evidence/F25_SIGNED_WINDOW_GROUNDING_2026-12-17.json)
read the nominated slider, retained ambiguity for overlapping anchors, and
withheld capture when another application was requested. It leaves duplicate
labels, stale windows, and OCR-only matches unresolved. The foreground
reader can discover visible control selectors and measure them before
state definitions exist. The trace worker can derive state identities
from complete exact coordinates, including measurements from acknowledged
pixel trials. Unread control inventories and terminal values stay
unestablished. The pixel, camera and audio paths still need a way to
identify which features to measure in an unfamiliar environment. A grounded
request can check an adversarial outcome over the verified reachable graph. The check
waits for a missing opposing response and retains a refutation if a
recorded opposing choice defeats the claim. A [signed-app trial](evidence/F25_SIGNED_GROUNDED_ADVERSARY_2026-12-17.json)
checked the refutation and kept separate versions open when a response or
a control inventory was missing. When anchors are ambiguous, the bridge
can choose the exact measurement that leaves the fewest candidates in the
worst case. A [signed-app trial](evidence/F25_SIGNED_MEASUREMENT_CHOICE_2026-12-17.json)
named the reading while leaving the state unresolved. A second
[signed-app trial](evidence/F25_SIGNED_CAPTURE_INDEPENDENCE_2026-12-17.json)
accepted independent captures and rejected an earlier capture relabeled
as a new one. A [chronology check](evidence/F25_SIGNED_CAPTURE_ORDER_2026-12-17.json)
kept the model open when every trial preceded its claimed starting reading.
The window pursuit checks the selected value in the same
control and window before crediting a numeric choice. Option labels give
the available values. The application's selected value supplies the result.

A checked possible outcome can transfer through a concrete path that
preserves each transition under the state mapping. The worker replays the
path in both rule sets and checks membership in the target sets. This
includes paths through a different branch from the abstract example.
A missing lift leaves the transfer unresolved.

The [stochastic investigator](../core/cognition/stochastic_choice_acquisition.py)
uses repeated binary outcomes under a shared budget to separate alternatives.
Its receipt retains the trials, concurrent confidence bounds and any
unresolved alternatives. The [motion investigator](../core/cognition/observed_dynamics.py)
drives the existing local physics simulator to fit a one-step transition
law, then checks its predictions on new resets. It can use the checked law
to plan actions toward a newly observed goal and stop when observation
contradicts a forecast. A position-only instrument forms the motion state
from successive readings instead of taking the simulator's velocity as an
input. Tests cover goal arrival and rejection after damping changes.

On 16 December, the signed desktop app at `9548b5a11` served seven checks
through `/api/chat` with source attestation and proof readiness. They
covered two exact arithmetic clauses, a three-dimensional plot, state
acquisition from action histories, route replay, statistical selection,
transition-law fitting, and reaching a new simulated target. Each reply
replayed durably under its original idempotency key without model
generation. The target trial took 0.932 seconds at ingress. The seven native
checks ran while the language conversation dependencies were warming.
This run used the simulator's position and velocity observations.

Use the same process for conceptual, procedural, computational, and
integrative gaps. A separate meta-development trial can test a proposed change
to acquisition itself. It should measure whether the new process finds valid
competencies faster or more reliably under equal budgets across held-out
domains. Keep the scoring rule, held-out evaluator, and existing authority
outside the process under test.

The native developmental entry points now share one episode owner. A
selection carries its diagnosed family and baseline cost through execution.
A competing trial cannot replace its diagnosis or enter its rollback
transaction. The diagnosed family and any declared fitting family stay out
of the retained promotion probe. A staged proposal can enter the candidate
registry. An applied change needs a usable measurement to stay installed.
Generated operators and changes to the learning policy require the
independent gate. A requested action that has become unavailable leaves
the episode open.

Freeze the language model and seal unfamiliar tasks before the first run.
Compare the current runtime, development enabled, and development enabled
with the acquired competency withheld. Record whether Aura independently
identified the correct gap, produced a verified acquisition, resumed the
original task, and reused the same revision after restart on a different
task. Include a counterexample outside its conditions and a prerequisite
cycle. The dependency search preserves the option of an observed cycle seed
when checking whether all branches need a new provider. Measure end-to-end
success, acquisition time and cost, transfer, and wrong promotions. A second sealed trial can test improvement to the
acquisition process itself. The repository has individual mechanisms for
these stages. The self-triggered acquisition and resumption loop is proposed.

The strategic project store compiles explicit directives with the same
clause reader as chat. Ordered steps retain prerequisite identities in
SQLite and wait for those steps to complete. A revised plan needs its own
explicit directives. Earlier model-generated task rows remain available in
project history. The dispatcher selects from supplied directives and skips
those earlier drafts. General decomposition of open-ended objectives is
still a separate planning problem.
