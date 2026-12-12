# F25 shared semantic faculty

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
