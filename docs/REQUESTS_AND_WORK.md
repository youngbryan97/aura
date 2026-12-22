# How a request becomes work

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

When you ask Aura to build something or use an app, it has to determine what
you want, find the part that can do it, and tell you what actually happened.
These jobs span the chat path, the work queue, and the permission system.

## Contents

- [Reading the request](#reading-the-request)
- [Following work across conversations](#following-work-across-conversations)
- [Approving a held action](#approving-a-held-action)
- [Background work and objectives](#background-work-and-objectives)
- [Programs that run separately](#programs-that-run-separately)

## Reading the request

The chat path distinguishes a question, a request to act, and something Aura
says it will do. For supported requests, the semantic binder uses the
conversation and registered tools to resolve the requested operation and
its inputs. The responsible component runs the operation and returns a
record of what happened. When a completion claim names an operation and
input in that record, a matching attempt needs a verified outcome before
Aura can report completion. An unconfirmed attempt leaves the result open.
[Semantic binder](SEMANTIC_BINDER.md) ·
[Completion-evidence tests](../tests/test_what_her_record_refutes.py)

The request-handling code lives in [`core/understanding`](../core/understanding/).
The [chat entry point](../interface/routes/chat_what_is_asked.py) reads what
was asked. [The handoff](../interface/routes/chat_carrying_out.py) passes it
to the work system. [Effect checking](../core/understanding/effects.py)
describes what the action needs to show.

The [request-state reader](../core/brain/llm/her_states_at_a_turn.py) can
classify the conversation from intermediate model calculations without
generating a reply and remains available for some request recognition
paths. The source records a 23 November fitted-classifier
comparison on 135 held-out sentences with a 9B model from the same family:
94.8% on the 13-way classification and 97.8% on whether someone asked for
anything. These are scores for the stated dataset and reader. Live request
routing and interpretation errors still have to be measured in use.

## Following work across conversations

The [workbench](../core/understanding/workbench.py) keeps a job, its parts,
progress, and a record of what remains. The
[work route](../interface/routes/work.py) serves that record to the Work
panel. [The background runner](../core/understanding/carrying_out.py) picks
up retained requests. [The runtime work marker](../core/runtime/work_somebody_asked_for.py)
lets idle activities give way to requested builds. Screen work can continue
alongside chat. Its pending progress and result are delivered to the
conversation and work record they belong to. [Screen work delivery](../interface/routes/chat_work_beside.py) ·
[Conversation-switch test](../tests/test_work_at_the_screen_goes_on_beside_the_conversation.py)

The November ledger records one app repair interrupted by shutdown and
resumed shortly after launch. Restart behavior for interrupted requests is
still tracked under F18. A repeated description of a result does not finish
the task again. The work record identifies the attempt and its outcome.
[November work ledger](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)

## Approving a held action

If an action needs authority the request has not supplied, Aura can retain
the proposed skill and its exact inputs. The owner sees the proposal on a
desktop card. Confirmation uses the Mac's owner authentication, binds to
those inputs, and is consumed once. A changed proposal needs a new approval.
An interrupted execution is treated as potentially already performed, so it
is not run again automatically.

The [holding service](../core/understanding/acts_held.py),
[owner confirmation](../core/capabilities/the_owner_confirms.py), and
[desktop route](../interface/routes/held_acts.py) implement the flow.
[Test cases](../tests/test_an_act_waits_for_his_word.py) exercise it.
The November ledger still calls for an observed end-to-end run on the Mac.

## Background work and objectives

[Own-time scheduling](../core/agency/her_own_time.py) gathers acts from the
parts that can carry them out, including finishing a build, investigating
something, and taking a step in a goal. The
[selector](../core/agency/what_she_does_next.py) weighs them against recorded
outcomes. A personal objective uses the
[project ledger](../core/agency/projects.py) and delegates steps through
[the objective runner](../core/agency/her_objectives.py) to the components
that actually do them.

When it needs information, Aura can consult
[local search, its model, and the web](../core/cognition/asking_her_sources.py).
The answer and source can be recorded and reused. A source's answer informs a
decision. The decision code still determines what it can do and what it should
attempt. New code checks whether a method actually fits the request and
counts evidence from the same source once. The F23 ledger records what each
comparison covered and the cases that still need work.

## Programs that run separately

Aura can build a tested Python tool and schedule it to run as a
[macOS LaunchAgent](../core/agency/her_agents.py). The program runs outside
the conversation process and can leave an output record for Aura to read
later. The [runner](../core/agency/run_her_agent.py) can stop over-budget
work along with its child processes. An explicitly isolated agent uses its
own folder and restricted access. The default is the Mac user's permissions,
so reviewing the proposed program and its settings matters.

[Making programs](BUILDING_AND_TESTING_PROGRAMS.md) ·
[Authority and limits](../AUTONOMY_BOUNDARIES.md) ·
[Current acceptance ledger](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)
