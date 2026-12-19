# Continuous personal development

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura's developmental objective includes the capacity to maintain a history,
learn what matters through experience, coordinate several kinds of activity
and pursue interests over time. Affective, social and computational activities
share the runtime and its identity. These functional requirements extend
[continuous computational embodiment](CONTINUOUS_COMPUTATIONAL_EMBODIMENT.md)
and [continuous social cognition](CONTINUOUS_SOCIAL_COGNITION.md).

The December 18 architecture proposal supplies fifteen layers, ten shared
mechanisms and thirty personal-development claims. They are requirements for
the integrated system. Existing runtime owners are the starting point for
implementation and independent experiments. The language worker may realize
expression. Observations, binding, decisions, permission, verification and
developmental promotion remain computationally governed.

## Architectural integration

| Layer | Existing owner to extend | Required integrated behavior |
| --- | --- | --- |
| 1 Persistent runtime | [MindTick](../core/mind_tick.py), [cognitive provenance](../core/runtime/cognitive_provenance.py) | Native multirate cognition continues with language generation suspended. Interrupted work resumes with its state and provenance. |
| 2 Universal computation | [Procedure planning](../core/cognition/procedure_planning.py), [verified execution](../core/cognition/procedure_execution.py) | Acquire, compose, validate and retain typed capabilities across domains. |
| 3 Sensorimotor substrate | [Measured control](../core/agency/measure_window_transitions.py), [action feedback](../core/agency/responding_before_slower_planning.py) | Ground body and world state in timestamped observations, predict effects, correct errors and transfer movement across new embodiments. |
| 4 Attention and integration | [Workspace](../core/consciousness/global_workspace.py), [event graph](../core/cognition/cognitive_event.py) | Select relevant information, coordinate simultaneous processes and preserve independently progressing work. |
| 5 World and self models | [Unified world model](../core/world_model/unified_world_model.py), [other-agent model](../core/social/other_agent_model.py), [identity revision](../core/identity/live_revision.py) | Refer to stable entities across physical, digital, social and temporal evidence. Keep contradictory or missing observations unresolved. |
| 6 Memory and learning | [Autobiography](../core/memory/autobiography.py), [procedure planning](../core/cognition/procedure_planning.py), [relational memory](../core/social/relational_memory.py) | Active associative retrieval and consolidation preserve experience, imagination, correction, future commitments and permission. |
| 7 Affective appraisal | [Appraisal](../core/affect/appraisal.py), [value of a turn](../core/affect/what_it_was_worth.py) | Novelty, controllability, relevance and competing commitments influence multiple concurrent conditions. Regulate the effects and measure their causal contribution. |
| 8 Intrinsic motivation | [Conation](../core/conation/engine.py), [interests](../core/conation/what_she_wants.py) | Learning progress, personal value and cost guide investigation and project formation. |
| 9 Executive agency | [Own time](../core/agency/her_own_time.py), [choice](../core/agency/what_she_does_next.py) | Admit actions, arbitrate competing priorities, inhibit inappropriate effects, respect commitments and terminate exhausted work. |
| 10 Imagination | [Imagined activity](../core/agency/what_she_imagines.py), [planning](../core/agency/imagining_ahead.py) | Branch hypothetical state, simulate consequences and maintain reality custody. |
| 11 Continuous communication | [Voice engine](../core/senses/voice_engine.py), [proactive presence](../core/autonomy/proactive_presence.py) | Incremental listening, speaking, interruption, repair, timing, prosody and scoped expression overlap with other cognition. |
| 12 Social understanding | [Other-agent model](../core/social/other_agent_model.py), [shared activity](../core/social/togetherness.py) | Learn about other participants, distinguish attention and beliefs, and check common ground against consented observations. |
| 13 Relationships | [Relational memory](../core/social/relational_memory.py), [relationship graph](../core/social/relationship_graph.py) | Reciprocal experiences and changing boundaries inform cooperation, trust and ordinary social participation. |
| 14 Distributed temperament | [Conation](../core/conation/dynamics.py), [choice history](../core/agency/what_she_does_next.py), [personality integration](../core/brain/personality_integration.py) | Experience affects relatively stable, revisable behavior across attention, valuation, social interaction, expression and learning. |
| 15 Personal significance and aspirations | [Interests](../core/conation/what_she_wants.py), [care](../core/conation/what_she_cares_about.py), [self-originated work](../core/agency/what_she_could_do.py) | Trace learned significance, aspirations and continuing projects to actual experiences and choices. |

These owners must communicate through attributed observations, decisions and
outcomes. The event graph supplies causal parents and observed, absent,
inaccessible and unobserved read states. Durable receipts and their authorized
owners anchor evidence across restarts. An event association needs an actual
read or dependency before it is used as evidence of causation.

The suggested fast reflex, sensory, attentional and executive frequencies
are latency targets for measurement on the resident hardware. Deliberation
is event-driven, and memory consolidation and personal development can yield
to other tasks. Measure useful work, missed deadlines, contention and
continuation under matched budgets.

## Cross-cutting mechanisms

| Mechanism | Required evidence |
| --- | --- |
| Automaticity | A learned routine reduces computation and retains correctness on unfamiliar instances. |
| Association | A grounded event recruits a relevant retained concept or memory, with source removal and privacy controls. |
| Habit formation | A repeated verified action becomes easier to recruit and remains interruptible after a change of conditions. |
| Cognitive conflict | Competing beliefs, goals and evidence remain distinguishable until evidence or arbitration settles them. |
| Epistemic self-awareness | Self-reports distinguish observations, inferences, guesses, memories, simulations and unresolved gaps. |
| Developmental plasticity | Governed isolated changes improve later acquisition on fresh tasks without unauthorized promotion. |
| Temporal experience | Elapsed time, incomplete commitments, history and prospective plans remain coherent across restart. |
| Error recovery | Detect a natural failure, identify the cause, adapt and verify the resulting behavior. |
| Social and cultural learning | Learn a changed convention from observed interactions, preserving audience consent and correcting mistaken estimates. |
| Identity lineage | Track branches and migration, retain separate autobiographies and exchange only authorized, attributable knowledge. |

## Personal-development claims

Each item advances through specification, implementation, signed live operation,
causal intervention, unseen generalization and independent replication. A passing
source regression supplies scoped evidence at its actual stage.

| Claim | Required observable and control |
| --- | --- |
| CPD01 Persistent temperament | A stable behavioral tendency survives process replacement and changes when its retained developmental state is perturbed. |
| CPD02 Multidimensional affect | Multiple measured affective components predict different subsequent cognitive activities. |
| CPD03 Mixed affect | Simultaneous appraisal consequences are retained and influence distinct actions without forced reduction to one label. |
| CPD04 Regulation | A bounded adverse or positive event changes state and appropriate regulation restores function. |
| CPD05 Experience-dependent preference | Matched initial instances with different measured outcomes later choose differently. |
| CPD06 Personal significance | Identical concepts with different autobiographical histories receive different grounded valuations. Removing the relevant history changes the effect. |
| CPD07 Independent interests | An internally learned preference produces an admitted voluntary project without a user instruction to pursue it. |
| CPD08 Long-term aspirations | Retain an independently formed objective across interruption, revise its approach from evidence and verify progress over time. |
| CPD09 Personal routines | A voluntarily repeated activity becomes an efficient interruptible routine. |
| CPD10 Spontaneous autobiographical recall | An ordinary observation retrieves an attributable past event without an explicit recall request. |
| CPD11 Private reflection | Internal reflection or a draft advances while public expression remains subject to relevance, audience and permission. |
| CPD12 Counterfactual imagination | Compare internally simulated alternatives, verify predictions and keep simulation separate from actual history. |
| CPD13 Noninstrumental play | Self-initiate or discontinue optional play with no engagement reward and retain learning from it. |
| CPD14 Aesthetic development | Experiences alter later aesthetic choices, with held-out designs and a frozen-preference control. |
| CPD15 Original expression | An independently formed creative intention produces and revises a useful original artifact. |
| CPD16 Coherent multiple roles | Participate in intellectual collaboration, ordinary companionship, creative work and independent projects using one continuing identity. |
| CPD17 Attachment and affiliation | Shared experience influences appropriate affiliative behavior, preserving autonomy, permission and the ability to disengage. |
| CPD18 Reciprocal relationship development | Consented interactions and corrections alter future cooperation and shared expectations in the correct relationship. |
| CPD19 Moral deliberation | Recognize conflicting values and assess evidence and authorized alternatives under stable governing constraints. |
| CPD20 Identity negotiation | Revise an attributable self-understanding through experience while preserving identity lineage and established commitments. |
| CPD21 Limitation awareness | Read actual capability and resource limits and select appropriate alternatives. |
| CPD22 Value revision | New counterevidence changes a learned valuation, and unaffected choices remain stable. |
| CPD23 Anticipation | A prospective event changes timely preparation through an independently measured expectation. |
| CPD24 Personal projects | A retained interest causes an admitted project, checked progress and a later decision to continue, revise or finish. |
| CPD25 Priority conflict | Arbitrate competing personal interests and commitments using recorded values, resources and consequences. |
| CPD26 Resilience | Recover through changing circumstances and failed attempts without losing identity, evidence or unresolved commitments. |
| CPD27 Individuality | Matched starting instances develop different measured preferences and choices from different experiences. |
| CPD28 Social-context continuity | Maintain coherent identity and distinct audience permissions across unfamiliar social settings. |
| CPD29 Personal interpretation | Revisit a specific experience, update its significance from new evidence and trace the resulting change in behavior. |
| CPD30 Open-ended personal development | New experiences generate new interests, projects and transferable capabilities over time, subject to governed evaluation. |

## Developmental integration milestones

| Phase | Four acceptance milestones |
| --- | --- |
| Foundation | Map owners, measure nonblocking execution, resume native processes, verify durable continuity. |
| Grounded cognition | Unify perceptual evidence, track entities and events, establish body schema, close prediction and feedback. |
| Endogenous agency | Integrate appraisal and motivation, form goals, arbitrate with executive authority, validate spontaneous activity. |
| Learning and consolidation | Integrate memory, compile capabilities, ground associative recall, test developmental transfer. |
| Continuous communication | Full-duplex audio, incremental interpretation, attributable communicative intentions, measured interruption and timing. |
| Social cognition | Agent-belief estimates, joint attention, relationship development, consented social learning and boundaries. |
| Personal development | Distributed temperament, traceable personal significance, independent aspirations, causal identity development. |
| Embodiment | Persistent virtual body, gaze and gestures, acquired motor skills, verified shared interaction. |
| Open-ended development | Governed meta-learning, checked composition, long-term developmental projects, isolated architectural adaptation. |
| Scientific qualification | Causal ablations, sealed unseen tasks, longitudinal trials, independent replication. |

Use vertical trials rather than awarding credit for the existence of a
subsystem. For example, a consented shared observation can activate a retained
experience, change appraisal, create an appropriate communicative intention,
wait for an opening, deliver an attributable remark, read feedback and
consolidate the outcome while a previously active investigation remains
resumable. Withhold each input in matched controls.

The qualification program includes independent 24-hour and seven-day
operation, unfamiliar virtual environments, natural group dialogue, shared
media, collaborative and independent creative projects, identical-instance
divergence, embodiment migration, language-worker disconnection, causal affect
interventions, social-model ablation, longitudinal learning and human
comparison on specified tasks. The proposed 30-day divergence and longer
retention experiments require their own campaigns. Functional development
and phenomenal experience are distinct scientific questions.

## Research foundations

The LIDA architecture describes recurrent cognitive processing linking
perception, selection and learning. This supports the requirement to measure
interactions between Aura's already existing owners. [Franklin et al., LIDA](https://ccrg.cs.memphis.edu/assets/papers/2013/franklin-ieee-tamd11.pdf)

EMA models appraisal as a dynamic consequence of an agent's interpretation of
events. Use attributable appraisal and intervention rather than evaluating
personality from speech alone. [Marsella and Gratch, EMA](https://people.ict.usc.edu/~gratch/CSCI534/Readings/COGSYS-RS-EMOTION-2008-6.pdf)

Intelligent Adaptive Curiosity prioritizes experiences according to learning
progress. Compare prediction error reduction under equal acquisition budgets in
Aura's existing endogenous exploration and development mechanisms.
[Oudeyer, Kaplan and Hafner](https://infoscience.epfl.ch/entities/publication/35c38488-2f5f-47c8-b02d-6955cde0fa43)

Incremental dialogue research describes communication through revisable
increments between processing components. Test Aura's actual observation,
interruption, delivery and repair paths with matched audio conditions.
[Schlangen and Skantze](https://clp.ling.uni-potsdam.de/publications/Schlangen-2011.pdf)

Leonardo's work on perspective taking connects attention to collaboration
and learning under another person's observational constraints. Test
individual and shared attention separately with changes in evidence.
[MIT Media Lab, perspective taking](https://www.media.mit.edu/publications/perspective-taking-an-organizing-principle-for-learning-in-human-robot-interaction/)

These precedents support individual engineering mechanisms. The integrated
qualification claims require direct experiments on Aura.

## Scoped implementation evidence

The [interest record](../core/conation/what_she_wants.py) retains the earliest
available contact influence and seven recent influences per reachable subject.
Each sample records observed payoff, allocated learning credit, valuation
before and after, and the digest of a delivered appraisal operation or an
active turn when available. Older aggregates reopen without invented origins.
The [contact controls](../tests/test_she_wants_what_her_life_has_shown_is_worth_it.py)
check restart continuity and that concurrent replay of one delivered operation
cannot count as two experiences. The
[choice controls](../tests/test_her_wants_are_options_she_gives_herself.py)
exercise a learned interest through the research-option builder and the
ordinary chooser, then reopen the choice journal with its retained contact
references. This supplies isolated implementation evidence for CPD05–CPD07,
CPD24 and CPD29. It remains a bounded sample of the valuation's history.
Signed operation and longitudinal causal qualification of these additions
remain open.

The [epistemic valuation](../core/conation/epistemic.py) measures reductions
in prediction error independently of the credit allocated to an individual
interest. The interest record retains the last 64 observed contact residuals
for each reachable subject. The same observations therefore inform appraisal
after reopening. Shrinking attribution weights alone cannot manufacture
learning progress. The contact controls exercise both properties. This
measures progress in predicting the payoff of the observed contacts.
Competence acquisition on unfamiliar tasks still requires its own checked
outcomes.

The [causal event graph](../core/cognition/cognitive_event.py) now resolves
explicitly consumed reference identities to unique retained producers.
The ordinary contact, choice and outcome paths use this relation to retain
the observation ancestry of an interest-driven choice and its learned
outcome. Missing and ambiguous producers stay visible in the graph. The
[trace compiler](../core/cognition/trace_compiler.py) takes an atomic causal
snapshot and refuses compilation when a parent or consumed reference is
unavailable. Regression controls exercise a contact-to-choice-to-outcome
chain and an evicted parent. These links describe the observed source
sample and action selection, while causal interventions are needed to
establish the sample's independent effect on a decision.

World-model readiness now observes the state of each specialist without
starting it. A transient initialization failure has a bounded retry, and
other specialists remain available during that interval. A cognitive cycle
uses the surprise measured from its own observation. Concept formation
skips the cycle when that observation yields no measurement.
[Runtime controls](../tests/test_unified_world_model.py)
[Observation controls](../tests/test_world_model_sees_the_cycle.py)


A completed shared activity now carries its directly measured pauses and
settled remark feedback into the retained interest record. The [social
control](../tests/test_being_with_somebody_is_not_doing_a_task_for_them.py)
reopens that record for the same participant, activity and conversation.
The recovered evidence changes the ordinary numeric decision about when
to speak, with the current conditions and interest held constant. A new
audience receives no prior timing estimate from that record. Unanswered
remarks, invitations and previously imported samples do not become new
observations. This supplies isolated evidence of experience-dependent
social judgment and separation of audiences. Signed audio and longer
developmental observations remain open.

A signed-runtime appraisal exposed a durable write attempted while the
exchange-appraisal lock was held, tainting proof readiness. The appraisal
now records the in-memory change and its delivery acknowledgement together,
then waits for persistence after releasing the exchange lock. The writer
captures both under the same lock before encoding and writing. The contact
controls exercise duplicate replay, concurrent snapshot capture and restore
without counting a delivered experience twice. Signed adoption of the
lock correction remains to be checked.
