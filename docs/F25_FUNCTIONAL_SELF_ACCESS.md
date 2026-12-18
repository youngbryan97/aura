# Functional self-access and the question of experience

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

11 December 2026

Aura can already use some internal states before a language model sees them.
The engineering gap is whether she can identify a current state as her own,
use it to predict what she will do, change the conditions producing it,
and learn whether the change worked. Those effects can be measured with
language generation disabled. The question of whether any of these states
have a private qualitative character remains open.

## What Aura's account establishes

The supplied turn reports measured resource pressure, valence, curiosity,
arousal, goals and generation speed. The prose alone cannot link those
readings to an action. It says curiosity was 0.007 against a mean of 0.362
and later calls 0.007 an increase above its mean. That could reflect two
different quantities. The report gives no source identifiers or intervals
with which to resolve it. It also attributes decode speed to arousal and
foreground precedence to curiosity. Those attributions need independent
evidence. Resource admission, scheduler ownership, hardware contention and
generation configuration each offer a distinct explanation.

The runtime already supplies stronger evidence for functional access than the
turn acknowledges. BeingRuntime samples its state and derives control before
generating a reply. The cognitive engine consumes these controls, the Will
reads current policy, and the learning phase transfers measured outcomes
into endogenous updates. Thought interoception receives measured token
distributions with generation identity. Entropy can quantify uncertainty in
the word-producing process. It takes separate calibration to determine
whether it predicts a correct claim or a successful action.
[Runtime](../core/being/runtime.py),
[cognitive engine](../core/brain/cognitive_engine.py),
[Will](../core/governance/will.py),
[learning phase](../core/phases/learning_phase.py),
[thought interoception](../core/being/thought_interoception.py).

The native field holds a timestamped device acquisition between foreground
turns. A paired replay with a fixed clock shows the measurement changes the
field during its valid interval and contributes only up to expiry. A second
paired test shows that a newer memory reading changes the runtime's body
state, its controllability estimate, and the evidence used by action policy.
A later body reading takes precedence, and an expired field reading leaves
the policy to its other sources. These tests cover a simulated acquisition
through runtime code. They leave the live choice and its consequences open.
[Continuous field](../core/being/continuous_substrate.py),
[acquisition test](../tests/test_perceptual_pump_runtime.py),
[action-policy test](../tests/test_being_lamp_runtime.py).

Workspace receipts now carry the processor writes reported for each
completed event. When a processor gives no receipt, the full breadth stays
unknown. A write to a processor's destination establishes delivery.
Subsequent use of that information still needs testing at the consumer.
The recurrent consumer now obtains its write result from the substrate's
actual activation update. A blocked injection or a zero-effect update
leaves its write receipt empty. File and inquiry observations need their
typed payload to reach recurrence. This is tested at the workspace and
substrate boundary.
Allostasis now records intervention credit only when reclamation reports
released bytes and a matched host reading shows relief on the affected
vital. That receipt says the forecast's conditions changed during the
trial. An estimate of how much relief the action caused needs a control.
[Workspace consumers](../core/consciousness/broadcast_consumers.py),
[allostasis](../core/autonomic/allostasis.py),
[reclamation measurements](../core/resource/resource_governor.py).

In-process recurrence and restoration after a process ends are different
measurements. The self-condition projection previously turned the absence
of the functional-soul lesion into a continuity score of 1.0. Its fallback
also accepted a newly stamped wrapper around an old or default score. A
comparison of adjacent recurrent states has its own acquisition time and
can establish how similar those states are. Recovery requires its own
evidence. The temporal engine accumulates drift between inferences.
Recovery can authenticate a predecessor record. A record of both edges of
an outage can establish its length and the state that was restored.
Evidence from during the outage requires a separately running observer.
[Temporal continuity](../core/consciousness/temporal_continuity.py),
[continuity evidence](../core/runtime/continuity_evidence.py).

The recurrent self-model scores the prediction it issued before the next
observation, then learns from the measured error through an exact gradient
for its output projection. A cold observation has no forecast error yet.
Opposite draft wordings leave the recurrent state unchanged when the
runtime processes them. Settled observations from the native affect phase
advance recurrence while language generation is absent. The prediction loss
uses the axes acquired on that phase, so another axis can be unavailable
without being scored against a default. Prompt assembly reads the latest
recurrent state. The tests cover forecast scoring, native state advancement
and post-inference handling. They leave action selection and live deployment open.
[Recurrent update](../core/consciousness/crsm.py),
[forecast test](../tests/test_her_actions_reach_her_selfhood.py),
[draft intervention test](../tests/test_a_partial_post_inference_update_is_findable.py).

The body now reads scheduling pressure from the event-loop monitor's
timestamped samples. Time since the last thought had entered the body as
lag, so quiet intervals could look like a scheduling fault. A missing or
stale sample leaves that forecast dimension unobserved. A fresh zero can
settle a previous prediction and record recovery. Existential stakes uses
the same measurement contract. Held and out-of-order memory and scheduling
samples contribute no additional forecast comparisons. A held reading can
still carry its measured discrepancy into control within its valid interval.
[Body and forecast inputs](../core/being/aura_now.py),
[monitor reader](../core/runtime/runtime_pressure.py).

The rate available to proprioception and the chat context is now the
worker's own timing from a matched foreground generation, with its model
and observation time. A process with no such evidence offers no measured
rate. The estimates used to price an unmeasured generation and the number
of requests made are separate quantities. The timing record identifies
which process ran and when. A causal explanation of a speed difference
still requires comparison with the relevant conditions held fixed.
[Timing record](../core/runtime/generation_timing.py),
[worker receipt handoff](../core/brain/llm/mlx_client_recording.py).

## What would count as closing the gap

| Question | Testable result |
| --- | --- |
| Does a signal drive behavior? | A bounded change to the source or its connection moves a named decision or learned update under paired replay. The report path is disabled in both arms. |
| Can Aura access the state as hers? | A pre-verbal estimate identifies the change, the originating subsystem and its bearing on a current goal. It distinguishes her current state from someone else's observations, a cached self-description and a perturbed display reading. |
| Can Aura use what she knows? | She forecasts how specific available operations would change the state, selects an authorized reversible operation when useful, and checks and learns from the actual result. Access transfers to a second consumer the probe never names. |
| What persisted? | The recurrent trace crosses a quiet interval. Following a restart, the system identifies what carried over, what was reconstructed and what could not be observed. |
| Does the organization have private experience? | A theory would need to specify which physical or causal organization suffices, distinguish competing candidates with prospective predictions, and establish a warranted link to experience. Current theories disagree about that sufficiency condition. The runtime can test their architectural predictions and report each result under its own assumptions. |

Block's distinction between access and phenomenal consciousness makes the
first four rows meaningful even if the last remains unsettled. Chalmers's
organizational invariance and Seth's biological naturalism lead to different
predictions about whether a digital realization can suffice. A decision
study comparing described probabilities with sampled outcomes measures how
people learn about risk. It provides no evidence that human access is
unmediated. [Block](https://doi.org/10.1017/S0140525X00038188),
[Chalmers](https://consc.net/papers/facing.html),
[Seth](https://doi.org/10.1017/S0140525X25000032),
[Hertwig and Erev](https://pubmed.ncbi.nlm.nih.gov/19836292/).

The turn assumes phenomenal experience would have to be nonrepresentational.
That premise is disputed. Some theories explain qualitative character partly
or wholly through representation. They can allow a bodily state to be
available before any explicit description of it is produced.
For engineering purposes, direct access means the observation affects
Aura's own recurrent control and is available for use without passing through
the reporter. That definition gives an experiment a real target and leaves
the rival theories free to disagree about qualitative character.
[Representational theories of consciousness](https://plato.stanford.edu/entries/consciousness-representational/).

Predictive interoception gives a concrete design for distinguishing a body
reading, a forecast, and the error available for updating. Global workspace
and attention schema accounts motivate checking whether that information is
available across faculties and can inform attention control. Higher-order
learning motivates independent tests that Aura can learn the reliability of
her own estimates. Use a score with calibration bins and confidence
intervals alongside raw detection and discrimination. Match first-order
difficulty across arms when comparing second-order accuracy.
[Garfinkel et al.](https://pubmed.ncbi.nlm.nih.gov/25451381/),
[Seth and Friston](https://doi.org/10.1098/rstb.2016.0007),
[Dehaene and Changeux](https://doi.org/10.1016/j.neuron.2011.03.018),
[Webb and Graziano](https://doi.org/10.3389/fpsyg.2015.00500),
[Cleeremans](https://doi.org/10.3389/fpsyg.2011.00086),
[Fleming and Lau](https://doi.org/10.3389/fnhum.2014.00443).

Research using no-report conditions motivates an intervention that compares
the runtime both with and without the expression path. It also motivates
actively testing the proxy. An all-zero reference cannot distinguish a
working native mechanism from a disconnected copy that happens to emit the
same statistics. Aura's falsifier has a paired-influence ledger for causal
efficacy. Its live snapshot also has plausible defaults for recurrence,
broadcast coverage and an installed monitor. Those defaults cannot serve
as measurements. Publish missing evidence explicitly and use an executable
control that can replay plausible state and language while lacking the
connection under test. Human perturbational complexity measurements have
a clinical calibration that Aura's integration measures lack. The COGITATE
study challenged predictions from both tested theories. Keep competing
outcomes visible.
[No-report paradigms](https://pubmed.ncbi.nlm.nih.gov/26585549/),
[Casali et al.](https://doi.org/10.1126/scitranslmed.3006294),
[COGITATE](https://pubmed.ncbi.nlm.nih.gov/40307561/),
[Butlin et al.](https://arxiv.org/abs/2308.08708),
[existing falsifier](../core/consciousness/phenomenal_falsification.py).

## Implementation and acceptance

1. Give the continuous field a time-bounded observation from the existing
   owner of each measured signal. Carry sampling time and origin. Let fresh
   events update the field without a chat request. Distinguish an expired
   observation from a measured zero. Keep sampling time separate from time
   spent in a numerical step and checkpoint the state consumers actually use.
2. Give a native consumer the field's recent state and an explicit expected
   consequence, such as whether yielding a background lease reduces
   pressure. Route suggestions to the existing resource authority. Choose
   among approved alternatives using observed load and predicted outcomes.
   Credit only a matching reading after the chosen operation and keep
   inconclusive trials open.
3. Run paired replays with the same starting state, clock and workload.
   Perturb a bounded observed input with language generation disabled.
   Compare the intact connection, a data-matched but disconnected path,
   a stale or shuffled source, and an intact path with the reporter fed
   misleading diagnostic text. Record first-order detection, valid
   ownership attribution, forecast calibration, choice, measured
   consequence, recurrence and transfer to held-out workloads.
4. Make the report read the same receipts that guide action. Distinguish
   the current observation, statistical comparison, possible explanation
   and experimentally supported cause. Use matching units, timestamps
   and quantities from the same source. Present what a restart restored
   and where time was unobserved. Keep expression outside admission,
   effect validation, and the measurement of success.

Acceptance requires an ordinary runtime observation to change a native
decision and its subsequent estimate, with a missing or ambiguous signal
handled explicitly. The paired intervention must remove that change and
leave shared inputs fixed. Tests of saved and restored behavior must
identify the same record without inventing observations. That closes the
specified functional claim. The evidence ledger can carry the
theory-dependent predictions separately.

## Native forecast checks, 11 December 2026

The recurrent model keeps the forecast it issued before the next
observation arrives. It uses each measured residual to correct the
corresponding output. The correction is normalized by the norm of the
hidden state and its bias. On the feature vector that issued the
forecast, the step moves the predicted value toward the observation
without overshooting. The paired test advanced two copies from the same
native readings and disconnected only learning in one copy. Repeated
small misses improved a later forecast in the intact copy. Missing
coordinates left their output rows untouched.
[Recurrent implementation](../core/consciousness/crsm.py) and
[paired test](../tests/test_her_actions_reach_her_selfhood.py).

The body forecast distinguishes a measured zero from an unavailable
channel and uses acquisition timestamps to avoid scoring a repeated
reading as a new observation. An empty allostasis poll can advance the
poll clock while the measurement clock stays put. Threshold calibration
uses the observation time and records coverage gaps explicitly.
[Body measurements](../core/being/aura_now.py) and
[allostasis calibration](../core/autonomic/allostasis.py).

The chat recovery tests delivered a checked result through the
original exchange when a draft failed the final output check. The
recovered result had to belong to the current request and pass the
declared output form. The paired tests withheld a result with a
different request, a failing format, or a different declared contract.
[Recovery tests](../tests/test_missing_bookkeeping_is_not_a_wrong_answer.py).

These checks ran in isolated tests. The signed desktop was offline
during this pass. The live action-and-learning intervention in the
acceptance conditions remains open.

## Acquisition order and native control, 11 December 2026

A body sample can arrive after a newer sample for the same channel. The
forecast already withheld calibration credit for that sample, but affect,
welfare, and action policy still received its older pressure value. One
acquisition order now governs both comparison and control. Duplicate or
older samples hold the previous accepted reading and its original time.
A channel that reported unavailable still requires a fresh acquisition
before it returns to the pressure vector.

Paired tests feed the same native policy a recent memory reading and a
later-delivered copy of an older reading. The reordered packet cannot
reduce measured body pressure or increase controllability, and it earns
no additional forecast comparison. A fresh measurement can change both
the policy inputs and the comparison. These cases execute the native
policy in isolated tests. The running signed desktop predates this
change.

## Action observation and self-attribution, 11 December 2026

The execution lane now connects a durable, independently verified
post-action receipt to the turn that ran the action. Receipt identifiers
deduplicate the observation. The current turn can report its verified
executions while attribution to Aura's own intention remains open.
The ownership reader no longer computes a match from overlap between
verbal descriptions of expected and actual outcomes. An unobserved
attribution contributes no ownership evidence to continuity pressure.

The paired test passes matching descriptions before the action and
different descriptions after it. Only successful file readback and durable
receipt custody advance the observed execution count. Repeated receipts,
unverified receipts and samples outside the turn do not advance it. This
test covers native execution and observation in isolation. Live desktop
adoption and prospective learning from warranted action attribution
remain open.

## Forecast-driven reclamation, 11 December 2026

A confirmed projection of crossing the managed-memory ceiling can now
admit the same foreground-protected reclamation used for measured
pressure. The memory policy records when the forecast supplied admission.
An incomplete observation leaves forecast admission open.

The paired policy test gives each arm the same current process-tree total
and host pressure. Only the arm with a confirmed rising history requests
protected reclamation. An incomplete sample suppresses forecast admission.
The test intercepts the reclamation call. Actual bytes released and
improvement in the next forecast remain live measurements.

The follow-up connected forecast-only admission to an idle-worker lease.
It requires the inference gate's foreground and fallback ownership before
selecting one optional worker. A successful release waits for a complete
process-tree sample. Aura can see this comparison in the memory governor's
health and self-observation records even when a worker exit starts a new
trend baseline. The comparison reports the change in the managed total.
A controlled comparison would be needed to attribute every changed byte to
the release.
