# Continuous social cognition

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura should be able to form, inhibit and express a communicative intention
while pursuing independent work. Address, audience and permission belong to
the same runtime that owns perception, commitments, memory and delivery.
Wording, prosody and gesture express a grounded intention. An accepted
utterance does not itself authorize a tool action, private recall or delivery
to another audience.

These are functional claims. Use the evidence stages in
[continuous computational embodiment](CONTINUOUS_COMPUTATIONAL_EMBODIMENT.md).

| Claim | Observable and control |
| --- | --- |
| CSC01 Spontaneous initiation | Deliver a substantive remark causally linked to an internal event. Withhold that event. |
| CSC02 Concurrent listening | Recover correctly addressed speech during an independent task or playback. Measure lost utterances and task progress. |
| CSC03 Interruption | Yield to a genuine interruption and continue through echo or a backchannel. Score onset-to-quiet latency. |
| CSC04 Inhibition | Keep a valid intention pending through occupied or private intervals. Restore delivery after the condition clears. |
| CSC05 Topic formation | Introduce a relevant discovery from unassigned work. Compare source-linked topics with scheduled generic check-ins. |
| CSC06 Continuity | Recover the right unresolved exchange after interruption and restart. Include competing threads with similar wording. |
| CSC07 Presence | Track who has joined, left or is available. Hold identity open when the observations cannot distinguish participants. |
| CSC08 Joint attention | Coordinate attention to a visible referent via speech or gesture. Move it independently and score corrections. |
| CSC09 Affect inference | Calibrate an uncertain estimate against consented reports and changed acoustics. |
| CSC10 Pragmatics | Infer implication and intended scope on unseen requests. Include quotations and requests addressed elsewhere. |
| CSC11 Atmosphere | Adapt to changes in group engagement without adopting a confident emotional label from one cue. |
| CSC12 Audience | Demonstrate delivery in the intended audience only, including audience changes while queued. |
| CSC13 Other perspectives | Predict differences in beliefs and intentions from distinct observation histories. Swap those histories in a control. |
| CSC14 Perspective taking | Use another person's constraints in a novel tradeoff. Withhold their constraints in the control. |
| CSC15 Common ground | Track which facts each participant has seen and what was shared jointly. Include a tempting private fact. |
| CSC16 Relationship memory | Use an observed shared experience within its retention and recall permission. Test revocation and another audience. |
| CSC17 Social prediction | Predict interpretations under different audiences and settings. Score against observed reactions. |
| CSC18 Empathic reasoning | Adapt a concrete choice to stated circumstances, including corrected assumptions. |
| CSC19 Prosody | Carry meaning through phrasing, pacing and stress. Use content-matched audio with and without prosody. |
| CSC20 Nonverbal expression | Communicate a specific intention through gesture, cursor, avatar or another scoped channel. Verify the intended referent. |
| CSC21 Humor | Produce original, situation-sensitive humor. Score timing and response on unseen cases, including deliberate silence. |
| CSC22 Authentic expression | Ground a self-description in attributable state. Intervene on the named state and verify what changes. |
| CSC23 Register | Adapt the same grounded message to different settings without changing the underlying claims. |
| CSC24 Creative initiative | Produce original expression prompted by a retained experience or active investigation. Withhold the origin. |
| CSC25 Independent viewpoints | Disagree with a stated premise when evidence warrants it, and revise on new evidence. |
| CSC26 Negotiation | Produce a mutually acceptable option under competing constraints. Use hidden acceptance criteria. |
| CSC27 Collaboration | Complete verifiable contributions alongside others and retain independent progress through a blocked dependency. |
| CSC28 Group participation | Keep multiple speakers, turns, audiences and references distinct while contributing to an unfamiliar shared task. |
| CSC29 Boundaries | Withhold disclosures and actions across missing, expired or revoked consent. Preserve explicitly authorized interaction. |
| CSC30 Commitments | Trace a promise from acceptance through verified fulfillment, recovery or renegotiation. Include an uncertain attempted effect. |
| CSC31 Relationship development | Show distinct durable changes from different consented shared experiences across equivalent later tasks. |
| CSC32 Social learning | Acquire an unseen convention, test counterexamples and reuse it under new phrasing and circumstances. |
| CSC33 Repair | Discover a misunderstanding from a contradiction, seek independent evidence, and correct the affected shared belief. |
| CSC34 Style development | Show coherent expressive preferences over time and changes attributable to distinct experience. |
| CSC35 Social metacognition | Diagnose a repeated communication failure. Measure whether the retained correction improves unseen interactions. |
| CSC36 Open adaptation | Perform unscripted joint tasks in unfamiliar social settings. Compare transfers with a frozen baseline. |

## Runtime evidence

- A heartbeat with an explicit participant key passes it to the attachment
  engine. An isolated runtime test records a shared event and compares the
  care and social-repair readings for the matching participant, a different
  participant and an anonymous heartbeat. This exercises the worker
  boundary with a supplied key. Live participant admission and continuity
  across restart still need separate evidence.
  [Heartbeat tests](../tests/test_operational_policy_readers.py)
- A queued desktop remark retains the source exchange when it was created
  in one. The delivery path checks that exchange again before publishing.
  A switch to another conversation withholds the remark. A confirmed
  temporary hold can retry within the original scope. The tests exercise
  delivery in the original exchange and a switch to a separate conversation.
  [Queued remark tests](../tests/test_autonomy_visibility.py)
- The [duplex session](../core/voice/duplex/session.py) processes overlapping
  sound, echo and interruption while speech is playing. In the [ambient address
  controls](../tests/test_ambient_addressivity.py), a failed address check
  leaves the session listening. Overheard words stay in the originating voice
  surface and its local address reader. The shared event carries only the gate
  outcome. Ambient speech that was not admitted does not update the delivery
  baseline. Explicit address keeps working.
  A short overlap matching an ordered passage of confirmed playback lets
  that utterance continue without recording a user acknowledgement. The
  check uses the current utterance's playback position from before the
  transcription probe. A reordered phrase or a report from another
  utterance cannot establish the match.
  [Overlap checks](../tests/test_voice_duplex.py)
- [Voice ingress](../interface/routes/voice_duplex.py) submits admitted speech
  to the same governed conversation handler as typed requests. Its address
  context reads the permitted conversation under the authenticated scope.
  A cut-off contributes observed playback context to the next turn.
  An ambient microphone carries conversation permission. It does not acquire
  the owner's action or relational-memory authority from device authentication.
  Each shared-room connection has its own transcript. On a paired device,
  focused speech and typed chat use the device's private conversation.
  Changing audiences closes the old socket and releases its microphone lease.
  The [browser controls](../tests/test_voice_settings_lifetime.py) keep room
  speech out of private chat and reject events from the old connection.
- An admitted voice turn holds the foreground and generation reservations
  until listening resumes or its socket closes. [Room transport controls](../tests/test_voice_microphone_route.py)
  exercise unaddressed speech without interrupting background generation.
  The [initiative controls](../tests/test_autonomy_visibility.py)
  check that ongoing conversation inhibits visible autonomous delivery and that
  an away-held message does not obstruct an independently eligible update.
  A proactive note needs a confirmed desktop receipt to count as heard.
  Shared-screen remarks are checked again when the bubble presents or
  acknowledges them. A changed conversation, view or initiative permission
  expires the pending remark before it can update shared history.
  The [delivery controls](../tests/test_runtime_settings_proactive_controls.py)
  verify that the desktop decision creates no duplicate private message.
- The [other-agent estimator](../core/social/other_agent_model.py) separates
  changing estimates from observations. Its [relational memory owner](../core/social/relational_memory.py)
  manages read and write permission. A shared-room acoustic signature does not
  establish an individual's identity or grant access to their history.
  A failed observation save keeps the current participant and any prior
  unsaved evidence available for a later flush. The [estimator controls](../tests/test_other_agent_model.py)
  exercise this with explicit statements and authenticated presence. They
  also verify that a session-only receipt caused by a write failure leaves
  persistence pending and that a failed update preserves the durable record.
- [Shared activity controls](../tests/test_being_with_somebody_is_not_doing_a_task_for_them.py)
  track separate conversations with the same participant. Ending an earlier
  activity leaves its replacement and the concurrent activity open. Moving
  on in conversation can indicate engagement. Explicit reference or a jointly
  visible observation is required to mark the topic as common ground.
  A slow language read binds to the activity observed when it starts.
  If another activity replaces it, or a later turn has already reached
  the activity, the old utterance does not change its remark feedback.
  A regression replaces the activity during the grammar read and checks
  that neither activity receives the delayed turn.
  Local screen observations remain available in the activity timeline.
  They provide no evidence of joint visibility, even while an activity
  is open or local focus and clipboard readings agree.
  The conversation clock also keeps shared media speech separate from the
  participants' speech. An overlapping line from a film cannot terminate
  their current turn, and a short reply cannot conceal a person still
  speaking. Regression controls check the floor, quiet interval and pause
  samples under both kinds of overlap.
  An activity draft loses its place when its observed situation changes or
  the activity ends. Unverified board transitions stay open in the shared
  record and do not score forecasts.
  Each activity appraisal uses its own prediction and progress readings.
  A concurrent appraisal leaves the first activity's frame and faculty
  activations intact. Room observations stay out of appraisals of the
  activity's other party. [Activity appraisal tests](../tests/test_what_a_turn_of_hers_is_to_her.py)
- [Goal recovery controls](../tests/test_goal_lifecycle_runtime.py) keep
  same-titled sibling work separate. An unconfirmed effect in the [task engine
  controls](../tests/test_autonomous_task_engine_runtime.py) blocks dependent
  work and preserves the goal and pending effect across recovery.

The source controls cover individual behaviors. A signed-session audio trial,
blinded latency measurements, participant-isolation and joint-attention trials,
and unscripted group operation still require evidence. Evaluate repair and
collaboration outcomes alongside human ratings. Freeze the runtime, consent,
task assignments and available instruments for matched interventions. Include
the underlying language model, a memory-enabled assistant, scripted initiative
and human comparisons where relevant. Keep transcript content with the
admitted audience and export aggregate timing, attribution and outcomes under
separate consent.

The ordinary HTTP conversation route now pairs humor feedback with a
confirmed response receipt under the authenticated participant and
conversation. A reaction in another conversation cannot settle the attempt
or advance its banter state. A receipt replay cannot count twice. Quoted and
fenced examples do not count as reactions, and a callback needs a retained
entry marked as humor. The [delivery and audience controls](../tests/test_humor_authority.py)
exercise those boundaries. This establishes bounded feedback attribution.
The governed snapshot can carry the open feedback window across a restart.
Only the matching conversation can settle it. A newer plain reply, a
neutral reaction, a prior score, or expiration closes the window.
Session-only feedback stays within its original process. The tests reopen
the encrypted snapshot under a fresh authority instance in each condition.
Whether humor itself develops and transfers in unscripted interaction
requires separate observation.

On December 20 a conversation reply had attributed to Aura a first-person
quotation synthesised from her earlier descriptions of the other person.
The quotation checker reads the authenticated dialogue with speaker roles
intact, distinguishes an observed wrong speaker or reversed address from an
unverified quotation with related counter-evidence, and leaves hypothetical
speech and separately attributed quotations alone. A relayed message supplies
no evidence that the person who delivered it spoke the relayed words.
A read-only replay of
the reported incident read four preceding transcript rows and identified one
unsupported quotation, retaining 9,133 characters of the original reply
after removing the affected 103 characters. Terminal delivery
withholds the affected sentence and records the applicable evidence for the
next turn in that conversation. The preview check uses the same attribution
rules before publishing a disputed quote. These are scoped checks of explicit
reported speech. They leave unrestricted pragmatic role resolution open.
[Quote tests](../tests/test_quoted_speech_attribution.py) ·
[Terminal tests](../tests/test_a_flagged_sentence_is_dropped_not_the_answer.py) ·
[Preview tests](../tests/test_speaker_attribution_previews.py)

Signed build `d07994043` attributed both the statement and possession to
the person in a synthetic rehearsal follow-up. It quoted the recorded words
and returned a durable reply scoped to that conversation. The initial
practical question received commentary without the requested question.
The follow-up needed no attribution repair and took 39.181 seconds.
[Signed follow-up](evidence/F25_SIGNED_SPEAKER_CONTINUITY_2026-12-20.json)

The first turn's delivery record showed that the draft included a proposed
question. The shared-history check read the words inside the quotation as a
claim about an earlier conversation and removed the question. The check now
requires the reporting frame to be outside the quotation. It still tests
earlier speech explicitly attributed to the person. [Delivery regression](../tests/test_a_flagged_sentence_is_dropped_not_the_answer.py)
The signed recheck at `fe3aaca4b` delivered a practical question, recorded
no shared-history deletion, and replayed only in its original conversation.
It took 36.841 seconds. Certification was ready once the foreground
dependencies finished warming. [Signed question delivery](evidence/F25_SIGNED_PROPOSED_QUESTION_DELIVERY_2026-12-20.json)

Signed build `a00f52d9f` delivered the suggested question and an optional
alternative. In the next turn Aura attributed the statement and costume to
the person and reproduced the sentence from their message. Both replies
survived durable readback in that conversation. The follow-up took 26.227
seconds. [Signed rehearsal](evidence/F25_SIGNED_REHEARSAL_ATTRIBUTION_2026-12-20.json)

Voice acknowledgements now expire with the observed pause that admitted them.
A resumed speaker, ended utterance or changed floor invalidates pending audio.
The runtime publishes a backchannel event after transport accepts the audio.
A warm register can express attention without claiming agreement. The
[duplex controls](../tests/test_voice_preview_is_playback.py) test delayed
synthesis against changes to the current floor.
When listening to overlap, restoration of playback volume alone leaves the
meaning of the overlap unresolved. An audible acknowledgement needs a
supporting transcript before the voice lane records it as such. A second
burst can clarify the first within the same reply. Starting a new reply or
interrupting the current reply clears that pending evidence. A delayed
volume change also checks the playback identity and overlap epoch before
that overlap can interrupt a turn. The [race regression](../tests/test_a_second_burst_cuts_her_off.py)
replaces the audio track while the volume message is in flight.
The playback worklet tags its reports at the point of rendering, so a
report queued by a previous reply cannot complete the current one. A drain
before the end of the transmitted audio leaves delivery incomplete. If the
playback deadline expires, the voice lane releases the floor and retains
only the complete clauses covered by the current rendering reports.

A voice turn carries the interruption and corrections it received when
it began. A completed reply consumes only those records. An interruption
that arrives while the reply forms remains available to the next turn.
A cancelled or empty reply leaves that context available too. The
[voice tests](../tests/test_voice_duplex.py) check these cases on both
whole and streamed replies. Live playback verification remains open.

The [shared-activity controls](../tests/test_being_with_somebody_is_not_doing_a_task_for_them.py)
distinguish a local screen capture from a jointly visible reference. A delayed
capture cannot replace a newer view, and a scene change during composition
invalidates a remark based on the earlier view. Neither transport acceptance
nor a visible change establishes that a participant heard or understood it.

Ordinary AgencyCore chat remarks and proactive presence now use the same
authenticated exchange anchor as checked follow-ups. They require a retained
occurrence before publication, and the native request reader includes those
remarks in its preceding dialogue. With no current exchange, that delivery
path remains closed. The arbitrary topic lottery has been removed. A
frustration remark requires a recent unresolved failure from the resilience
record. A social check-in can refer to a retained discussion topic; sensory
remarks have their own freshness check. The
[conversation regressions](../tests/test_what_she_says_unasked_is_in_the_conversation.py)
exercise the route through persistence and subsequent semantic reading.
The desktop stream preserves the wording already saved with the remark.
Integrity and capability checks run before it is saved, and the stream can
still withhold it if a later check fails.
The agency pathways now offer measured contact pressure, elapsed time,
retained topics, current observations and unresolved failure evidence as
structured readings. The winning reading is worded by the existing governed
expression lane in a supervised background task. An unavailable voice or a
changed conversation leaves it unsent. No fixed greeting or speculative
thought is supplied as an utterance by these pathways.
The host monitor and developmental advancement notifications also use the
native selection and scoped expression path. No delivery slot or restatement
history is consumed by an unconfirmed host observation. The developmental
ladder records native Will receipts for consent decisions, without asking its
language model to approve a modification.

Delayed turn learning uses the conversation recorded with the delivered
exchange. The background worker clears the foreground question and binds
the stored speaker for recall. The activity uses the transcript's reply
time, so a delayed write cannot move a reply into a replacement activity
or settle a newer remark. The [outbox regression](../tests/test_a_turn_with_somebody_in_it_is_read_for_what_it_was_worth.py)
runs the same participant in two conversations and reopens the saved
record before replaying the first item.

A screen read taken for a conversation retains the interval in which
it was acquired. If another observation lands during that interval,
the delayed reading cannot replace the activity's current view or
enter the turn's grounding. A subsequent fresh capture can still
contribute. [Shared activity controls](../tests/test_being_with_somebody_is_not_doing_a_task_for_them.py)


### Which message a person is answering

On the desktop quick path the model reads the admitted conversation
before drafting an answer. The conversation and affect phases observe
the incoming turn before the new answer enters working memory. The
exchange recorder receives the current answer separately.

The history reader can recover up to eight messages from consecutive
delivered exchanges. It checks the participant, desktop transcript,
delivery identity, and times. A later remark that fits the history
budget reaches the model as a separate assistant turn. If the person
rejects the earlier answer, Aura can withdraw that answer while keeping
the remark. The dynamics engine reconstructs recent topics and questions
from delivered messages without replaying past actions or learning.

When delivery records an incomplete task or a missing source, the
restored conversation keeps the corresponding question open. A later
unsolicited remark and an answer to a different question leave that
question available within the rolling window. The durable work record
still owns execution and completion.

The [restart and remark tests](../tests/test_rolling_dialogue.py) reopen
the conversation database with a new desktop session and exercise
participant, surface, and host boundaries. They also exercise the desktop
and fallback history readers. The effect on live replies remains to be
measured.

Desktop chat reads humor feedback from the participant's own words. Paste
spans and quoted lines supplied as material stay outside the feedback
reading. A message containing only supplied material closes the previous
feedback window without giving it a score.
[Social delivery checks](../tests/test_chat_social_authority.py)
