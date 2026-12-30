# Demonstrations, evidence and related work

Status · Guide to the public demos and their evidence

Start here if you want to see the desktop app in use. The recordings go from
conversation and browser interaction to game control, code repair, document
export, and watching a video together. Demo 08 follows a full game of chess
against Stockfish 19.

A recording shows what happened once. A controlled experiment can tell you
whether changing a software component made a difference. The
[plain-English tour](PLAIN_ENGLISH_GUIDE.md) explains the design, and the
[scientific source map](SCIENCE_AND_SOURCES.md) traces the neuroscience,
human studies, mathematical methods, and related ideas. It includes a
bibliography for following those sources.

## Contents

- [Demo 08](#demo-08) · [Recorded demos](#recorded-demos) · [How to read the evidence](#what-kind-of-evidence-is-linked)
- [Talk with Aura](#interaction) · [Remembering and recall](#memory) · [How state can change a reply](#steering)
- [How the parts work together](#cognitive-architectures) · [Reasoning](#reasoning) · [Learning](#learning) · [Taking action](#agents)
- [Internal condition](#affect) · [Keeping the app running](#runtime) · [Engineering tools](#engineering)
- [Subjecthood research](#isc) · [Measurement](#measurement) · [The outside Φ audit](#independent-audit-of-the-φ-core) · [Writing a comparison](#how-to-state-an-extension-or-comparison)

## Demo 08

In this demo from December 21, 2026, Aura plays Stockfish 19 to a draw. It
opens a game in En Croissant, reads the board from the pixels on the screen,
moves the pieces with the mouse, and says its moves in chat. The draw comes by
threefold repetition after 63 moves. Both videos show the same game.

Aura was never told how the pieces move. It worked that out by watching games
get played, and the same learner works out checkers and a game we made up.
Chess is where we've pushed it the furthest so far.

- [3× speed](https://www.youtube.com/watch?v=v_tNYMzn63g) · [Draw at 26:46](https://www.youtube.com/watch?v=v_tNYMzn63g&t=1606s)
- [Real time](https://www.youtube.com/watch?v=wOig0qHra8g) · [Draw at 1:20:20](https://www.youtube.com/watch?v=wOig0qHra8g&t=4820s)

The published settings give Stockfish 19 33 seconds per move, 16 threads,
8 GiB of hash, and Syzygy tablebases through six pieces. Stockfish's strength
limit was off. Both players ran on the same M5 Pro Mac with 64 GB of memory.

Aura picks its moves with its own search. The first ten moves reused work from
unfinished games earlier that day. Half of its moves in this game took fewer
than 60 million positions, and a few hard ones pulled the average up to about
320 million. The video description says about 110 million for a typical move.
The logs don't bear that out, so go by the numbers here.

The search takes the game as data, so the same code plays checkers, and its
move counts there match the published ones. The part that judges a position
learned from Stockfish's scores before the game. That teacher can be swapped.
Aura learns from whichever judge foretells its games better than it does, and
its own longer search has done that job too.
[How the search and the judgment work](BOARD_GAME_SEARCH.md) ·
[How Aura learns a board game](LEARNING_FROM_GAMES.md#looking-ahead-and-practising)

Between December 17 and 21 Aura finished seven games against Stockfish 19. It
drew four, lost three, and won none. Five of them had these settings and the
usual starting position, and those came to three draws and two losses. In the
other two, Stockfish had 15 seconds a move and won, and Aura drew from an
opening that favored it. Four more games were broken off.
The board guide also covers the separately logged December 19 Stockfish
draw, stop and resume, changes to screen reading, and the checked endgame
work. [December board-play results](LEARNING_FROM_GAMES.md#what-to-count-as-evidence)

<a id="the-seven-recordings"></a>

## Recorded demos

All eight demos are listed below. [AuraDemos channel](https://www.youtube.com/@AuraDemos) ·
[The same demos on the research gateway](https://aura-research-gateway.citrusdeck4.chatgpt.site/demos)

| Recording | What to watch for |
|---|---|
| [1. Desktop control](https://www.youtube.com/watch?v=iTyxeugcZtI) | The chat, activity panel, and state display show the desktop app and the work it reports as the user talks to it. An Apple Notes request goes unfinished. |
| [2. Vision and self-inspection](https://www.youtube.com/watch?v=smfzngYbF7s) | Aura describes what it sees, discusses its own running state, and works with a browser. The software’s self-descriptions are reported by Aura itself. |
| [3. 2048](https://www.youtube.com/watch?v=wE5Dx5l3pjI) | Aura plays the tile game and reaches 2048 in the recorded run. |
| [4. Browser questionnaire](https://www.youtube.com/watch?v=LNlGUBeTIQY) | Aura works through a personality questionnaire in the browser. The visible behavior is reading prompts and entering answers on a multi-step page. |
| [5. Pong repair](https://www.youtube.com/watch?v=0FKDBQkvIPs) | Aura edits a broken local game file and plays the repaired game. The play session makes the result of the edit visible. |
| [6. Document editor](https://www.youtube.com/watch?v=C6wtBY4DmJ8) | Aura builds a small Word-inspired editor and exports a document. The recording shows document creation and export for that example. |
| [7. Watching a video together](https://www.youtube.com/watch?v=kM-B8mh314E) | Aura comments on specific moments in a YouTube video and helps choose what to watch next. Some remarks are late, and a later recap misstates what happened. |
| [8. Chess against Stockfish 19](#demo-08) | Aura plays through En Croissant and draws by threefold repetition. The match is available at real time and 3× speed. |

The [November preprint](https://zenodo.org/records/24075466) discusses the
8 November watch-along in Section 3.1, including a recap error. The videos
show the system used in the paper. The experimental results come from separate
runs with recorded comparisons.

## What kind of evidence is linked

| Label | What you can learn from it |
|---|---|
| Published video | What is visibly shown in a particular recorded interaction |
| Demonstration script | What somebody planned to show; execution needs its own evidence |
| Small reproducible demo | Behavior of the stated demonstration program |
| Test or experiment | The property measured under its stated inputs, controls and scope |
| Source implementation | How a mechanism is built; its presence alone does not prove a useful result |
| Related work | An earlier idea or comparison point; its results do not transfer automatically to Aura |

## Interaction

**Why you'd care:** replies should arrive promptly, survive interruptions
sensibly, and reflect the current request. Text generation, first audio and
finished playback are different stages.

The [voice demonstration script](../demos/substrate_voice_demo.md) describes
an older planned comparison of responses under changed internal conditions.
Its narration and startup commands are a historical script, not a current
live-run receipt. Do not infer that every current response is controlled as
the script describes. Read [voice and media](AMBIENT_VOICE_AND_MEDIA.md) for
the current route and [the variable guide](VARIABLES_EXPLAINED.md#conversation)
for timing definitions.

## Memory

**Why you'd care:** you shouldn't have to paste the whole history in every
time. Aura should find the part that matters, and it should still know where
it heard something and whether you corrected it later.

[Lewis et al.'s RAG paper](https://arxiv.org/abs/2005.11401) combines language
models with retrieved external information. [MemGPT](https://arxiv.org/abs/2310.08560)
examines managing information across memory tiers to work beyond a fixed
context window. These are related problems, rather than evidence that Aura
reproduces either paper's evaluation.

Aura's [memory guide](MEMORY_ARCHITECTURE.md) and [memory card](../MEMORY_CARD.md)
describe its retrieval and record-management routes. Additional project scope
includes record provenance, correction and retention. That is an engineering
scope statement; a retrieval or continuity comparison against another system
would require a matched experiment.

## Steering

The November paired trial measured the qualified 27B basis. At strength
0.5, steering changed the words on six of eight prompts and held the other
qualification checks. A 71-turn desktop sample had steering applied on
each recorded user turn. [Qualification and live-turn record](evidence/F01_STEERING_ON_USER_TURNS_2026-11-10.md)

**Why you'd care:** a persistent internal condition should influence the
intended behavior through a checked mechanism, without corrupting ordinary
answers or silently changing the installed model configuration.

[Panickssery et al.](https://arxiv.org/abs/2312.06681) study steering by adding
contrast-derived directions to language-model activations. Aura's related
implementation connects internal state with an applied basis and records
channel measurements separately from installation authority. See
[the fusion certificate tests](../tests/test_fusion_certificate.py) and
[the held-out steering tests](../tests/test_steering_from_her_own_replies.py).

The [25 October report experiment](evidence/ISC_STATUS_2026-10-25.json)
records a scoped positive output: the 27B's reported ratings followed an
internal intervention under an experimental basis. That basis had passed its
channel certificate and failed its governed installation check. These records
show why separate checks matter; they do not establish superiority over CAA
or qualification of a new desktop installation. A later shared-consequence
history defect at `dcdcd637c` requires rechecking the paired measurements; the
recorded result remains evidence of what that earlier setup reported.

## Cognitive architectures

**Why you'd care:** when two choices look just as good, a system can get stuck.
It should notice that it's stuck, and it shouldn't have to work its way out of
the same spot from scratch every time.

The official [Soar architecture manual](https://soar.eecs.umich.edu/soar_manual/02_TheSoarArchitecture/)
describes impasses and work in a substate; its
[procedural-learning chapter](https://soar.eecs.umich.edu/soar_manual/04_ProceduralKnowledgeLearning/)
describes chunking. The official
[ACT-R reference manual](https://act-r.psy.cmu.edu/actr7.x/reference-manual.pdf)
is the primary reference for its activation and retrieval machinery.

Aura's [adoption record](COGNITIVE_ARCHITECTURE_ADOPTION.md) names the concrete
defects these ideas addressed: arbitrary tied choices, uninformative memory
recency and repeated deadlocked decisions. The existing
[impasse tests](../tests/test_impasse_substate_and_invariants.py),
[chunking tests](../tests/test_impasse_chunking.py) and
[activation tests](../tests/test_actr_activation.py) are the bounded evidence
routes. These checks do not make Aura a complete Soar or ACT-R implementation.

## Reasoning

**Why you'd care:** spending longer on a difficult question should improve
its answer or expose a real uncertainty. More processing is not useful merely
because it happens out of view.

[Geiping et al.](https://arxiv.org/abs/2502.05171) study a model trained with a
recurrent block that can run at additional depth during inference. That
architecture is a relevant comparison for thinking beyond printed reasoning
steps. Aura's [RLC programme](RECURSIVE_LATENT_CORTEX.md) records its own
earlier negative result and later bounded internal-reader results. A trained
recurrent model and an intervention around another model are different
experiments; the results must be compared on matching tasks and conditions.

The extension being investigated in Aura is how its internal computation
reaches checked public answers. Existing code or a hidden-state metric alone
cannot establish a general reasoning advantage.

## Learning

**Why you'd care:** solving something once can be useful again, provided the
retained method fits the later problem and has not become an expensive or
unreliable shortcut.

[Voyager](https://arxiv.org/abs/2305.16291) uses a library of executable skills
and environmental feedback in Minecraft. It is a relevant precedent for
retaining reusable code. Aura's kept-procedure work is described in
[the reasoning guide](REASONING_ENGINES.md) and
[learning roadmap](ONLINE_LEARNING_ROADMAP.md). Its evidence must retain the
task family, validation rule and held-out scope. A procedure library is not,
by itself, evidence of Voyager-level performance or broader generality.

## Agents

**Why you'd care:** if Aura clicks something and the screen changes, the next
click should depend on what's there now. Sticking to the old plan doesn't work
once the screen has moved on.

[ReAct](https://arxiv.org/abs/2210.03629) studies interleaved reasoning and
action. [Voyager](https://arxiv.org/abs/2305.16291) adds a concrete skill-library
example in a game environment. Aura's [browser work](BROWSER_PURSUIT.md) and
[visual-control handoff](PLAYING_GAMES_HANDOFF.md) concern related feedback
problems, with different environments and evidence.

On a turn-based board, Aura keeps a position from screen observations,
checks a move against the rules it inferred, and looks for the accepted
change before advancing. The December Stockfish recording shows this path
in En Croissant. [Demo 08](#demo-08) · [Board-game guide](LEARNING_FROM_GAMES.md)

For continuous play, the handoff records a moving paint-world fixture
at declared decision rates and delays. The
[test](../tests/test_she_plays_at_the_pace_she_decides.py) and
[source-reading checks](../tests/test_what_a_world_s_code_says_is_what_it_does.py)
name their scope. The same handoff repeatedly leaves native-app and broader
game-demo readiness open. Fixture results must not be presented as witnessed
wins in the owner's live Flash-game demonstration.

## Affect

**Why you'd care:** an internal condition becomes meaningful to an agent's
operation when it changes which information is recalled, what receives
attention or how a choice is made.

The project cites Bower's [Mood and memory](https://pubmed.ncbi.nlm.nih.gov/7224324/)
as a design inspiration for mood-linked recall. This pass verified the
[bibliographic record](https://pubmed.ncbi.nlm.nih.gov/7224324/); it did not
extract new claims from an inaccessible full text.

The [October work record](ISC_OCT21_EVERY_ITEM.md) explains the specific Aura
mechanisms and tests. The later seed-23 content result measures internal and
recall changes moving together in that setup. The later
[shared-history finding](evidence/ISC_ISOLATION_UPDATE_2026-10-25.json) requires
rechecking those paired measurements. Felt experience remains an additional
interpretation.

## Runtime

**Why you'd care:** Aura shouldn't lose your work, and it should tell you when
something really failed. It also shouldn't answer a slow model by starting a
second copy of it and running the Mac out of memory.

The [Linux lockdep documentation](https://www.kernel.org/doc/html/latest/locking/lockdep-design.html)
explains detecting problematic lock dependencies. Kubernetes separates
[startup, readiness and liveness](https://kubernetes.io/docs/concepts/workloads/pods/probes/).
F Prime documents [health monitoring](https://fprime.jpl.nasa.gov/latest/Svc/Health/docs/sdd/)
and [rate-group scheduling](https://fprime.jpl.nasa.gov/devel/docs/reference/system-functional/rate-group-scheduling/).

Aura's [engineering-adoption record](ENGINEERING_ADOPTION.md) maps borrowed
ideas to named incidents and source modules. Its
[failure-mode record](../KNOWN_FAILURE_MODES.md) explains the user-visible
consequences. Adopting an idea from these projects does not establish their
maturity, scale or aerospace qualification for Aura.

## Engineering

**Why you'd care:** a drawing or calculated answer needs traceable inputs,
units and assumptions before it is useful for making something or deciding
whether a request is physically reachable.

[Engineering design](ENGINEERING_DESIGN.md) connects findings to formulas and
references. [Reality reach](REALITY_REACH.md) keeps attempted, simulated and
independently measured physical effects distinct. Follow each calculation's
own cited source and acceptance criteria. No broad physical capability follows
from the existence of these interfaces.

## ISC

**Why you'd care:** the project needs to show what its internal organisation
actually does before making an argument that Aura could be a subject.

[Butlin et al.](https://arxiv.org/html/2308.08708v3) propose theory-derived
indicators as a provisional approach under computational functionalism. ISC
is the project's own operationalisation, with controlled interventions,
separate carrier and content experiments, and named bridge assumptions.

The [plain introduction](ISC_EXPLAINED.md) and
[worked variables](ISC_VARIABLES.md) explain the measurements. The
[25 October snapshot](evidence/ISC_STATUS_2026-10-25.json) records 22/24 and
four bridge grounds holding in that earlier campaign. The November preprint
reports 24/24 under ISC-v7 for confirmatory seed 101. The score counts
operational checks passed in that run. [Current results](ISC_STATUS.md) ·
[Preprint on Zenodo](https://zenodo.org/records/24075466)

## Measurement

**Why you'd care:** evidence should tell you what worked, what failed and
what was never measured, so a persuasive name or one good demonstration does
not become a claim about every use.

The [evidence standard](BEHAVIORAL_PROOF_STANDARD.md),
[claim ledger](../CLAIMS_NOT_SUPPORTED.md), [test guide](../TESTING.md) and
[ablation guide](ABLATION_LEGIBILITY.md) provide the project's own bars.
A video, a unit test, a controlled experiment and independent replication
supply different kinds of support.

### Outside reviews

Two outside reviews have looked at Aura's code, one at the Φ core and one at the
memory system. Nobody outside the project has yet reproduced a benchmark score,
a demo, or an ISC result.

### Independent audit of the Φ core

Chen, Zhang, Xu, and Zhang ran Aura's Φ criteria as a second-system case
study. In their CPU-only setup, memoryless noise was labeled a complex when
the affective estimator won because it never received its shuffled-state
comparison. The standalone comparison behaved as expected. The review
measured one mechanism and left the Apple Silicon outcome open.
[Outside evaluation, Section 8](https://arxiv.org/html/2610.41604v1#S8)

The project supplied the missing comparison inputs and now requires a
measured comparison before setting the complex flag. The regression suite
checks noise, coupled dynamics, and unmeasured winners.
[Repair commit](https://github.com/youngbryan97/aura/commit/864179c50c49fa3d9b9feb17bcf74b087ed3991f) ·
[Regression tests](../tests/test_phi_null_reaches_every_winner.py)

### Review of the memory code

The Agent Memory Atlas describes how AI systems keep their memories, 1,092 of
them by December 2026. Its page on Aura follows the code as it stood on
November 16, 2026. The site calls its marks one language model's reading of the
code. For Aura it also ran `tests/test_audit_chain.py` on an earlier version,
and all 16 tests passed. The later version was read and not run.
[Agent Memory Atlas: Aura](https://neoneye.github.io/agent-memory-atlas/systems/aura/)

What it credits: receipts chained so that a changed one shows, writes that are
refused when their check cannot run, and a public list of claims the project
does not support. By its count Aura has three of the seven safeguards it looks
for. Most systems it covers have one or none.

What it found wrong, and where each point stands on December 27, 2026:

| Finding | Now |
|---|---|
| The record of what Aura believes, and how firmly, was lost at each restart | Fixed. It is kept in a file. [Tests](../tests/test_what_she_believes_outlasts_a_restart.py) |
| A trusted belief could not be contradicted by any amount of evidence | Fixed. As many references against it as it has for it reopen it. Same tests |
| Edit, Delete, Freeze, Contest, and Mark False on the memory panel did nothing | Fixed. [Tests](../tests/test_the_memory_panel_changes_the_memory.py) |
| Pruning does not weigh whether a memory is contested | Open. A memory that a person has frozen is now kept |
| Search ignored the "contested" mark | Fixed where a person set it. Where Aura sets it itself, on a memory stored under strain, it still recalls that memory |
| One command for setting a memory aside is never called | Open |

### Other pages about Aura

[Repo Explainer](https://repo-explainer.com/youngbryan97/aura) has a summary of
the README from April 2026, marked as AI-assisted. It tested nothing.

## How to state an extension or comparison

Describe the earlier work's mechanism, name the Aura addition, and point to
what tests that addition. Claim a performance advantage only with matching
tasks, inputs, controls and uncertainty. A source implementation, additional
engineering scope or a result on another benchmark cannot supply that
comparison on its own.
