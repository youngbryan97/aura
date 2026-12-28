# What Aura can do today

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Source reviewed on 21 December 2026 at [`635032024`](https://github.com/youngbryan97/aura/commit/635032024a5de6dde8d79dfafb33c1a5377c2f25).
Aura is an AI system that runs on one Mac. It can talk with you, keep track of
work, use tools, and learn some things from what happens. This page covers what
it can try today, examples that worked, and what the tests still leave open.

[Watch the demos](DEMOS_AND_RELATED_WORK.md#recorded-demos) ·
[Install Aura](../INSTALL.md) · [Technical architecture](../ARCHITECTURE.md)

## Contents

- [Talk to Aura and find information](#talk-to-aura-and-find-information)
- [Ask for work and return to it later](#ask-for-work-and-return-to-it-later)
- [See what Aura learned from a game](#see-what-aura-learned-from-a-game)
- [Understand how it chooses its own work](#understand-how-it-chooses-its-own-work)
- [See how Aura checks repairs](#see-how-aura-checks-repairs)
- [Understand what reaches a reply](#understand-what-reaches-a-reply)
- [Check the state of the research](#check-the-state-of-the-research)

## Talk to Aura and find information

Talk by text or voice. With access, Aura can use the screen, work with a
browser or desktop app, and look up information. It can use relevant memories
and passages from its local Wikipedia collection. The window-arranging
skill can place Aura and another app side by side, then check where the
windows ended up and retain their prior positions.
[Window-arranging skill](../core/skills/arranging_windows.py)

The current conversation path prepares recall and other readings alongside each other, then uses them
to answer or start work. A question that needs outside information can go
through the browser. Supported calculations and some questions about Aura's
operations can be answered from checked results or runtime records. A signed
20 December probe delivered one answer of each kind and replayed them in
their originating chat sessions. For dated web questions the search
path checks publisher article pages for source text and dates. It can
follow links or a feed from a publisher collection to an article. The
latest correction has direct instrument evidence. Its signed chat replay
is still open. [Signed delivery probe](evidence/F25_SIGNED_SCOPED_DELIVERY_AND_WINDOW_READ_2026-12-20.json) ·
[December search record](AURA_1_0_MASTER_TODO.md#original-13-item-continuation-docket)
[User guide](USER_GUIDE.md) · [Voice and media](AMBIENT_VOICE_AND_MEDIA.md) ·
[Technical guide to taking requests](REQUESTS_AND_WORK.md)

The spoken, visual, and operating-system paths have different permissions
and timing. The November work ledger records public Reddit reading in live chat
and a separate account-specific email reply under a standing owner grant.
The Reddit run included a misattribution in its summary. Email depends on
the installed account and permission settings. Those examples establish
what happened in those runs.

The November F21 timings were from a few specific desktop turns.
Use those as diagnostics for that setup. The longer-term responsiveness
criterion remains open. [Recorded timings and open work](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)

## Ask for work and return to it later

Ask Aura to build a small app, game, or Python tool. Its program builder
turns the request into requirements, writes tests before the program,
runs the result, and revises what fails. In the desktop app, the Work panel
lets you follow the job and check its result. Work can persist across a
restart and yield while you are talking to Aura. A request that exceeds the
available permission can be held for the owner to review on the Mac.

The making and restart paths have live examples in the November work record.
One flat-sharing app reached 41 of 43 checks in a recorded run. A later
dinner-planning app still had controls that failed in use. On 7 December
a film-library app passed 36 automated checks. Hands-on use found three
defects, including Undo switching tabs. The acceptance
items for consistently finished apps and across-session work remain open.
[Technical guide to taking requests](REQUESTS_AND_WORK.md) ·
[Building and testing programs](BUILDING_AND_TESTING_PROGRAMS.md)

## See what Aura learned from a game

The board-game system records what the board offers and what actually
happens after a move. It can infer candidate movement rules, search with
them, keep useful positions for later, and practice a recorded game while
idle. It records when it read the board, whether an input was accepted, and
what the game reported at the end. Practice can use better judges to teach
position evaluation and can reuse checked endings within their rule scope.

In Demo 08, Aura reads and plays through En Croissant, uses its own search,
and draws Stockfish 19 by threefold repetition after 63 moves. The same
match is available at real time and 3× speed. Across the seven games it has
finished against Stockfish 19, Aura drew four and lost three. The rules were
worked out by watching, and the same search plays checkers.
[Demo 08 and settings](DEMOS_AND_RELATED_WORK.md#demo-08) ·
[How the search and the judgment work](BOARD_GAME_SEARCH.md) ·
[Board-game learning and practice](LEARNING_FROM_GAMES.md)

## Understand how it chooses its own work

When user work gives it room, Aura can choose among unfinished requests,
inquiries, things to build, and goals it set for itself. It can keep an
objective and its steps in a project record. Completion comes from the
component that carried out the step. The source also supports small programs
scheduled through macOS to do work outside the Aura process. A sustained,
independently formed objective completed live is still owed under F22.
[Background work and objectives](REQUESTS_AND_WORK.md#background-work-and-objectives)

## See how Aura checks repairs

Aura has a separate route for investigating failures in its own code. It
can find the relevant source and calls, propose a patch, and test it away
from the live process. A change can be refused, held for more evidence, or
promoted under the applicable policy. The Work panel can show what was
changed. The 20 November replay accepted outright zero of 125 bad patches
and refused seven of 29 honest repairs. Those figures apply to the named
verifier and cases. [Repair architecture](RSI_ARCHITECTURE.md) ·
[Verifier replay](evidence/F16_CHANGE_VERIFIER_MEASURED_2026-11-20.md) ·
[Benchmark boundary](../outside_bar/README.md)

## Understand what reaches a reply

The local conversation model is the fused Aura Qwen3.8 27B. The compressed
background model default is Ternary Bonsai 2.5 27B. The auxiliary Reflex
default is Qwen3 1.7B. They have separate roles and resource checks. Three November results explain ways the
conversation model can use state and memory.

| Mechanism | Recorded result | Scope |
|---|---|---|
| Activation steering inside the model | The installed basis held all five qualification checks at strength 0.5. The paired trial changed the wording on 6 of 8 prompts. The recorded desktop sample had steering on 71 of 71 user turns. | Exact fused model and basis. Current request controls can set the strength to zero. |
| Learned vocabulary bias | At strength 0.05, the fresh trial changed 6 of 8 prompt continuations and distinguished states on 6 of 8. | The measured head and tested prompts. The matching state did not make the recorded replies more likely than a state taken from another turn. |
| One-shot memory in decoding | On a fresh set, 79 of 80 invented facts were answered with memory and 0 without. All 24 ordinary controls stayed unchanged. | Matching stored context. The test does not establish recall after paraphrasing or inside ordinary chat history. |

A read-only check of the tail of Bryan's desktop log on 30 November found
three surface-decode records at applied and certified strength 0.5. Eight
vocabulary-bias entries used strength 0.05. These observations cover the log
entries sampled from that installation.

[Model roster](MODEL_ROSTER.md) · [Steering evidence](evidence/F01_STEERING_ON_USER_TURNS_2026-11-10.md) ·
[Vocabulary-bias trial](evidence/F02_ENDOGENOUS_PATHWAY_PAIRED_TRIAL_2026-11-10.md) ·
[One-shot memory trial](evidence/F03_ONE_SHOT_MEMORY_PAIRED_TRIALS_2026-11-10.md)

## Check the state of the research

Aura learned and reused checked procedures on held-out math and planning
tasks. The broader everyday-use comparison remains open. A separate
reasoning experiment recorded a typed answer successfully checked by the
deep reasoning path. A matched-budget follow-up on 54 requests found zero
gains and zero losses over the original drafts on that tested revision.

December added a first-run outside audit of registered request binding,
checked strategy proofs over supplied models, and transfer between
differently named finite worlds. The ledger keeps broader end-to-end
acceptance open. [Semantic binder](SEMANTIC_BINDER.md) ·
[Universal Floor results](F25_SYMBOLIC_REASONING_PLAN.md#december-results) ·
[Structural Rosetta Stone follow-on](STRUCTURAL_ROSETTA_STONE.md) ·
[F-Ledger status](F_LEDGER_STATUS.md)

The November subjecthood preprint reports 24/24 under ISC-v7 on its
confirmatory run. Its findings describe the specified operational tests.
Subjective experience and independent replication remain open. The outside
Φ audit tested a different mechanism and found a defect in how its statistical
comparison reached the winning estimator. The repair and regression tests
are linked from the README.

[Kept-procedure results](evidence/G09_PROCEDURES_RESULT_6_2026-10-17.md) ·
[Reasoning and current open work](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12) ·
[Subjecthood results](ISC_STATUS.md) · [Outside Φ audit and repair](../README.md#independent-audit-and-fix)
