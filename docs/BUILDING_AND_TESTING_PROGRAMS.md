# How Aura builds and tests programs

<!-- reader-navigation:start -->
> A test states what will be measured, what it will be compared with, and what counts as a pass.
>
> Source code, a passing test, and a useful result in practice each answer a different question. To see whether memory helps, try the same tasks with memory enabled and disabled. Keep every success and failure.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#measurement) · [Terms and examples](VARIABLES_EXPLAINED.md#measurement) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#measurement)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

An app that opens can still have a Save button that does nothing. Aura's
program builder turns a request into checks it can run, then uses the results
to decide what to keep. It supports browser apps, games, and Python tools.

## From request to working draft

1. Read the request and describe what the program should remember and do.
   Check that the design covers the requested features.
2. Write tests before the program. Discard a test that already passes on an
   empty implementation.
3. Write the program in parts. Reuse available UI and game components where
   they fit. Run the checks after building a part.
4. Run the app or tool. Record failed checks, controls that never respond,
   and missing behavior. Use the failure report to propose a repair.
5. Compare the repair against the current draft. Keep it only when the
   checks and the behavior justify it. Record unfinished requirements.

The [builder](../core/making/maker.py) coordinates design, tests, and revisions.
[Design](../core/making/design.py) represents the requirements.
[The browser trial runner](../core/making/trying.py) opens the program and
checks what the user would see and do. [Python trials](../core/making/tools.py)
run a tool against cases. [The workbench](../core/understanding/workbench.py)
records the work while it runs.

## What the current checks look for

Tests can interact with controls, look for content under a specific
heading, and report which part of the page contained it. A control needs a
readable name or hint. Games also have checks for whether play changes
their state. When a repair touches parts that tests miss, the builder can
compare what changed during play. If small edits stop making progress,
the builder can try a full rewrite and compare its results with the
standing version.

The [browser repair search](../core/making/searching.py) and
[Python repair search](../core/making/searching_python.py) try candidates.
[Program-building tests](../tests/test_making_programs.py) cover the
pipeline. The November changes include checks for
[headings in app reports](https://github.com/youngbryan97/aura/commit/2ebc59b42)
and [changes visible in play](https://github.com/youngbryan97/aura/commit/2db0d674b).

The builder can also open the draft at several window widths, inspect its
screens, and propose changes based on what it sees. It compares the result
with the standing draft and can undo a revision it judges worse. This
review is subject to what the visual reader gets right.
[Visual review](../core/making/her_view.py)

The [repair record](../core/making/what_has_worked.py) keeps accepted
and refused attempts, how each way of fixing a problem fared, and functions
from earlier programs whose checks held. Future builds can retrieve what
worked on a similar failure. That record gives a reason to try a repair
earlier. The current program's tests still decide whether to keep it.

## What the recorded runs show

The November record includes a kite-game build with 26 of 28 checks
passing and a flat-sharing app that reached 41 of 43 after revision.
The dinner-planning example surfaced controls that did not work. Those
runs establish what happened to those projects. On 7 December, a
film-library app passed 36 automated checks. Hands-on use found an
incorrect plural label, a watched status that could only be changed
in its form, and Undo returning to a previous tab. The F17 criterion
of consistently delivering a complete, polished result remains open.
[Recorded runs and acceptance criteria](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)

[How requests survive a restart](REQUESTS_AND_WORK.md) ·
[How Aura checks repairs to its own source](RSI_ARCHITECTURE.md)
