# Running the demos

<!-- reader-navigation:start -->
> Aura checks whether parts are making progress, keeps state that can be restored, and has procedures for recovery.
>
> A mistaken restart can interrupt work or leave two large processes competing for memory. If a reply takes a long time, first check whether its worker is still making progress. A stalled worker needs a different response.
>
> [Plain-language guide](../PLAIN_ENGLISH_GUIDE.md#reliability) · [Terms and examples](../VARIABLES_EXPLAINED.md#reliability) · [Evidence and related work](../DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](../DOCUMENTATION_INDEX.md) · [Glossary](../GLOSSARY.md) · [Worked formulas](../FORMULAS.md)
<!-- reader-navigation:end -->

Status: Runbook · How to run the live demos so that they work, and what to check when they do not

Send the demo request through chat in the live app at http://localhost:8000.
Some demos use setup scripts before the request.
[Public recordings](../DEMOS_AND_RELATED_WORK.md#recorded-demos)

## Before any demo

1. Connect the charger. A live run on battery drains about 1.3% a minute.
2. Check the power mode: `pmset -g | grep powermode`. Low Power Mode (1) cuts
   her decode speed to a third.
3. If Aura is already running, use that instance. For a first launch, start
   her as usual; her browser browses as what it is by default:

   ```bash
   ./launch_aura.sh
   ```

   Her browser can hide that it is automated (`AURA_BROWSER_STEALTH=1`: a
   stealth module, a borrowed user agent, the automation flag switched off).
   The demos do not use that and must not: a site that refuses automated
   visitors has said so.
   Replacing a running instance requires Bryan's explicit restart
   authorization under `AGENTS.md`; the supported replacement command adds
   `--reboot`. Check that no training or soak owns the model, preserve logs,
   and verify one replacement process and its source revision.
4. Wait for `healthy: true` and `conversation_ready: true` on
   `curl -s localhost:8000/api/health`. Boot time depends on the resident model
   and host state; use the readiness result.

## Recorded Demo 08

Use En Croissant with Stockfish 19 available and screen control permitted.
For a comparable match, record the starting position and check the engine
limits, move time, threads, hash, and tablebases in the app. The recording
used the standard starting position, 33 seconds per move for Stockfish,
16 threads, 8 GiB of hash, and Syzygy tablebases through six pieces.
Stockfish's strength limit was off.
[Recording and match settings](../DEMOS_AND_RELATED_WORK.md#demo-08)

Ask Aura to play Stockfish in En Croissant. Check that the game actually
starts and the board accepts a move. A changed setting by itself only
establishes setup. For an interrupted game, check that the window and
position still match before asking Aura to resume. Record accepted moves
and the result shown by the board.
[Board receipts](../../tools/board_game_receipts.py) ·
[Game controller and evidence](../LEARNING_FROM_GAMES.md)

## Demo 2: mend a broken game and play three attempts

1. Put the broken game in place:

   ```bash
   python tools/reset_pong_demo.py
   ```

   This writes `~/aura-demos/pong/pong.html` (five flaws, see
   `tools/grade_pong_repair.py`) and prints the request to type.
2. Type in her chat, in any words that ask for it; for example:

   > Fix the broken game at /Users/bryan/aura-demos/pong/pong.html, then play
   > it for three attempts to show the repair works.

   The repair and play count can be requested in ordinary words. When the words do not plainly name
   the repair, her own model reads the request beside the catalogue of what she
   can do (core/brain/her_reading_of_a_request.py) and calls it.

3. What happens: she runs the game and says what is wrong with it; reads the
   code and says which places look wrong; tries the edits on copies, keeping
   only those that make the game behave right, and says what each change
   mended; saves the file with the original beside it as
   `pong.html.before-repair`; then opens the mended game in a window and plays
   three attempts. A loss counts as an attempt. Winning is a separate goal,
   requested with words such as "until you win".

   Timings from the live runs on 4 October 2026: the request reaches the
   repair in under a minute (a request that plainly names one capability's
   job is dispatched to it, not left to the model's choice); the repair takes
   eleven to sixteen minutes; a game against the computer takes about three.
   Offline against the repaired game's computer she won four of the eight full
   games she finished, and she plays on until one is won (up to twenty
   minutes).

   A spare broken copy is kept at `~/aura-demos/pong-spare/pong.html` (all
   five flaws, untouched); `tools/reset_pong_demo.py` also writes a fresh one
   to `~/aura-demos/pong/pong.html` at any time.
   The exact three-attempt request above completed through normal chat on
   5 October 2026 at revision `6ec1ff44a`: all five faults repaired, then a
   5–3 win, a 1–5 loss and a 5–2 win. Independent grading passed all ten
   checks. The complete request took 15 minutes 12.5 seconds; repair took
   6 minutes 20.5 seconds. Codex supplied no repair edits or game inputs.
   The final reply now lists every attempt (`ab9a5b054`). The broken file was
   restored and independently graded after the run, and a permanent copy is
   kept in `/Users/bryan/.aura/control-proof-2026-10-05/`.

   See [the measured replay](../evidence/GENERAL_CONTROL_DEMO_2026-10-05.md)
   for receipts, observation coverage and the limits of the result. That
   result proves this demo in this environment; it does not certify arbitrary
   games, every application or the fastest possible execution.

4. Check the repair independently:

   ```bash
   python tools/grade_pong_repair.py ~/aura-demos/pong/pong.html
   ```

## Demo 1: three Cartoon Network games

Type in her chat:

> Go to https://www.webdesignmuseum.org/flash-game-exhibitions/cartoon-network-flash-games
> and play three of the games, one after another. To pick them: number the
> games on the list from 0, starting with the first one. Take the current
> minute of the hour, divide it by how many games there are, and play the game
> whose number is the remainder. When that game is over, go back to the list,
> add 19 to the number, take the remainder again, and play that game. Then add
> 19 once more for the third game. If a game can be won, keep playing it until
> you win. If it only keeps a score, play it three times and tell me your best.
> If it has neither, like a character maker, do it once and tell me what you
> made and why.

The museum refuses its game files to an automated browser. Each game page
links the same game in the Internet Archive, and she plays it there.

The picking is done by code, not left to her decisions
(core/language/picking_by_a_rule.py, core/skills/sovereign_browser_picking.py).
She reads the list off the page (all 56 games, in order), works the rule out
from the clock as it is when she starts, and says the working before she
plays: "There are 56 games on the list. By your rule: it is 7:14 am, so the
minute is 14; 14 divided by 56 leaves 14: number 14, "Scooby-Doo: Scooby
Trap". Then ..." Each game picked is then played for the task said of one,
with the request's three conditions carried along in its own words.
Over an hour, every game is someone's first.

The three conditions are about what counts as done, and nothing in them is
about games (core/language/what_counts_as_done.py). A thing has an END it
declares (won, cleared, solved), a MEASURE it keeps and never closes (a score,
a time), or neither, and then it is something MADE. The request says what to do
with each shape, and those words become the terms: how long to go on, how many
runs, and what to say at the end. No number for these is in the code. Which
shape a game has is read off the game itself: its own words, the screens she
has seen, and how its runs end.

- END: she keeps at it until the game says she won. A round that gains
  nothing starts the game again from the top; she does not leave it for being
  no better than her best.
- MEASURE: as many runs as the request says, a score read off each ("Run 1
  of 3: scored 120. Again."), and the best named before she moves on ("That's
  3 runs. My best was run 2, with 340").
- MADE: once, then what it shows at the end and the choices she made to get
  there.

Each game is read for what it is before and while she plays it
(core/cognition/what_this_place_is.py): what it is about, which thing on it is
hers, what she works it with and by which of her ways, and what she wants out of
it. The reading starts from what her perception measures with no model asked
(a crowd of alike things going one way, the view going by, what answers her
keys or the mouse, a counted distance), then her eyes name what is there and
take in the setting at a glance, and her model says what such things usually
mean. Each part keeps what it rests on: the name alone is the least sure, then
what she sees, then what the game says of itself, and what play shows outranks
all of it. She says the reading once ("From what it says of itself, it looks
like it's about a hamster launching game…"), and says so where a later reading
parts from it. It picks the way she plays first, where she sends from, and what
she supposes of each thing until meeting it says otherwise.

## Demo 3: a clean-room reconstruction of Microsoft Word

Type in her chat:

> Use your program DNA engine to do a clean-room reconstruction of Microsoft
> Word: a complete, polished word processor I can open from my Applications
> folder. Then prove it works by writing a one-page letter in it and exporting
> it to my Desktop.

What happens (core/rebuilding): she reads what is written about the program
and its kind (her own Wikipedia corpus, else Wikipedia online), and then
discerns what the program is (core/rebuilding/what_it_is_discerned_to_be.py).
Every feature is held with who speaks for it: what she read (the phrases that
mean each part she knows how to make), the person's words, her model's reading
of the same articles (one witness, the least sure), and what follows from what
the program does ("what is printed is laid on paper, so its paper and margins
can be set"). What only her model names, and nothing written bears out, is
left out and said to be; what is written of that she has no part for is said
not to be in this build. The kind comes from the article's first sentence, else
the person's words; where its work is not a page, her model's reading stands
as it was. She says how she came to the list, what followed, and the name she
gives hers. The paper is the one used where the machine is (Letter in the US).

Features she already knows how to make are given by code, each with the checks
a person would make of it (core/rebuilding/parts_a_maker_knows.py and .js).
For a document program that covers the page (paper, margins, pages counted,
zoom), character styles, fonts, colours, alignment, lists, indent, spacing,
headings, undo, the clipboard, find and replace, tables, pictures, links,
insertions, proofing, printing and print preview, a new document, Save as
(PDF among the kinds), page setup and a tabbed toolbar. They work on the
page's editing (document_editing.js) and its files (document_formats.js,
which writes .docx, .odt, .rtf, .html, .md, .txt and PDF). She says how many
of its features these are.

For every other feature her model writes the checks a person would make,
before any code, and a check that already holds on an empty program is
dropped. Then her model writes the part inside the general application frame
(menus, toolbar, work area, status bar, dialogs, files). A part is kept only
when its own checks hold when done in a browser and nothing that worked before
stops working; otherwise she is shown what went wrong and tries again, three
times, and the feature is left out rather than kept broken. She says which
features work and which do not.

Offline, with her model saying nothing, Microsoft Word is discerned from its
two articles as 21 features and builds 22 of 22 (the ribbon besides) in about
130 seconds, with no part written by her model. A notes app and an email composer get every
feature from the same parts; a spreadsheet, a drawing program and a task
board get none (tests/test_parts_a_maker_knows.py).

When it is done the program is installed as a Mac application in
/Applications (a native window with the Edit menu, Open and Save dialogs and
printing; core/rebuilding/as_a_mac_app.py) and opened. Then she does what the
request asks with it, with its own controls, in a window you can watch: her
model writes the letter, and she types it a paragraph at a time and presses
the program's own export command. What it exports is saved in the folder
named (here the Desktop), read back to check that it says what was written,
and opened so you see it.

An unfinished build of the same program made on a page her model wrote is not
taken up: she says so, leaves it as it was, and starts afresh.

The same engine builds to a specification ("build me a ...", build_app),
changes a build ("add a dark theme to the word processor you built",
change_a_program) and uses one ("use the word processor you built to write
...", use_a_program). Programs that are code rather than windows are checked
by calling them in the sandbox.

No code of the original is read. The program is one file,
`artifacts/rebuilt_programs/<name>/index.html`, beside `what_it_does.json`
(the features), `checks.json` (the checks) and `what_works.json` (each
feature, whether its checks held, and how many tries it took).

## If something goes wrong

| Symptom | Check |
| --- | --- |
| She answers in words instead of acting | The request must name the file or the page; see the routing tests in `tests/test_repairing_a_program_is_asked_for.py`. |
| A game page shows "Ruffle failed to load" | Expected on the museum; she follows the Internet Archive link. |
| She plays a game and never stops | A game with nothing to win is played as many times as the request says (three in the request above), then left with its best run named; with no such words, one finished run. |
