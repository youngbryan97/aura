# How Aura learns a board game

<!-- reader-navigation:start -->
> For visual control, Aura connects what it sees on the screen to an object, its motion, and the effect of an action.
>
> The software needs to keep track of the same object over time while the screen and controls update at different speeds. In Pong, the ball can move between the frame the system reads and the moment its key press reaches the game.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#vision) · [Terms and examples](VARIABLES_EXPLAINED.md#vision) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#agents)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura's board-game path tries to learn which moves the game allows from what
appears on the screen and what happens when a player moves. The engine
then uses those guesses to choose a move, and checks the board again.
This guide describes the code reviewed on 30 November 2026.

## From seeing the board to making a move

The learner groups pieces by appearance and side. It records moves offered
by the game, moves it sees, captures, and relevant squares the board
withholds. Evidence can support or weaken an inferred rule. A frozen
screen or unaccepted input supplies no example of a legal or illegal move.
The engine checks the position before treating a move as accepted. When
the request names an on-screen numeric setting, the
[settings reader](../core/skills/screen_pursuit_a_setting.py) looks for a
label and checks the result after using the control. It keeps the earlier
value when idle practice changes it.

The [rule learner](../core/agency/how_the_pieces_move.py) and
[piece representation](../core/agency/pieces_by_their_kind.py) keep these
observations. The [board controller](../core/agency/playing_pieces_by_kind.py)
connects them to perception, turn timing, and action. As of the reviewed
revision it can begin reading the next frames while the current comparison
runs. [Source change](https://github.com/youngbryan97/aura/commit/2619d7d9f)

## Looking ahead and practising

Search explores moves allowed by the rules learned so far. It can use time
budgets, stored positions, and learned estimates of how a position will turn
out. In a small enough position space it can evaluate endings within the
declared bounds. Those results depend on the rules and state the system
inferred. The engine can recheck a prepared move if those rules changed.

During idle practice, the system can rehearse a board it played before.
Candidate position estimates are compared in games, from both sides of the
same opening where the test allows it, and retained under the test's
selection rule. A separate check reads previously stored worlds through
the current code to catch cases that fresh fixtures would miss.

[Search](../core/agency/searching_by_kind.py) ·
[Position evaluation](../core/agency/what_a_kind_is_worth.py) ·
[Idle practice](../core/agency/practising_between_games.py) ·
[Retained-world checks](../core/runtime/what_she_learned_still_holds.py)

## What to count as evidence

A move that was offered, an input that was sent, a move that the game
accepted, and a result displayed at the end are separate events. The
[receipt reader](../tools/board_game_receipts.py) ties these back to
recorded games, the opponent, and changes between matches.

The November commits include learning and control paths for chess-like
boards and draughts. The tests cover particular rules and failure
conditions. A claim about strength against a named opponent needs a
recorded match with counts, opponent configuration, clock, and version.
The older Pong and 2048 videos show different recorded tasks.

[Game practice tests](../tests/test_she_practises_between_games.py) ·
[Recorded demonstrations](DEMOS_AND_RELATED_WORK.md#the-seven-recordings)
