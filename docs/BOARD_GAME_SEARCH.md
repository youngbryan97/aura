# How the board search works, and how it learned to judge a position

<!-- reader-navigation:start -->
> For visual control, Aura connects what it sees on the screen to an object, its motion, and the effect of an action.
>
> The software needs to keep track of the same object over time while the screen and controls update at different speeds. In Pong, the ball can move between the frame the system reads and the moment its key press reaches the game.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#vision) · [Terms and examples](VARIABLES_EXPLAINED.md#vision) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#agents)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

This page is for anyone who wants to know exactly what plays when Aura
plays a board game. Short version: a conventional alpha-beta search, a small
network that judges positions, and rules that Aura worked out by watching.
The language model picks none of the moves.

Chess is where it's been tested hardest. It isn't a chess engine that Aura
calls. The game goes in as data, and the same code runs others.

## What goes in

Aura reads the board from the pixels of an ordinary app and moves the pieces
with the mouse. There's no board feed and no list of legal moves.

It starts with general building blocks: leaps, slides, moves that only
capture, moves only an unmoved piece can make, pieces that jump over others,
pieces that turn into something else on the far row, and a piece you can't
afford to lose. Which piece does what is worked out from the squares the app
offers, the moves that get played, and what gets taken. That vocabulary is
prior knowledge about board games. A game whose pieces do something outside
of it can't be learned this way yet.

The search then gets a description: the size of the board, how each kind of
piece moves, what ends the game, and what counts as a draw. Nothing in the
search names a game.
[The vocabulary](../core/agency/pieces_by_their_kind.py) ·
[The learner](../core/agency/how_the_pieces_move.py)

## The search

It's written in Rust, and it doesn't claim a new algorithm. It uses:

- iterative deepening with an aspiration window, on several threads that
  share one table of positions already judged
- principal variation search, with killer moves, answers to the last move,
  and history to order the moves
- a null move, shortened by 2.7 + depth/4 plies and up to one more
- late moves shortened by 0.75 + ln(depth) × ln(move number) / 2.25 plies,
  then adjusted by history and by whether the position is improving
- futility and exchange-based pruning near the end of a line
- quiescence on captures, with checks on its first ply
- a running correction for positions where deeper looks have found the quick
  judgment to be off

Those numbers are the defaults. They were set by playing games and measuring
the score. Pruning margins aren't in pawns. They're in units of the most that
one quiet move has changed the judgment in the game being played, so they
carry over to a game with other pieces.
[The search](../rust_extensions/aura_board_search/src/lib.rs)

### How far it looks

These counts come from the log of each search in the games with Stockfish 19,
on Aura's own turns. The middle move is far smaller than the average, because
a few hard positions take most of the work.

| Games | Middle move | Average move |
|---|---|---|
| The seven finished games | 75 million positions | 265 million |
| All eleven, with the four broken off | 127 million | 465 million |
| The recorded game, Demo 08 | 60 million | 320 million |

## The judgment

A position's score, for the side to move, is

> score = pieces + out · max(0, h_mover) + across · max(0, h_other) + bias

- **pieces** is what each piece is worth where it stands, the mover's minus
  the other side's.
- **h_mover** and **h_other** are one hidden layer, 128 units wide in the
  December games, worked out once from each player's side with the same
  weights. Each piece adds one row, picked by its kind, whose it is, and its
  square seen from that side.

That makes it a close relative of the networks chess engines call NNUE. It
was fitted with Adam, 1,024 positions at a time at a rate of 0.001, to the
chance of winning that the teacher's score implies.

## Who teaches it

The learning isn't tied to one teacher. Aura asks every judge it has about
positions from its own games: its own quick look, its own longer search, and
any outside program it can reach. It checks whose opinions best foretold how
its games ended, and learns from the ones that did better than its quick look.
What it learned is kept only if it passes a test against what Aura was using
before.
[Whose judgment is better](../core/cognition/who_judges_better.py) ·
[Learning from it](../core/cognition/learning_from_a_better_one.py)

Two teachers have been tried, both in chess. Each version played 240 games
from the same openings against Stockfish held to a depth of 6, at half a
second a move, on December 3. A win counts as 1 and a draw as a half.

| Taught by | Score a game |
|---|---|
| Before the lesson | 0.433 ± 0.025 |
| Aura's own longer search | 0.519 ± 0.025 |
| Stockfish | 0.583 ± 0.024 |

The network in the December games learned from about 21 million positions that
Stockfish scored after looking at 1,500 positions each. So its judgment is
distilled from Stockfish, and the game it drew was with its own teacher at
full strength.

## What's been shown, and what hasn't

| | Rules learned by watching | Same compiled search | Taught by a better judge | Strong play |
|---|---|---|---|---|
| Chess | Yes | Yes | Yes | Drew 4 and lost 3 against Stockfish 19 |
| Checkers | Yes | Yes, and its move counts match the published ones | Not tried | Not measured |
| A made-up game | Yes | Yes | Not tried | Not measured |

An outside teacher has to speak UCI, the protocol chess engines use. Another
protocol needs its own adapter. Tic-tac-toe and Connect Four are played by a
different search in Aura, because pieces are placed there and never move.

## Run it yourself

The three games are described in
[one file](../tests/fixtures/a_game_of_pieces_to_learn.py), and the learner
never gets to see it. These check the move counts against the published ones,
and that the learner works the rules out from random play:

```bash
python -m pytest tests/test_she_learns_a_game_of_pieces.py
```

```bash
python -m pytest tests/test_pieces_take_over_one_another_and_again.py
```

This one gives the numbers. Ten learners each watch a thousand random moves of a
game, then say which moves are legal in 200 positions they haven't seen. A
position counts only if every move is right. For chess the middle learner gets
95% and the worst 55%. For checkers all ten get 100%. For the made-up game the
middle one gets 100% and the worst 88%. It takes about a minute.

```bash
python tools/check_rules_learned_by_watching.py --moves 1000 --learners 10
```

All eleven games with Stockfish 19 from December 17 to 21, the lost ones and
the broken-off ones included, are listed in
[Make the System the Calculator](https://zenodo.org/records/25714286).
[Demo 08](DEMOS_AND_RELATED_WORK.md#demo-08) is one of the four draws.
