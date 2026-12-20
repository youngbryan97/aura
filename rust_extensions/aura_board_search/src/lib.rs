//! Search for games of pieces that move by their kind, read from a description.
//!
//! The game comes in as data (core/agency/pieces_by_their_kind.py): a board's size, each kind as steps (leaps and
//! rides, steps that only move or only take, steps only an unmoved piece makes, passing), royal kinds, kinds that
//! become others on the far row, a royal that crosses with a partner, and the draw counts. Nothing here knows a game.
//! What a kind and a square are worth comes in as weights measured by playing; the search is alpha-beta with the
//! general refinements of game-tree search: iterative deepening, a transposition table, quiescence on takes, null
//! moves, late-move reductions, killer and history ordering, and margins: a line whose verdict cannot change by as
//! much as a quiet move has moved her judgement, for each ply left, is not looked at further.

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

mod a_layer_fitted;
mod ending_pages;
mod room;

const EMPTY: u8 = 0;
/// What lies beyond a search's horizon, counted per side from the rules alone: quantities that change little in a move
/// and decide games long after, so no search's end sees what they come to. In order: how far each piece that only goes
/// forward and becomes another kind has come with no such piece of the other side ahead of it to stop it (each counted
/// as the square of the share of the way it has come); such pieces with no quiet move forward; pieces held by another of
/// their side; squares in the other side's half that the side reaches and the other does not; and pieces of the side
/// beside its royal one.
const BEYOND: usize = 5;
const OFF: u8 = 255;
const NONE: u16 = u16::MAX;
const MATE: i32 = 1_000_000;
const INF: i32 = 2_000_000;
const MAX_PLY: usize = 128;

#[derive(Deserialize, Clone, PartialEq, Eq)]
struct StepD {
    offsets: Vec<(i32, i32)>,
    rides: i32,
    may: String,
    only_unmoved: bool,
    leaves_passable: bool,
    takes_in_passing: bool,
    /// Whether the game has shown this way often enough to be relied on. A side asked to be wary of its own unsure ways
    /// does not count on them past its first move (see `Board::wary`).
    #[serde(default = "sure_by_default")]
    sure: bool,
}

fn sure_by_default() -> bool {
    true
}

#[derive(Deserialize, Clone)]
struct KindD {
    letter: String,
    steps: Vec<StepD>,
    royal: bool,
    becomes: Vec<String>,
    cannot_go_back: bool,
    crosses_with: String,
    #[serde(default)]
    takes_again: bool,
    #[serde(default)]
    wins_arriving: bool,
}

#[derive(Deserialize)]
struct FamilyD {
    rows: i32,
    columns: i32,
    kinds: Vec<KindD>,
    count_to_draw: i32,
    repeats_to_draw: i32,
    no_move_unattacked: String,
    #[serde(default)]
    takes_first: bool,
    /// How many pieces stood at the start: how far the board has emptied is counted against it.
    #[serde(default)]
    start_count: i32,
    #[serde(default)]
    unmoved_home_rows: Vec<(usize, String, i32)>,
}

#[derive(Deserialize, Clone)]
struct PosD {
    cells: Vec<(i32, i32, i32, String)>,
    turn: i32,
    unmoved: Vec<(i32, i32)>,
    passable: Option<((i32, i32), (i32, i32))>,
    count: i32,
    #[serde(default)]
    history: Vec<PosD>,
    /// The side that acts in the world this search is for, and so does not count on its own unsure ways.
    #[serde(default)]
    wary: Option<i32>,
    /// Moves the other side has been seen to make, as (row, column) from and to and the share of its moves each was:
    /// tried early where they could make them again.
    #[serde(default)]
    expected: Vec<(i32, i32, i32, i32, f64)>,
}

#[derive(Deserialize, Default)]
struct WeightsD {
    #[serde(default)]
    worth: HashMap<String, f64>,
    #[serde(default)]
    mobility: HashMap<String, f64>,
    /// Per kind, rows by columns in the first side's frame; the second side's is mirrored across the middle row.
    #[serde(default)]
    squares: HashMap<String, Vec<Vec<f64>>>,
    #[serde(default)]
    tempo: f64,
    /// Per attack on a square next to a royal piece, against that royal's side.
    #[serde(default)]
    royal_pressed: f64,
    /// Per kind, against its side, for each piece of it the other side attacks and its own side does not defend:
    /// what she cannot afford to lose (core/cognition/what_she_cannot_afford_to_lose.py).
    #[serde(default)]
    exposed: HashMap<String, f64>,
    /// A second judgement, learned from what her longer looks found positions worth: added to the first.
    /// Given whole, or by the key it is held under (``hold_layer``).
    #[serde(default)]
    learned: Option<GivenLayer>,
    /// Per quantity of what lies beyond the horizon, in BEYOND's order: its worth to the side that has more of it.
    #[serde(default)]
    beyond: Vec<f64>,
    /// How she searches: the numbers her look is shaped by, tuned by her own games where she has tuned them.
    #[serde(default)]
    habits: Habits,
    /// Per kind, rows by columns in the first side's frame as `squares` is: what each square adds as the board empties,
    /// weighed by the share of the pieces at the start that are gone.
    #[serde(default)]
    emptying: HashMap<String, Vec<Vec<f64>>>,
}

/// How she searches, in numbers: how far a late move's look is shortened, how many quiet moves are tried near the end
/// of a look, how many plies margins reach and how wide they are, how far a passed turn shortens a look, and how wide
/// a look's first window is. Each begins where it was set by hand and measured (22 November 2026), and her rehearsal
/// may move it by playing herself.
#[derive(Deserialize, Serialize, Clone, Copy)]
#[serde(default)]
struct Habits {
    shorten_from: f64,
    shorten_by: f64,
    quiet_tried: f64,
    quiet_tried_within: f64,
    margin_within: f64,
    futile_within: f64,
    futile_margins: f64,
    take_margins: f64,
    asked_takes_within: f64,
    asked_takes_margins: f64,
    passed_turn: f64,
    passed_turn_by: f64,
    window: f64,
    /// How much of what her quick judgement has been found off by, in positions whose commonest pieces stand as these
    /// do, is put back into it: none leaves her judgement as it was. A person's quick sense of a kind of position is
    /// corrected by how far it has been off in positions like it; this is that, kept while she searches.
    corrected: f64,
    /// How a search given a soft time decides when to stop (`Searcher::soft`): each change of its best move between
    /// depths adds `unsteady_by` of the soft time, those changes fading by `unsteady_kept` a depth; a score that fell
    /// by more than a quiet move's worth adds `falling_by`; and a best move unchanged three depths running stops it
    /// once `steady_share` of the soft time is gone. The general shape of an anytime search's time: think longer where
    /// more thinking is likely to change the decision, and stop where it is not.
    unsteady_by: f64,
    unsteady_kept: f64,
    falling_by: f64,
    steady_share: f64,
    /// Whether what one move's search learned of which moves tend to be best (its history and countermoves) is kept,
    /// halved, for the next move's search of the same game: 1 keeps it, nought starts each move afresh.
    keeps_ordering: f64,
    /// Whether a take is weighed by what it comes to once both sides have taken back on its square while it pays them
    /// (`Searcher::exchange`): 1 orders the takes that lose after the quiet moves and leaves them unlooked at past the
    /// horizon, nought weighs a take by what it takes.
    weighs_exchanges: f64,
    /// Within this many plies of a look's end, away from her best line and out of check, a move that loses more than
    /// it can win back once its square is fought over is not looked at: a take that loses more than
    /// `exchange_takes_margins` margins a ply, a quiet move that loses more than `exchange_quiet_margins` margins a
    /// ply squared. Nought looks at them all.
    exchange_within: f64,
    exchange_takes_margins: f64,
    exchange_quiet_margins: f64,
    /// Whether what a look past the horizon found is kept in the table, where a deeper look's finding is not
    /// displaced by it: 1 keeps it, nought does not.
    keeps_the_horizon: f64,
    /// Whether a look past the horizon ends a game as the search does: a side left no move there has lost or drawn by
    /// the rules, and a position repeated or counted out is drawn. Nought judges it as it stands, as before: a side
    /// left no move a queen down was scored a queen down, +569, where it was a draw (suggestions of 23 November 2026).
    ends_past_the_horizon: f64,
    /// From this many plies of look on, a position the table holds no best move for is looked at a ply shorter, for
    /// a shorter look finds one to begin with next time: nought never.
    unhinted_from: f64,
    /// Whether a position judged better for the side to move than the one two plies before (its side's last turn)
    /// is looked at more fully: where it is not improving, a late quiet move is shortened a ply more and fewer quiet
    /// moves are tried near the end of a look. Nought looks at both alike.
    improving: f64,
    /// What a drawn game is worth to the side she plays (the side the look is wary for), in her judgement's units:
    /// the judgement at which her chance against this opponent is even, as her games against it have turned out.
    /// Nought where the two sides are as likely to win, as against herself.
    draw_worth: f64,
    /// Where a look is about to end and her two judgements of the position disagree by more than this many margins
    /// (what her learned judgement adds to the weighted sum), the look goes a ply further, once on a line: what she
    /// is unsure of is looked into. Nought never.
    unsure_extends: f64,
    /// The chance that another depth changes the answer, as her own searches have shown it
    /// (core/cognition/when_more_thought_changes_the_answer.py): a logistic curve over how often the best move has
    /// changed lately (fading as `unsteady_kept`), how many depths it has held, how far the score just fell in
    /// margins, and the depth. Given it, a soft time is spent by it: the time meant, scaled by that chance against
    /// `flip_mean`, how often a depth has changed the answer. `flip_mean` nought spends it by the rule above.
    flip_mean: f64,
    flip_level: f64,
    flip_changes: f64,
    flip_held: f64,
    flip_fell: f64,
    flip_depth: f64,
    /// The curve's weight on the share of a depth's positions looked at under the move it chose.
    flip_share: f64,
    /// A soft time is given back where the chance that any depth still to come changes the answer, by the same curve
    /// (`Signs::chance_of_any_to_come`), is under this, whatever time it was meant to take. Nought never.
    flip_enough: f64,
    /// How much history shortens a late move's look less, a ply for each so much of it (nought: history does not
    /// change how far a move is shortened). A quiet move that has often been best looks further; one that has often
    /// failed, less far.
    history_lengthens_by: f64,
    /// The most plies a passed turn's look is shortened further for each margin her judgement stands above the
    /// bound: the further above, the less a short look risks. Nought shortens it by depth alone.
    passed_turn_margins: f64,
    /// From this many plies of look on, the move the table holds as best is looked at a ply further where every
    /// other move, looked at half as far, falls short of what the table says it is worth by `singular_margins`
    /// sixty-fourths of a margin a ply: a move that alone holds the position is looked into. Nought never.
    singular_from: f64,
    singular_margins: f64,
    /// How far her quick judgement is drawn toward what a drawn game is worth as the count toward a draw by the rules
    /// runs up: at 1 it is halfway there when the count is at the draw, by the share of the count gone. A position no
    /// side makes progress in is worth less than it looks, the nearer the rules come to ending it. Nought leaves it.
    count_nears_draw: f64,
    /// Whether a look bounds its window by the nearest end that could still come (1): a side cannot be found to win
    /// sooner than the plies already played allow, nor lose later. Nought leaves the window as given.
    outcome_bounds: f64,
    /// How much of what her quick judgement has been found off by, in positions where each side's pieces other than
    /// the commonest kind stand as these do, is put back into it, beside `corrected`. Nought none.
    corrected_by_others: f64,
    /// How much what takes have done before, per piece, square it comes to and kind it takes, puts a take earlier or
    /// later among the takes. Nought orders takes by what they take and with what alone.
    takes_learned: f64,
    /// How much what a quiet move has done before where the commonest kind's pieces stood as they stand now adds to
    /// what is known of it. Nought none.
    history_by_arrangement: f64,
    /// How much what a move has done as an answer to the moves three and four plies before adds to what is known of
    /// it, and whether that is learned. Nought none.
    follow_further: f64,
    /// How many plies less a late move is shortened in a position a look has once found on its best line, though not
    /// on it now. Nought none.
    once_on_best_line: f64,
    /// Whether a score past the bound is drawn toward the bound by one part in the plies looked plus one (1), as less
    /// sure the further past it is. Nought leaves it.
    cut_blends: f64,
    /// Whether a side that can go back, by one move it could make back again, to a position already met on the line a
    /// look follows holds at least the draw that would be (1). Nought looks no further than the positions met.
    goes_back_draws: f64,
    /// With `singular_from`: where the other moves, looked at half as far, pass the bound too, the position is past
    /// it whichever is played, and is looked at no further (1; nought looks on).
    others_pass_too: f64,
    /// With `singular_from`: how many plies less far the table's move is looked at where it alone does not hold the
    /// position and the table says it passes the bound: there is more than one good way. Nought shortens none.
    not_alone_shortens: f64,
    /// With `singular_from`: by how many margins more the others must fall short for the one that holds to be looked
    /// at two plies further. Nought never.
    far_alone_margins: f64,
    /// Whether the cuts near the end of a look count the plies a move would be looked at once shortened (1), or the
    /// plies of the look it is in (nought). A move that comes late in a deep look is looked at as little as an early
    /// one in a shallow look, and is as little worth looking at.
    cuts_by_what_is_left: f64,
    /// How many plies shorter late quiet moves are looked at where the table's best move is a take: a position a take
    /// decides is seldom decided by a quiet move. Nought leaves them.
    take_first_shortens: f64,
    /// Whether a move that beat the bound in a shortened look is looked at again by how far it beat the best so far: a
    /// ply further where by much, a ply less where by next to nothing (1), or at the full depth always (nought).
    asks_again_by_how_far: f64,
    /// Whether a look stopped partway through a depth keeps what that depth had found: a move looked at whole there and
    /// found better than the best of the depth before (1), or only what whole depths found (nought).
    keeps_the_unfinished: f64,
    /// Whether, between depths, a look given a soft time foretells what the next depth will take from how its last
    /// depths grew, and stops where finishing that depth would end further from the time it means to take than
    /// stopping now does (1), or begins every depth while it is short of that time (nought). LIVE 17 December 2026,
    /// against Stockfish, turn 66 began a depth at 40 s of a 45 s share and was stopped at 127 s, the most it could
    /// take, its move unchanged through 46 depths.
    predicts_the_next: f64,
    /// Whether a look past the horizon begins with the move the table holds as best there, and tells the table the one
    /// it found (1; nought neither).
    hints_the_horizon: f64,
    /// Whether a look is a ply shorter where the move before it was itself looked at shortened and both sides' quick
    /// judgements, added, say the side to move stands well by a margin, and a ply further where they were shortened by
    /// three or more and the other side stands no worse than before it moved (1; nought neither).
    told_by_the_last: f64,
    /// How many plies shorter late moves are looked at where more than two of the moves looked at before them in the
    /// positions after this one were refuted at once. Nought leaves them.
    refuted_at_once_shortens: f64,
    /// Whether searchers beside the first spread over depths, each passing over some in its own phase, so that they
    /// look where the first is not yet looking and not where it already is: 1 spreads them, nought lets each go
    /// depth by depth.
    helpers_spread: f64,
    /// Whether the answer is the one of whichever searcher completed the deepest look (its score breaking ties), not
    /// the first searcher's alone: 1 takes the deepest, nought the first's.
    deepest_answers: f64,
    /// How far a move the other side has been seen to make is put forward among the quiet moves at their turns, as
    /// history counted for its share of their moves (`PosD::expected`). Nought leaves it as any other move.
    expected_weight: f64,
    /// How much of what the side to move stands to lose to a second threat is counted against it: where two or more
    /// of its pieces would each be lost to an exchange on their squares, it can save one, and the next largest loss
    /// is counted, by this share. Nought counts none: a look that stops with two threats standing sees neither.
    double_threats: f64,
    /// How much a quiet move is put forward for having refuted, before, the move just made by the same piece to the
    /// same square (a history of answers to each arrival): nought leaves the order to the history of the move alone.
    follow_up: f64,
    /// From how many plies a look asks first whether a take, looked at four plies shorter, already beats the bound
    /// by `short_look_cuts_margins` margins: where one does, the position is past the bound and the full look is not
    /// made. Nought never. MEASURED 4 December 2026 against Stockfish to depth 6, her judgement learned from it, half
    /// a second a move, 360 openings paired: from five plies she scored 0.636 where she scored 0.595 without, +0.041
    /// +- 0.027 a game (1.5 standard errors), better in both runs of 180; a look to fifteen plies took 41% fewer
    /// positions. Set from five, so that her trials of how she looks can move it, as they move only habits above nought.
    short_look_cuts_from: f64,
    short_look_cuts_margins: f64,
    /// Where what is learned of a quiet move settles: each time it does well or badly its history moves a share of
    /// the way toward this much, or this much the other way, so what it did lately counts and none grows without end.
    /// Nought adds the depth squared each time, and halves them all when one grows past a million.
    history_settles: f64,
    /// How much a quiet move is put forward for having done well after the same side's own last move, beside what
    /// `follow_up` counts for the other side's. Nought leaves it out.
    own_follow_up: f64,
    /// How many plies shorter a take that loses once its square is fought over is looked at, where a late quiet move
    /// would be shortened too. Nought looks at it in full.
    losing_takes_shortened: f64,
    /// How many plies more a late move is shortened where the position is expected to be past the bound (it was come
    /// to by a move thought to be poor). Nought shortens it alike.
    expected_past_shortens: f64,
    /// Within how many plies of a look's end a quiet move that has done badly (`history_fails_by` a ply) is not
    /// looked at. Nought looks at it.
    history_passes_within: f64,
    history_fails_by: f64,
    /// How many margins a ply a position must stand past the bound by for the plies left not to be looked at
    /// (`margin_within`), and how many plies' worth of them are let off where the position is improving.
    past_margins: f64,
    past_margins_improving: f64,
    /// Margins a quiet move is allowed beside `futile_margins` for each ply. The plies are those left: counted instead
    /// as those the move would be looked at once shortened for coming late, MEASURED 12 December 2026 in her model of
    /// chess, it scored 0.490 +- 0.018 a game against this.
    futile_base: f64,
    /// The first ply past the horizon looks also at the quiet moves that attack their royal piece, where the position as
    /// it stands is no more than this many margins short of the bound: nought looks at takes alone. A game whose quiet
    /// moves change her judgement by nothing has no margin, and they are always looked at there.
    checks_at_the_horizon: f64,
    /// Whether a side in check is looked at a ply further: nought counts the ply like any other.
    check_goes_further: f64,
    /// How many moves of a position are looked at in full before the ones after them are shortened for coming late.
    in_full: f64,
    /// How many plies less a late move is shortened along her best line, and how many more where the position is not
    /// improving (`improving`).
    best_line_lengthens: f64,
    worsening_shortens: f64,
}

impl Default for Habits {
    fn default() -> Habits {
        // Margins are in the most one quiet move has moved her judgement (``measure_the_margin``), some two of her
        // commonest piece in her model of chess. MEASURED 12 December 2026 in games against Stockfish, whom they are set to
        // meet: games against herself had said +0.12 a game of settings that came to nothing there. Each change was on or
        // off by chance in each game, its opening's other games the other way round, 240,000 positions a move against
        // Stockfish's 2,500, over 1,748 games. The cuts near a look's end counted by the plies a move would be looked at
        // once shortened, what a look stopped partway had found, the table's move past the horizon, looking again by how
        // far, and late moves shortened more past the bound: +0.041 +- 0.017 a game together. A window less than half as
        // wide, less under a take, and the two rules that read the moves just made: +0.016 +- 0.017 with a passed turn
        // looked at less far, which cost 0.033 +- 0.008 a game in a small made-up game and was left out.
        Habits {
            shorten_from: 0.75,
            shorten_by: 2.25,
            quiet_tried: 3.0,
            quiet_tried_within: 6.0,
            margin_within: 7.0,
            futile_within: 10.0,
            futile_margins: 0.3,
            take_margins: 2.0,
            asked_takes_within: 2.0,
            asked_takes_margins: 2.0,
            passed_turn: 2.7,
            passed_turn_by: 4.0,
            window: 20.0,
            // Measured 23 November 2026 against Stockfish held to depth 5, 160 games each way at 0.2 s a move: kept
            // with the table and carried from move to move, 0.406 on against 0.394 off; kept per move, 0.422 both.
            corrected: 1.0,
            unsteady_by: 1.0,
            unsteady_kept: 0.5,
            falling_by: 0.5,
            steady_share: 1.0,
            keeps_ordering: 0.0,
            // Measured 23 November 2026 in her model of chess, 300 games each: 0.702 against weighing a take by what
            // it takes at equal nodes, and 0.637 with her nodes cut by the 12 per cent the weighing costs.
            weighs_exchanges: 1.0,
            exchange_within: 20.0,
            exchange_takes_margins: 0.5,
            exchange_quiet_margins: 0.1,
            // Measured 23 November 2026 in her model of chess at equal nodes, 300 games against the habits as they
            // were: keeping the horizon 0.507 +- 0.026; shortening an unhinted look from four plies 0.558 and, from
            // other openings, 0.493; looking more fully where improving 0.560 and 0.535 (pooled 0.548 +- 0.018).
            keeps_the_horizon: 1.0,
            ends_past_the_horizon: 1.0,
            unhinted_from: 0.0,
            improving: 1.0,
            draw_worth: 0.0,
            unsure_extends: 0.0,
            flip_mean: 0.0,
            flip_level: 0.0,
            flip_changes: 0.0,
            flip_held: 0.0,
            flip_fell: 0.0,
            flip_depth: 0.0,
            flip_share: 0.0,
            flip_enough: 0.0,
            history_lengthens_by: 8192.0,
            passed_turn_margins: 1.0,
            singular_from: 0.0,
            singular_margins: 64.0,
            count_nears_draw: 0.0,
            outcome_bounds: 0.0,
            corrected_by_others: 0.0,
            takes_learned: 0.0,
            history_by_arrangement: 0.0,
            follow_further: 0.0,
            once_on_best_line: 0.0,
            cut_blends: 0.0,
            goes_back_draws: 0.0,
            others_pass_too: 0.0,
            not_alone_shortens: 0.0,
            far_alone_margins: 0.0,
            // Measured 23 November 2026 against Stockfish held to depth 6 on three threads, 0.2 s a move, 120 games
            // each: both on 0.350 +- 0.032, both off 0.338 +- 0.032; on eight threads for three seconds, a ply deeper
            // over four positions.
            helpers_spread: 1.0,
            deepest_answers: 1.0,
            expected_weight: 0.0,
            // Measured in her model of chess at equal nodes, 300 games: 0.465 +- 0.025 at a full share.
            double_threats: 0.0,
            // Measured 28 November 2026 on her kept weights in her model of chess, against the habits as they were:
            // 0.520 +- 0.025 and 0.525 +- 0.025 over 300 games from two sets of openings at 20,000 nodes a move,
            // 0.528 +- 0.032 over 180 at 100,000; twice the weight 0.493. It costs 2.5 per cent of nodes a second.
            follow_up: 1.0,
            short_look_cuts_from: 5.0,
            short_look_cuts_margins: 2.0,
            history_settles: 16384.0,
            own_follow_up: 0.5,
            losing_takes_shortened: 1.0,
            expected_past_shortens: 1.25,
            history_passes_within: 6.0,
            history_fails_by: 4096.0,
            past_margins: 0.5,
            past_margins_improving: 0.5,
            futile_base: 0.25,
            checks_at_the_horizon: 1.0,
            check_goes_further: 0.0,
            in_full: 3.0,
            best_line_lengthens: 1.0,
            worsening_shortens: 1.0,
            cuts_by_what_is_left: 1.0,
            take_first_shortens: 1.0,
            asks_again_by_how_far: 1.0,
            keeps_the_unfinished: 1.0,
            predicts_the_next: 0.0,
            hints_the_horizon: 1.0,
            told_by_the_last: 1.0,
            refuted_at_once_shortens: 1.0,
        }
    }
}

/// A learned judgement as her weights give it: whole, or the key it is held under.
#[derive(Deserialize)]
#[serde(untagged)]
enum GivenLayer {
    Held { held: String },
    Whole(Box<LearnedD>),
}

/// One hidden layer over which kind stands where, from the side to move: per kind, for the mover's pieces and the
/// other side's, a row of weights into the hidden layer for each square in the mover's own frame.
#[derive(Deserialize, Clone)]
struct LearnedD {
    hidden: usize,
    #[serde(default)]
    own: HashMap<String, Vec<Vec<f32>>>,
    #[serde(default)]
    theirs: HashMap<String, Vec<Vec<f32>>>,
    first_bias: Vec<f32>,
    out: Vec<f32>,
    out_bias: f32,
    /// The output's weights for the hidden layer as the side not to move sees the position, through the same rows.
    /// Empty where the judgement was learned from the mover's view alone.
    #[serde(default)]
    across: Vec<f32>,
    /// Per number of pieces standing, a row of weights into the hidden layer: the same pieces in the same places
    /// stand differently on a board that has emptied. Empty where the judgement was learned without it.
    #[serde(default)]
    count: Vec<Vec<f32>>,
    /// Per kind, a row of weights into the hidden layer for each number of that kind the viewing side has, and for each
    /// number the other side has: what two of a kind are worth together beside each alone. The last row of each holds
    /// for that number and more. Empty where the judgement was learned without them.
    #[serde(default)]
    counted_own: HashMap<String, Vec<Vec<f32>>>,
    #[serde(default)]
    counted_theirs: HashMap<String, Vec<Vec<f32>>>,
    /// Per kind, a row of weights into the hidden layer for how far each of its pieces stands from each side's royal
    /// pieces (core/agency/standing_to_what_is_kept_safe.py): by (theirs, whose royal, steps away, a step being one
    /// square in any direction), four spans of rows. Empty where the judgement was learned without it.
    #[serde(default)]
    around: HashMap<String, Vec<Vec<f32>>>,
    /// A second hidden layer between the first and the output, where there is one: for each unit of the first as the
    /// mover sees the position, and then as the other side does, a row of weights into it; ``out`` then weighs its
    /// units, and ``across`` is empty.
    #[serde(default)]
    upper: Vec<Vec<f32>>,
    #[serde(default)]
    upper_bias: Vec<f32>,
    /// Whether it was learned on top of what each piece is worth where it stands, alone: her first look then leaves
    /// out what asks for a walk of each side's reach (mobility, pressure on a royal piece, what is left exposed, what
    /// lies beyond the horizon), which such a layer foretells by itself.
    #[serde(default)]
    by_pieces_alone: bool,
    /// Where each side's pieces are also read in the zone its royal piece stands in: for each square in the side's own
    /// frame the zone a royal piece there stands in, and one more for a side with no royal piece or more than one.
    #[serde(default)]
    zones: Vec<u8>,
    /// The rows each zone adds to each kind's pieces as a side in that zone sees them, where the layer reads zones.
    #[serde(default)]
    zoned: Option<ZonedD>,
}

/// The rows the zones add, kept small: only the rows that add anything, each with its number, in thousandths. A layer
/// 128 wide read in 65 zones has 12.8 million of them, and as lists of numbers it took hundreds of megabytes to hold.
#[derive(Deserialize, Clone)]
struct ZonedD {
    /// The kinds by letter, in the order the rows are numbered by.
    kinds: Vec<String>,
    /// How many zones there are.
    count: usize,
    /// Each row's number (unsigned, four bytes, least first), in base64: of zone ``z``, kind ``k`` (in ``kinds``), the
    /// side's own (0) or the other's (1), square ``q``, the row ``((z * kinds + k) * 2 + side) * squares + q``.
    rows: String,
    /// Each row's weights in thousandths, ``width`` bytes each (signed, least first), row after row, in base64.
    thousandths: String,
    width: usize,
}

/// Bytes written in base64 (the standard alphabet, padded or not).
fn from_base64(text: &str) -> Result<Vec<u8>, String> {
    let mut value = [u8::MAX; 256];
    for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().enumerate() {
        value[*c as usize] = i as u8;
    }
    let text = text.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut held, mut bits) = (0u32, 0u32);
    for &c in text {
        let v = value[c as usize];
        if v == u8::MAX {
            return Err("learned: the zones' rows are not written in base64".into());
        }
        held = (held << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((held >> bits) as u8);
            held &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// The learned judgement as the search reads it: weights by (kind, the mover's or not, square) into the hidden layer,
/// in thousandths of a unit (WEIGHT_UNIT). Practice writes them to three places, so whole thousandths hold them
/// exactly, and sums of them come out the same in any order: a layer kept move by move and one worked out afresh
/// agree to the last unit.
struct Learned {
    hidden: usize,
    by_pieces_alone: bool,
    first: Vec<i32>,
    first_bias: Vec<i32>,
    out: Vec<f32>,
    out_bias: f32,
    /// The output's weights for the other side's view; none where only the mover's is read.
    across: Vec<f32>,
    /// Rows by the number of pieces standing, one after another; none where there are none.
    count: Vec<i32>,
    /// Rows by (kind, theirs, whose royal, steps away), one after another; none where there are none.
    around: Vec<i32>,
    /// How many units a second hidden layer has; none where there is one layer.
    second: usize,
    /// Into the second layer, a row for each first-layer unit of each side read, one after another; and its bias, in
    /// thousandths as the first layer's sums are.
    upper: Vec<f32>,
    upper_bias: Vec<f32>,
    /// How many sides' views of the first layer the output reads: the mover's, or both.
    sides: usize,
    /// Each side's zone by where its royal piece stands, as ``LearnedD::zones``; none where there are no zones. ``first``
    /// then holds a block of rows for each zone, each the rows of every zone with that zone's added.
    zone_of: Vec<u8>,
    /// How many rows a block of ``first`` has: one for each kind, side and square.
    block: usize,
    /// Rows by (kind, the viewing side's or the other's, how many of that kind the side has), ``counted_up_to`` numbers
    /// a kind and side, one after another; none where there are none. The last number holds for it and more.
    kinds_counted: Vec<i32>,
    counted_up_to: usize,
}

/// The most zones a learned layer may read pieces in.
const ZONES_AT_MOST: usize = 256;

/// The most units a second hidden layer may have.
const SECOND_AT_MOST: usize = 64;

/// The most hidden units a learned judgement may have.
const HIDDEN_AT_MOST: usize = 1024;

/// The learned layer's weights are kept in whole parts of this many to one.
const WEIGHT_UNIT: f32 = 1000.0;

/// The row a learned layer weighs ``n`` pieces of code ``c`` by, as side ``p`` sees the position.
fn counted_row(l: &Learned, c: u8, n: i32, p: usize) -> &[i32] {
    let theirs = (side_of(c) != p) as usize;
    let at = ((kind_of(c) * 2 + theirs) * l.counted_up_to + (n.max(0) as usize).min(l.counted_up_to - 1)) * l.hidden;
    &l.kinds_counted[at..at + l.hidden]
}

/// The rows for how many pieces of each code stand (``by_code``), as side ``p`` sees the position, added to ``into``.
fn kinds_counted_added(l: &Learned, by_code: &[u8], p: usize, into: &mut [i32]) {
    for (c, &n) in by_code.iter().enumerate().skip(1) {
        for (x, w) in into[..l.hidden].iter_mut().zip(counted_row(l, c as u8, n as i32, p)) {
            *x += w;
        }
    }
}

/// The most codes of pieces a layer that weighs how many of each kind each side has may be read on: one for each kind
/// and side, and one for no piece.
const CODES_COUNTED_AT_MOST: usize = 64;

fn in_weight_units(row: &[f32]) -> Vec<i32> {
    row.iter().map(|x| (x * WEIGHT_UNIT).round() as i32).collect()
}

/// A layer handed over once and asked for by its key from then on: as it was given, and as each board it was asked for
/// on reads it. Reading one 256 wide took four thousandths of a second and writing it out twenty-five, and a practice
/// game asks for a search of three at every move (measured 12 December 2026).
struct HeldLayer {
    key: String,
    given: LearnedD,
    read: Vec<(String, Arc<Learned>)>,
}

static LAYERS: OnceLock<Mutex<Vec<HeldLayer>>> = OnceLock::new();

/// How many layers are held at once, the last ones handed over: hers and those of the judges on test, for a few boards.
const LAYERS_HELD: usize = 16;

/// The learned judgement her weights give, for the board ``f`` describes.
fn layer_read(f: &FamilyD, given: &GivenLayer) -> Result<Arc<Learned>, String> {
    let key = match given {
        GivenLayer::Whole(whole) => return Learned::of(f, whole).map(Arc::new),
        GivenLayer::Held { held } => held,
    };
    let board = format!("{}x{} {}", f.rows, f.columns,
                        f.kinds.iter().map(|k| k.letter.as_str()).collect::<Vec<_>>().join("\n"));
    let mut layers = LAYERS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
    let layer = layers.iter_mut().find(|l| l.key == *key).ok_or(format!("learned: no layer is held as {key}"))?;
    if let Some((_, read)) = layer.read.iter().find(|(b, _)| *b == board) {
        return Ok(Arc::clone(read));
    }
    let read = Arc::new(Learned::of(f, &layer.given)?);
    layer.read.push((board, Arc::clone(&read)));
    Ok(read)
}

/// How many of the layers held may read pieces in zones: a layer on test is matched against hers, two at once. A layer
/// 128 wide read in 65 zones is a block of rows for each zone as a board reads it, 51 megabytes.
const ZONED_HELD: usize = 2;

/// Holds the learned judgement ``layer`` (as her weights give one) under ``key``, so that weights may give
/// {"held": key} in its place, and lets go of the first handed over where more than LAYERS_HELD are held, or more than
/// ZONED_HELD of them read zones. The keys held now.
#[pyfunction]
fn hold_layer(key: &str, layer: &str) -> PyResult<Vec<String>> {
    let given: LearnedD = serde_json::from_str(layer).map_err(|e| PyValueError::new_err(format!("learned: {e}")))?;
    let mut layers = LAYERS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
    layers.retain(|l| l.key != key);
    layers.push(HeldLayer { key: key.to_string(), given, read: Vec::new() });
    let over = layers.len().saturating_sub(LAYERS_HELD);
    layers.drain(..over);
    while layers.iter().filter(|l| l.given.zoned.is_some()).count() > ZONED_HELD {
        let first = layers.iter().position(|l| l.given.zoned.is_some()).expect("a layer that reads zones");
        layers.remove(first);
    }
    Ok(layers.iter().map(|l| l.key.clone()).collect())
}

impl Learned {
    fn of(f: &FamilyD, l: &LearnedD) -> Result<Learned, String> {
        let squares = (f.rows * f.columns) as usize;
        let second = l.upper_bias.len();
        let read = if second == 0 { l.hidden } else { second };
        if l.hidden == 0 || l.hidden > HIDDEN_AT_MOST || l.first_bias.len() != l.hidden || l.out.len() != read {
            return Err("learned: hidden layer sizes disagree".into());
        }
        if !l.across.is_empty() && (l.across.len() != l.hidden || second > 0) {
            return Err("learned: the other side's view is not weighed as the layer is".into());
        }
        if second > SECOND_AT_MOST || (second > 0 && l.upper.len() != l.hidden && l.upper.len() != 2 * l.hidden)
            || l.upper.iter().any(|row| row.len() != second) || (second == 0 && !l.upper.is_empty())
        {
            return Err("learned: the second layer's sizes disagree".into());
        }
        let block = f.kinds.len() * 2 * squares;
        let zones = l.zoned.as_ref().map_or(0, |z| z.count);
        if !l.zones.is_empty() || zones > 0 {
            if l.zones.len() != squares + 1 || zones == 0 || zones > ZONES_AT_MOST
                || l.zones.iter().any(|&z| z as usize >= zones)
            {
                return Err("learned: the zones are not one for each square and one more, each of a zone given".into());
            }
        }
        let mut first = vec![0f32; zones.max(1) * block * l.hidden];
        for z in 0..zones.max(1) {
            for (ki, k) in f.kinds.iter().enumerate() {
                for (rel, rows) in [(0usize, l.own.get(&k.letter)), (1usize, l.theirs.get(&k.letter))] {
                    let Some(rows) = rows else { continue };
                    if rows.len() != squares {
                        return Err(format!("learned: {} has {} squares, the board {}", k.letter, rows.len(), squares));
                    }
                    for (sq, row) in rows.iter().enumerate() {
                        if row.len() != l.hidden {
                            return Err("learned: a square's row is not the hidden layer's size".into());
                        }
                        let at = (z * block + (ki * 2 + rel) * squares + sq) * l.hidden;
                        first[at..at + l.hidden].copy_from_slice(row);
                    }
                }
            }
        }
        if let Some(zoned) = &l.zoned {
            let (numbers, values) = (from_base64(&zoned.rows)?, from_base64(&zoned.thousandths)?);
            let rows = numbers.len() / 4;
            if numbers.len() % 4 != 0 || !matches!(zoned.width, 2 | 4) || values.len() != rows * l.hidden * zoned.width {
                return Err("learned: the zones' rows and their weights disagree".into());
            }
            // Each kind the rows are numbered by, as this board numbers it; a kind it has not is left out.
            let here: Vec<Option<usize>> =
                zoned.kinds.iter().map(|letter| f.kinds.iter().position(|k| k.letter == *letter)).collect();
            let per_zone = here.len() * 2 * squares;
            for i in 0..rows {
                let number = u32::from_le_bytes(numbers[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                let (z, rest) = (number / per_zone.max(1), number % per_zone.max(1));
                if z >= zones {
                    return Err("learned: a zone's row is numbered past the zones".into());
                }
                let Some(ki) = here[rest / (2 * squares)] else { continue };
                let (rel, sq) = ((rest / squares) % 2, rest % squares);
                let at = (z * block + (ki * 2 + rel) * squares + sq) * l.hidden;
                let row = &values[i * l.hidden * zoned.width..(i + 1) * l.hidden * zoned.width];
                for (j, x) in first[at..at + l.hidden].iter_mut().enumerate() {
                    let w = if zoned.width == 2 {
                        i16::from_le_bytes([row[j * 2], row[j * 2 + 1]]) as f32
                    } else {
                        i32::from_le_bytes(row[j * 4..j * 4 + 4].try_into().unwrap()) as f32
                    };
                    *x += w / WEIGHT_UNIT;
                }
            }
        }
        if l.count.iter().any(|row| row.len() != l.hidden) {
            return Err("learned: a count's row is not the hidden layer's size".into());
        }
        let count: Vec<f32> = l.count.iter().flatten().copied().collect();
        if second > 0 && (!l.counted_own.is_empty() || !l.counted_theirs.is_empty()) {
            return Err("learned: a second layer does not read how many of each kind each side has".into());
        }
        if 1 + 2 * f.kinds.len() > CODES_COUNTED_AT_MOST && (!l.counted_own.is_empty() || !l.counted_theirs.is_empty()) {
            return Err("learned: too many kinds to weigh how many of each each side has".into());
        }
        // How many of each kind each side has: per kind this board has, its rows by number, the viewing side's then the
        // other's, each kind given as many numbers as the most any kind is given (a shorter one repeats its last row).
        let up_to = l.counted_own.values().chain(l.counted_theirs.values()).map(|rows| rows.len()).max().unwrap_or(0);
        let mut kinds_counted = Vec::new();
        if up_to > 0 {
            kinds_counted = vec![0f32; f.kinds.len() * 2 * up_to * l.hidden];
            for (ki, k) in f.kinds.iter().enumerate() {
                for (theirs, given) in [&l.counted_own, &l.counted_theirs].into_iter().enumerate() {
                    let Some(rows) = given.get(&k.letter) else { continue };
                    if rows.iter().any(|row| row.len() != l.hidden) {
                        return Err("learned: a row of how many of a kind is not the hidden layer's size".into());
                    }
                    for n in 0..up_to {
                        let Some(row) = rows.get(n.min(rows.len().saturating_sub(1))) else { continue };
                        let at = ((ki * 2 + theirs) * up_to + n) * l.hidden;
                        kinds_counted[at..at + l.hidden].copy_from_slice(row);
                    }
                }
            }
        }
        let span = f.rows.max(f.columns) as usize;
        let mut around = Vec::new();
        if !l.around.is_empty() {
            around = vec![0f32; f.kinds.len() * 4 * span * l.hidden];
            for (ki, k) in f.kinds.iter().enumerate() {
                let Some(rows) = l.around.get(&k.letter) else { continue };
                if rows.len() != 4 * span {
                    return Err(format!("learned: {} has {} rows around the royal pieces, the board {}",
                                       k.letter, rows.len(), 4 * span));
                }
                for (n, row) in rows.iter().enumerate() {
                    if row.len() != l.hidden {
                        return Err("learned: a row around the royal pieces is not the hidden layer's size".into());
                    }
                    let at = (ki * 4 * span + n) * l.hidden;
                    around[at..at + l.hidden].copy_from_slice(row);
                }
            }
        }
        Ok(Learned { hidden: l.hidden, first: in_weight_units(&first), first_bias: in_weight_units(&l.first_bias),
                     out: l.out.clone(), out_bias: l.out_bias, across: l.across.clone(),
                     count: in_weight_units(&count), around: in_weight_units(&around),
                     by_pieces_alone: l.by_pieces_alone, second, upper: l.upper.iter().flatten().copied().collect(),
                     upper_bias: l.upper_bias.iter().map(|b| b * WEIGHT_UNIT).collect(),
                     sides: if second > 0 { l.upper.len() / l.hidden } else if l.across.is_empty() { 1 } else { 2 },
                     zone_of: l.zones.clone(), block, kinds_counted: in_weight_units(&kinds_counted),
                     counted_up_to: up_to })
    }
}

/// Positions back along a line her search will bring a kept learned layer forward over, move by move, before working
/// the position's out afresh instead. Each position brought forward over is kept, and every line through it after
/// uses it: judgements are kept by position, so one asked for again is not worked out again, and most positions near
/// the root are not. With the limit at eight, measured 2 December 2026, a layer 256 wide was nearly always worked out
/// afresh from both sides' views, and searched no faster than adding every piece afresh from one.
const BROUGHT_FORWARD_AT_MOST: usize = 128;

/// What one move changed of the pieces standing, for bringing a kept learned layer forward over it: each square, the
/// piece that left it (-1) or came to it (1).
#[derive(Clone, Copy)]
struct Changed {
    /// Whether the learned layer of the position this move made has been worked out, from each side's view.
    worked_out: [bool; 2],
    /// The zone each side sees the position this move made from, where the learned layer reads zones.
    zone: [u8; 2],
    n: u8,
    squares: [u16; 16],
    pieces: [u8; 16],
    signs: [i8; 16],
    /// How the pieces stand once the move is made.
    stands: Stands,
}

/// What each piece standing adds by itself, summed, so that a move changes it by the few pieces it moved and the whole
/// board is not walked again for every position judged.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Stands {
    /// Per side, what its pieces are worth where they stand, and what their squares add as the board empties.
    worth: [i32; 2],
    late: [i32; 2],
    /// The arrangement of the commonest kind's pieces, as a key.
    arranged: u64,
    /// Per side, the arrangement of its pieces of every other kind, as a key.
    others: [u64; 2],
}

impl Stands {
    fn nothing() -> Stands {
        Stands { worth: [0; 2], late: [0; 2], arranged: 0, others: [0; 2] }
    }

    /// A piece that came to ``sq`` (``sign`` 1) or left it (-1), ``commonest`` the kind with most pieces on the board.
    fn changed(&mut self, g: &Game, commonest: usize, sq: usize, piece: u8, sign: i32) {
        let (kind, side) = (kind_of(piece), side_of(piece));
        let k = &g.kinds[kind];
        self.worth[side] += sign * (k.worth + k.squares[side][sq]);
        if g.any_emptying {
            self.late[side] += sign * k.emptying[side][sq];
        }
        if kind == commonest {
            self.arranged ^= g.zob_piece[piece as usize * g.size + sq];
        } else {
            self.others[side] ^= g.zob_piece[piece as usize * g.size + sq];
        }
    }
}

impl Changed {
    fn none() -> Changed {
        Changed { worked_out: [false; 2], zone: [0; 2], n: 0, squares: [0; 16], pieces: [0; 16], signs: [0; 16],
                  stands: Stands::nothing() }
    }

    fn add(&mut self, g: &Game, commonest: usize, sq: usize, piece: u8, sign: i8) {
        self.stands.changed(g, commonest, sq, piece, sign as i32);
        let n = self.n as usize;
        self.squares[n] = sq as u16;
        self.pieces[n] = piece;
        self.signs[n] = sign;
        self.n += 1;
    }
}

/// What one view's hidden layer adds before the output's bias, in thousandths. Eight sums side by side and no branch, so
/// that the compiler does them at once, and one division by the unit at the end (``learned_out``): a branch and a
/// division for each unit cost more, measured 2 December 2026, than bringing the hidden layer forward.
fn weighed(out: &[f32], h: &[i32]) -> f32 {
    let mut sums = [0f32; 8];
    let whole = out.len() / 8 * 8;
    for (hs, ws) in h[..whole].chunks_exact(8).zip(out[..whole].chunks_exact(8)) {
        for k in 0..8 {
            sums[k] += ws[k] * hs[k].max(0) as f32;
        }
    }
    let mut sum: f32 = sums.iter().sum();
    for j in whole..out.len() {
        sum += out[j] * h[j].max(0) as f32;
    }
    sum
}

/// The same with another row added to the layer as it is read (``Learned::count``), and no copy made of either.
fn weighed_with(out: &[f32], h: &[i32], more: &[i32]) -> f32 {
    let mut sums = [0f32; 8];
    let whole = out.len() / 8 * 8;
    for ((hs, ms), ws) in h[..whole].chunks_exact(8).zip(more[..whole].chunks_exact(8)).zip(out[..whole].chunks_exact(8)) {
        for k in 0..8 {
            sums[k] += ws[k] * (hs[k] + ms[k]).max(0) as f32;
        }
    }
    let mut sum: f32 = sums.iter().sum();
    for j in whole..out.len() {
        sum += out[j] * (h[j] + more[j]).max(0) as f32;
    }
    sum
}

/// What the second hidden layer's units come to, weighed by the output: from the first layer's units as each side sees the
/// position, the mover's first, each with ``more`` added where it is given. In thousandths, as ``weighed``'s sums are.
/// Its usual sizes are read with a size known when compiled, so that each unit's row is added in a few wide steps.
fn weighed_above(l: &Learned, sides: [&[i32]; 2], more: Option<&[i32]>) -> f32 {
    match l.second {
        8 => weighed_above_by::<8>(l, sides, more),
        16 => weighed_above_by::<16>(l, sides, more),
        32 => weighed_above_by::<32>(l, sides, more),
        64 => weighed_above_by::<64>(l, sides, more),
        _ => {
            let k2 = l.second;
            let mut units = [0f32; SECOND_AT_MOST];
            let units = &mut units[..k2];
            units.copy_from_slice(&l.upper_bias);
            for (side, h) in sides.iter().take(l.sides).enumerate() {
                for j in 0..l.hidden {
                    let x = (h[j] + more.map_or(0, |m| m[j])).max(0) as f32;
                    let at = (side * l.hidden + j) * k2;
                    for (u, w) in units.iter_mut().zip(&l.upper[at..at + k2]) {
                        *u += x * w;
                    }
                }
            }
            units.iter().zip(&l.out).map(|(u, o)| u.max(0.0) * o).sum()
        }
    }
}

/// ``weighed_above`` for a second layer of ``K`` units. Every unit of the first is added, a unit cut at nought adding
/// nothing: a branch on each, half of them taken, cost more than the adding it saved.
fn weighed_above_by<const K: usize>(l: &Learned, sides: [&[i32]; 2], more: Option<&[i32]>) -> f32 {
    let mut units = [0f32; K];
    units.copy_from_slice(&l.upper_bias[..K]);
    for (side, h) in sides.iter().take(l.sides).enumerate() {
        let rows = &l.upper[side * l.hidden * K..(side + 1) * l.hidden * K];
        let mut add = |j: usize, x: i32| {
            let x = x.max(0) as f32;
            let row: &[f32; K] = rows[j * K..(j + 1) * K].try_into().unwrap();
            for k in 0..K {
                units[k] += x * row[k];
            }
        };
        match more {
            Some(m) => (0..l.hidden).for_each(|j| add(j, h[j] + m[j])),
            None => (0..l.hidden).for_each(|j| add(j, h[j])),
        }
    }
    let mut sum = 0f32;
    for k in 0..K {
        sum += units[k].max(0.0) * l.out[k];
    }
    sum
}

fn learned_out(l: &Learned, sum: f32) -> i32 {
    (l.out_bias + sum / WEIGHT_UNIT).round() as i32
}

/// The row of weights of a piece ``c`` on ``sq`` as side ``p`` sees it, from ``zone``.
fn row_of<'l>(g: &Game, l: &'l Learned, p: usize, sq: usize, c: u8, zone: usize) -> &'l [i32] {
    let squares = (g.rows * g.cols) as usize;
    let (r, col) = g.rc(sq);
    let rel = (side_of(c) != p) as usize;
    let row = if p == 0 { r } else { g.rows - 1 - r };
    let at = (zone * l.block + (kind_of(c) * 2 + rel) * squares + (row * g.cols + col) as usize) * l.hidden;
    &l.first[at..at + l.hidden]
}

#[derive(Clone)]
struct Step {
    deltas: [Vec<i32>; 2],
    /// Per side, each offset's one square along its line, and how many such squares the offset is.
    units: [Vec<i32>; 2],
    lengths: Vec<i32>,
    rides: i32,
    may: u8, // 0 either, 1 only moves, 2 only takes, 3 takes over: beyond one piece of the other side, which it takes,
    // 4 swaps: onto a square of its own side's piece, which goes to the square it left
    only_unmoved: bool,
    leaves_passable: bool,
    takes_in_passing: bool,
    sure: bool,
}

#[derive(Clone)]
struct Kind {
    letter: String,
    steps: Vec<Step>,
    royal: bool,
    becomes: Vec<u8>,
    cannot_go_back: bool,
    crosses_with: Option<u8>,
    /// Having taken over, it takes over again from where it landed while it can, in the same move.
    takes_again: bool,
    /// It has a step that takes over.
    takes_over: bool,
    /// Every way it goes is forward, and it becomes another kind: how far it has come, and what stands ahead of it,
    /// matter long before it gets there.
    runner: bool,
    /// A piece of it on its side's far row has won the game for its side.
    wins_arriving: bool,
    /// Two of its ways can reach the same square, so a move found twice must be listed once.
    overlapping: bool,
    /// Per side, where it only goes along lines, taking the first piece of the other side in its way, and no rule asks
    /// anything more of it: each line's step and how many of them it goes, in the order its steps are listed. Listing
    /// its moves is then a walk out along each line and nothing else to ask.
    goes_plainly: Option<[Vec<(i32, i32)>; 2]>,
    worth: i32,
    mobility: i32,
    squares: [Vec<i32>; 2],
    /// What each square adds as the board empties, per side, before it is weighed by how far it has.
    emptying: [Vec<i32>; 2],
    exposed: i32,
}

struct Game {
    rows: i32,
    cols: i32,
    border: i32,
    stride: i32,
    size: usize,
    kinds: Vec<Kind>,
    unmoved_home_rows: Vec<(usize, usize, i32)>,
    count_to_draw: i32,
    repeats_to_draw: i32,
    no_move_draws: bool,
    /// A side that can take must.
    takes_first: bool,
    /// Some kind wins by arriving on its far row: each position is asked whether the side that just moved has.
    arrival_wins: bool,
    tempo: i32,
    royal_pressed: i32,
    /// What lies beyond the horizon is worth, per quantity, in BEYOND's order; all zero where it is not judged.
    beyond: [f32; BEYOND],
    /// How many pieces stood at the start, and whether any kind's squares change as the board empties.
    start_count: i32,
    any_emptying: bool,
    /// The most one quiet move moved her judgement at the position a search began from, the turn's own worth left
    /// aside: the unit the search's margins are counted in. Zero where no quiet move moved it, and then there are no
    /// margins. Measured at each search's start, because how far a move moves her judgement is a property of the
    /// weights she judges by: 94 on her offline weights of 22 November 2026, 357 on her live ones, which count each
    /// square a piece reaches nearly half a pawn.
    margin: AtomicI32,
    learned: Option<Arc<Learned>>,
    habits: Habits,
    zob_piece: Vec<u64>,
    zob_unmoved: Vec<u64>,
    zob_passable: Vec<u64>,
    zob_turn: u64,
    /// The moves a piece of a kind that goes plainly can make and make back, kept by what they change in a position's
    /// key (`MadeBack`).
    made_back: HashMap<u64, Vec<MadeBack>>,
    on_board: Vec<usize>,
    /// Each square's place among the board's own squares, NONE off the board.
    place: Vec<u16>,
    /// Per side, the lines its pieces take along, each walked once whatever kinds share it.
    rays: [Vec<Ray>; 2],
    /// The kinds that take over: asked about apart from the lines.
    taking_over: Vec<usize>,
    /// Per side, by how far one square lies from another (offset by the board's size), which of the side's lines
    /// from the first pass over the second: after a move, only those lines through a square it changed need asking
    /// about. Empty where the side has more lines than one mask holds.
    through: [Vec<u128>; 2],
    /// Endings worked out to the end, where a search is given them (`hold_endings`), and the most pieces any has.
    endings: Option<Arc<Vec<EndingHeld>>>,
    endings_most: usize,
    /// Each kind's ways as whole boards of bits, where the board and kinds allow (``Lines``).
    lines: Option<Arc<Lines>>,
}

/// One ending worked out to the end (core/agency/what_a_small_ending_comes_to.py): its pieces by side and kind in the
/// order its situations are named by, and for each situation what it comes to for the first side, above nought won in
/// that many plies less one, below nought lost so, nought neither.
#[derive(Clone)]
struct EndingHeld {
    pieces: Vec<(usize, usize)>,
    squares: usize,
    values: EndingStorage,
    compact_index: Option<Arc<CompactEndingIndex>>,
}

#[derive(Clone)]
enum EndingStorage {
    Memory(Arc<Vec<i16>>),
    Disk(Arc<ending_pages::EndingPages>),
}

impl EndingHeld {
    fn value_at(&self, address: usize) -> Option<i16> {
        match &self.values {
            EndingStorage::Memory(values) => lookup_ending_value(values, self.compact_index.as_deref(), address),
            EndingStorage::Disk(file) => lookup_paged_value(file, self.compact_index.as_deref(), address),
        }
    }
}

fn lookup_ending_value(values: &[i16], layout: Option<&CompactEndingIndex>, address: usize) -> Option<i16> {
    if let Some(index) = layout {
        let value = i16::from_le(*values.get(index.locate(address)?)?);
        (value != NEVER_LISTED).then(|| if address % 2 == 1 { -value } else { value })
    } else {
        values.get(address).copied().map(i16::from_le)
    }
}

fn lookup_paged_value(
    values: &ending_pages::EndingPages, layout: Option<&CompactEndingIndex>, address: usize,
) -> Option<i16> {
    if let Some(index) = layout {
        let value = values.get(index.locate(address)?)?;
        (value != NEVER_LISTED).then(|| if address % 2 == 1 { -value } else { value })
    } else {
        values.get(address)
    }
}

static ENDINGS: OnceLock<Mutex<HashMap<String, Arc<Vec<EndingHeld>>>>> = OnceLock::new();

/// One line a side's pieces take along, looked at from the square taken. Every kind that takes along the same line
/// shares one walk outward from the square, which stops at the first piece: whether that piece takes there is then a
/// lookup of how far its kind takes along the line. Asking whether a square is attacked walks each line once, not once
/// for each kind that has it.
struct Ray {
    d: i32,
    /// The farthest any kind takes along it, i32::MAX for no limit.
    farthest: i32,
    /// Per kind, the farthest it takes along the line (0 not at all): by its sure steps, by any step, by its sure
    /// steps a piece may take only unmoved, and by any such step.
    reach: Vec<[i32; 4]>,
}

impl Ray {
    fn lines(kinds: &[Kind], side: usize) -> Vec<Ray> {
        let mut rays: Vec<Ray> = Vec::new();
        for (ki, k) in kinds.iter().enumerate() {
            for s in &k.steps {
                if s.may != 0 && s.may != 2 {
                    continue;
                }
                let far = if s.rides == 0 { i32::MAX } else { s.rides };
                for &d in &s.deltas[side] {
                    let at = match rays.iter().position(|r| r.d == d) {
                        Some(i) => i,
                        None => {
                            rays.push(Ray { d, farthest: 0, reach: vec![[0; 4]; kinds.len()] });
                            rays.len() - 1
                        }
                    };
                    let ray = &mut rays[at];
                    ray.farthest = ray.farthest.max(far);
                    let base = if s.only_unmoved { 2 } else { 0 };
                    let r = &mut ray.reach[ki];
                    r[base + 1] = r[base + 1].max(far);
                    if s.sure {
                        r[base] = r[base].max(far);
                    }
                }
            }
        }
        rays
    }

    fn through(rays: &[Ray], size: usize, span: i32) -> Vec<u128> {
        if rays.len() > 128 {
            return Vec::new();
        }
        let mut table = vec![0u128; 2 * size + 1];
        for (i, ray) in rays.iter().enumerate() {
            for n in 1..=ray.farthest.min(span) {
                let apart = n as i64 * ray.d as i64;
                if apart.unsigned_abs() as usize > size {
                    break;
                }
                table[(apart + size as i64) as usize] |= 1u128 << i;
            }
        }
        table
    }
}

/// A move a piece can make and then make back, by the same kind of step the other way: the piece, its two squares
/// (the lesser first), the step from the lesser to the greater and how many of them.
#[derive(Clone, Copy)]
struct MadeBack {
    piece: u8,
    a: u16,
    b: u16,
    d: i32,
    n: i32,
}

/// Every move a piece of a kind that goes plainly, and can go back, can make and make back on an empty board, kept by
/// what it changes in a position's key: the two squares' marks for that piece, the same whichever way it goes.
fn moves_made_back(kinds: &[Kind], zob_piece: &[u64], on_board: &[usize], size: usize) -> HashMap<u64, Vec<MadeBack>> {
    let mut on = vec![false; size];
    for &sq in on_board {
        on[sq] = true;
    }
    let mut table: HashMap<u64, Vec<MadeBack>> = HashMap::new();
    for (kind, k) in kinds.iter().enumerate() {
        let Some(lines) = &k.goes_plainly else { continue };
        if k.cannot_go_back {
            continue;
        }
        for side in 0..2 {
            let piece = code(kind, side);
            for &(d, far) in &lines[side] {
                for &a in on_board {
                    let (mut t, mut n) = (a as i64 + d as i64, 1);
                    while t >= 0 && (t as usize) < size && on[t as usize] && n <= far {
                        let b = t as usize;
                        if a < b && lines[side].iter().any(|&(e, back)| e == -d && back >= n) {
                            let key = zob_piece[piece as usize * size + a] ^ zob_piece[piece as usize * size + b];
                            table.entry(key).or_default().push(MadeBack { piece, a: a as u16, b: b as u16, d, n });
                        }
                        n += 1;
                        t += d as i64;
                    }
                }
            }
        }
    }
    table
}

fn code(kind: usize, side: usize) -> u8 {
    (1 + kind * 2 + side) as u8
}
fn kind_of(c: u8) -> usize {
    ((c - 1) / 2) as usize
}
fn side_of(c: u8) -> usize {
    ((c - 1) % 2) as usize
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

impl Game {
    fn new(f: &FamilyD, w: &WeightsD) -> Result<Game, String> {
        let mut border = 1;
        for k in &f.kinds {
            for s in &k.steps {
                for (a, b) in &s.offsets {
                    if (*a, *b) == (0, 0) {
                        return Err("a movement offset must change coordinates".into());
                    }
                    border = border.max(a.abs()).max(b.abs());
                }
            }
        }
        let stride = f.columns + 2 * border;
        let size = ((f.rows + 2 * border) * stride) as usize;
        let letters: Vec<String> = f.kinds.iter().map(|k| k.letter.clone()).collect();
        let index_of = |l: &str| letters.iter().position(|x| x == l);
        let mut kinds = Vec::new();
        for k in &f.kinds {
            let mut steps = Vec::new();
            for s in &k.steps {
                let mut deltas: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
                let mut units: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
                let mut lengths = Vec::new();
                for (fw, rt) in &s.offsets {
                    let mut a = fw.abs();
                    let mut b = rt.abs();
                    while b != 0 {
                        let t = a % b;
                        a = b;
                        b = t;
                    }
                    lengths.push(a.max(1));
                }
                for side in 0..2 {
                    let ahead = if side == 0 { 1 } else { -1 };
                    for (i, (fw, rt)) in s.offsets.iter().enumerate() {
                        deltas[side].push(fw * ahead * stride + rt * ahead);
                        units[side].push((fw / lengths[i]) * ahead * stride + (rt / lengths[i]) * ahead);
                    }
                }
                let may = match s.may.as_str() {
                    "moves" => 1,
                    "takes" => 2,
                    "takes over" => 3,
                    "swaps" => 4,
                    _ => 0,
                };
                steps.push(Step {
                    deltas,
                    units,
                    lengths,
                    rides: s.rides,
                    may,
                    only_unmoved: s.only_unmoved,
                    leaves_passable: s.leaves_passable,
                    takes_in_passing: s.takes_in_passing,
                    sure: s.sure,
                });
            }
            let mut becomes = Vec::new();
            for b in &k.becomes {
                becomes.push(index_of(b).ok_or(format!("unknown kind {b}"))? as u8);
            }
            let crosses_with = if k.crosses_with.is_empty() {
                None
            } else {
                Some(index_of(&k.crosses_with).ok_or("unknown partner")? as u8)
            };
            let worth = (w.worth.get(&k.letter).copied().unwrap_or(0.0)).round() as i32;
            let mobility = (w.mobility.get(&k.letter).copied().unwrap_or(0.0)).round() as i32;
            let exposed = (w.exposed.get(&k.letter).copied().unwrap_or(0.0)).round() as i32;
            let mut emptying: [Vec<i32>; 2] = [vec![0; size], vec![0; size]];
            if let Some(table) = w.emptying.get(&k.letter) {
                for r in 0..f.rows {
                    for c in 0..f.columns {
                        let v = table.get(r as usize).and_then(|row| row.get(c as usize)).copied().unwrap_or(0.0)
                            .round() as i32;
                        emptying[0][((r + border) * stride + c + border) as usize] = v;
                        emptying[1][((f.rows - 1 - r + border) * stride + c + border) as usize] = v;
                    }
                }
            }
            let mut squares: [Vec<i32>; 2] = [vec![0; size], vec![0; size]];
            if let Some(table) = w.squares.get(&k.letter) {
                for r in 0..f.rows {
                    for c in 0..f.columns {
                        let v = table
                            .get(r as usize)
                            .and_then(|row| row.get(c as usize))
                            .copied()
                            .unwrap_or(0.0)
                            .round() as i32;
                        let sq0 = ((r + border) * stride + c + border) as usize;
                        let sq1 = ((f.rows - 1 - r + border) * stride + c + border) as usize;
                        squares[0][sq0] = v;
                        squares[1][sq1] = v;
                    }
                }
            }
            let takes_over = steps.iter().any(|s| s.may == 3);
            let overlapping = {
                let span = f.rows.max(f.columns);
                let mut reached = std::collections::HashSet::new();
                let mut twice = false;
                for s in steps.iter().filter(|s| s.may != 3) {
                    for &d in &s.deltas[0] {
                        let most = if s.rides == 0 { span } else { s.rides.min(span) };
                        for n in 1..=most {
                            twice |= !reached.insert(n as i64 * d as i64);
                        }
                    }
                }
                twice
            };
            let runner = !becomes.is_empty() && !k.steps.is_empty()
                && k.steps.iter().all(|s| s.offsets.iter().all(|(fw, _rt)| *fw > 0));
            let asks_nothing = |s: &Step| s.may == 0 && s.sure && !s.only_unmoved && !s.takes_in_passing;
            let goes_plainly = (becomes.is_empty() && !overlapping && steps.iter().all(asks_nothing)).then(|| {
                [0, 1].map(|side: usize| {
                    let far = |s: &Step| if s.rides == 0 { i32::MAX } else { s.rides };
                    steps.iter().flat_map(|s| s.deltas[side].iter().map(move |&d| (d, far(s)))).collect()
                })
            });
            kinds.push(Kind {
                letter: k.letter.clone(),
                steps,
                goes_plainly,
                royal: k.royal,
                becomes,
                cannot_go_back: k.cannot_go_back,
                crosses_with,
                takes_again: k.takes_again,
                takes_over,
                runner,
                wins_arriving: k.wins_arriving,
                overlapping,
                worth,
                mobility,
                squares,
                emptying,
                exposed,
            });
        }
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let codes = 1 + kinds.len() * 2;
        let zob_piece: Vec<u64> = (0..codes * size).map(|_| rng.next()).collect();
        let zob_unmoved = (0..size).map(|_| rng.next()).collect();
        let zob_passable = (0..size).map(|_| rng.next()).collect();
        let zob_turn = rng.next();
        let mut on_board = Vec::new();
        for r in 0..f.rows {
            for c in 0..f.columns {
                on_board.push(((r + border) * stride + c + border) as usize);
            }
        }
        let learned = w.learned.as_ref().map(|l| layer_read(f, l)).transpose()?;
        let made_back = moves_made_back(&kinds, &zob_piece, &on_board, size);
        let rays = [Ray::lines(&kinds, 0), Ray::lines(&kinds, 1)];
        let span = f.rows.max(f.columns);
        let through = [Ray::through(&rays[0], size, span), Ray::through(&rays[1], size, span)];
        Ok(Game {
            rows: f.rows,
            cols: f.columns,
            border,
            stride,
            size,
            unmoved_home_rows: f.unmoved_home_rows.iter().filter_map(|(side, letter, row)| {
                f.kinds.iter().position(|kind| &kind.letter == letter).map(|kind| (*side, kind, *row))
            }).collect(),
            count_to_draw: f.count_to_draw,
            repeats_to_draw: f.repeats_to_draw,
            no_move_draws: f.no_move_unattacked == "draw",
            takes_first: f.takes_first,
            arrival_wins: f.kinds.iter().any(|k| k.wins_arriving),
            tempo: w.tempo.round() as i32,
            royal_pressed: w.royal_pressed.round() as i32,
            start_count: f.start_count,
            any_emptying: f.start_count > 0 && w.emptying.values().any(|t| t.iter().flatten().any(|v| *v != 0.0)),
            beyond: {
                let mut beyond = [0f32; BEYOND];
                for (i, v) in w.beyond.iter().take(BEYOND).enumerate() {
                    beyond[i] = *v as f32;
                }
                beyond
            },
            margin: AtomicI32::new(0),
            learned,
            habits: w.habits,
            zob_piece,
            zob_unmoved,
            zob_passable,
            zob_turn,
            made_back,
            place: {
                let mut place = vec![NONE; size];
                for (i, &sq) in on_board.iter().enumerate() {
                    place[sq] = i as u16;
                }
                place
            },
            on_board,
            through,
            rays,
            taking_over: kinds.iter().enumerate().filter(|(_, k)| k.takes_over).map(|(i, _)| i).collect(),
            endings: None,
            endings_most: 0,
            lines: Lines::held(f, &kinds),
            kinds,
        })
    }
    fn is_royal(&self, c: u8) -> bool {
        c != EMPTY && c != OFF && self.kinds[kind_of(c)].royal
    }
    fn sq(&self, r: i32, c: i32) -> usize {
        ((r + self.border) * self.stride + c + self.border) as usize
    }
    fn rc(&self, sq: usize) -> (i32, i32) {
        let sq = sq as i32;
        (sq / self.stride - self.border, sq % self.stride - self.border)
    }
    fn row(&self, sq: usize) -> i32 {
        sq as i32 / self.stride - self.border
    }
    fn far_row(&self, side: usize) -> i32 {
        if side == 0 {
            self.rows - 1
        } else {
            0
        }
    }
}

/// The most pieces one move may take after its first, by taking over again: a move that would take more is not made.
const MORE: usize = 11;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Move {
    from: u16,
    to: u16,
    becomes: u8, // 0 none, else kind + 1
    taken_at: u16,
    partner_from: u16,
    partner_to: u16,
    /// The pieces a move that took again took after ``taken_at``, in order of square, so one set taken is one move.
    more: [u16; MORE],
    n_more: u8,
}

impl Move {
    fn null() -> Move {
        Move { from: NONE, to: NONE, becomes: 0, taken_at: NONE, partner_from: NONE, partner_to: NONE,
               more: [NONE; MORE], n_more: 0 }
    }
}

struct Undo {
    m: Move,
    moved: u8,
    captured: u8,
    captured_more: [u8; MORE],
    unmoved_cleared: [u16; 4 + MORE],
    passable: Option<(u16, u16)>,
    count: i32,
    hash: u64,
    /// The move moved, took or made a royal piece: the royal squares are found again when it is taken back.
    royal: bool,
}

/// Each kind's ways as whole boards of bits, for a board of at most 64 squares where no kind takes over: a square's bit
/// is its place among the board's squares, row by row. A way's line from a square holds the squares it would pass
/// over on an empty board, as far as it rides; the first piece on it is the lowest bit where the line climbs through
/// the places and the highest where it falls, and what lies past that piece is cut off with the whole line beyond it.
/// What the reach walk finds this way is what walking the squares one at a time finds.
struct Lines {
    /// Per kind, per side: each way as (the step it belongs to, its line).
    ways: Vec<[Vec<(u16, u16)>; 2]>,
    /// Per line and square: the squares the line passes over from there, as far as its step rides.
    ahead: Vec<u64>,
    /// Per line: whether its places climb, and its direction's index into ``past``.
    rising: Vec<bool>,
    direction: Vec<u16>,
    /// Per direction and square: every square past it that way, to the board's edge.
    past: Vec<u64>,
    /// Per side, the squares of its far row.
    far: [u64; 2],
    /// Per line: the line the other way, as far.
    back: Vec<u16>,
    /// Per side: each line some kind of the side takes along, with how each kind may take along it (``TAKES_*``), but
    /// for the ways ``leaps`` holds.
    takers: [Vec<(u16, Vec<u8>)>; 2],
    /// Per side, for each kind of it that takes along a line one square long: the kind's code, and per square the
    /// squares it could take there from by such lines, by its sure ways and by its unsure ones. Such a line cannot be
    /// blocked, so a kind's are asked about at once.
    leaps: [Vec<(u8, Vec<u64>, Vec<u64>)>; 2],
}

/// How a kind may take along a line: by a sure step, by an unsure one, and by either kind of step a piece may take only
/// while it has not moved.
const TAKES_SURE: u8 = 1;
const TAKES_UNSURE: u8 = 2;
const TAKES_SURE_UNMOVED: u8 = 4;
const TAKES_UNSURE_UNMOVED: u8 = 8;

struct HeldLines {
    rows: i32,
    columns: i32,
    steps: Vec<Vec<StepD>>,
    lines: Arc<Lines>,
}

static GEOMETRIC_LINES: OnceLock<Mutex<Option<HeldLines>>> = OnceLock::new();

impl Lines {
    fn held(family: &FamilyD, kinds: &[Kind]) -> Option<Arc<Lines>> {
        if i64::from(family.rows) * i64::from(family.columns) > 64 || kinds.iter().any(|kind| kind.takes_over) {
            return None;
        }
        let cache = GEOMETRIC_LINES.get_or_init(|| Mutex::new(None));
        if let Ok(held) = cache.lock() {
            if let Some(previous) = held.as_ref() {
                if previous.rows == family.rows && previous.columns == family.columns
                    && previous.steps.len() == family.kinds.len()
                    && previous.steps.iter().zip(&family.kinds).all(|(steps, kind)| steps == &kind.steps)
                {
                    return Some(Arc::clone(&previous.lines));
                }
            }
        }
        let lines = Arc::new(Self::of(family, kinds));
        if let Ok(mut held) = cache.lock() {
            *held = Some(HeldLines {
                rows: family.rows,
                columns: family.columns,
                steps: family.kinds.iter().map(|kind| kind.steps.clone()).collect(),
                lines: Arc::clone(&lines),
            });
        }
        Some(lines)
    }

    fn of(family: &FamilyD, kinds: &[Kind]) -> Lines {
        let (rows, cols) = (family.rows, family.columns);
        let walk = |r0: i32, c0: i32, dr: i32, dc: i32, rides: i32| -> u64 {
            let (mut r, mut c, mut k, mut bits) = (r0 + dr, c0 + dc, 1, 0u64);
            while r >= 0 && r < rows && c >= 0 && c < cols && (rides == 0 || k <= rides) {
                bits |= 1u64 << (r * cols + c);
                r += dr;
                c += dc;
                k += 1;
            }
            bits
        };
        let mut lines: Vec<(i32, i32, i32)> = Vec::new();
        let mut directions: Vec<(i32, i32)> = Vec::new();
        let mut ways = Vec::new();
        for kind in &family.kinds {
            let mut per_side: [Vec<(u16, u16)>; 2] = [Vec::new(), Vec::new()];
            for (si, step) in kind.steps.iter().enumerate() {
                for side in 0..2 {
                    let ahead = if side == 0 { 1 } else { -1 };
                    for &(fw, rt) in &step.offsets {
                        let key = (fw * ahead, rt * ahead, step.rides);
                        let at = lines.iter().position(|l| *l == key).unwrap_or_else(|| {
                            lines.push(key);
                            lines.len() - 1
                        });
                        if !directions.contains(&(key.0, key.1)) {
                            directions.push((key.0, key.1));
                        }
                        per_side[side].push((si as u16, at as u16));
                    }
                }
            }
            ways.push(per_side);
        }
        // Each line the other way, as far: what can take along a line onto a square stands first along it backwards.
        let mut back = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            let (dr, dc, rides) = lines[i];
            let key = (-dr, -dc, rides);
            let at = lines.iter().position(|l| *l == key).unwrap_or_else(|| {
                lines.push(key);
                lines.len() - 1
            });
            if !directions.contains(&(key.0, key.1)) {
                directions.push((key.0, key.1));
            }
            back.push(at as u16);
            i += 1;
        }
        let mut takers: [Vec<(u16, Vec<u8>)>; 2] = [Vec::new(), Vec::new()];
        for (ki, per_side) in ways.iter().enumerate() {
            for side in 0..2 {
                for &(si, line) in &per_side[side] {
                    let st = &kinds[ki].steps[si as usize];
                    if st.may != 0 && st.may != 2 {
                        continue;
                    }
                    let how = match (st.only_unmoved, st.sure) {
                        (false, true) => TAKES_SURE,
                        (false, false) => TAKES_UNSURE,
                        (true, true) => TAKES_SURE_UNMOVED,
                        (true, false) => TAKES_UNSURE_UNMOVED,
                    };
                    let at = takers[side].iter().position(|(l, _)| *l == line).unwrap_or_else(|| {
                        takers[side].push((line, vec![0u8; kinds.len()]));
                        takers[side].len() - 1
                    });
                    takers[side][at].1[ki] |= how;
                }
            }
        }
        let mut ahead = vec![0u64; lines.len() * 64];
        let mut past = vec![0u64; directions.len() * 64];
        for r in 0..rows {
            for c in 0..cols {
                let bit = (r * cols + c) as usize;
                for (i, &(dr, dc, rides)) in lines.iter().enumerate() {
                    ahead[i * 64 + bit] = walk(r, c, dr, dc, rides);
                }
                for (i, &(dr, dc)) in directions.iter().enumerate() {
                    past[i * 64 + bit] = walk(r, c, dr, dc, 0);
                }
            }
        }
        let mut leaps: [Vec<(u8, Vec<u64>, Vec<u64>)>; 2] = [Vec::new(), Vec::new()];
        for side in 0..2 {
            for (line, how) in takers[side].iter_mut() {
                let l = *line as usize;
                if lines[l].2 != 1 {
                    continue;
                }
                let from_back = back[l] as usize;
                for (ki, m) in how.iter_mut().enumerate() {
                    if *m & (TAKES_SURE | TAKES_UNSURE) == 0 {
                        continue;
                    }
                    let c = code(ki, side);
                    let at = leaps[side].iter().position(|(k, _, _)| *k == c).unwrap_or_else(|| {
                        leaps[side].push((c, vec![0u64; 64], vec![0u64; 64]));
                        leaps[side].len() - 1
                    });
                    for sq in 0..64 {
                        let from = ahead[from_back * 64 + sq];
                        if *m & TAKES_SURE != 0 {
                            leaps[side][at].1[sq] |= from;
                        }
                        if *m & TAKES_UNSURE != 0 {
                            leaps[side][at].2[sq] |= from;
                        }
                    }
                    *m &= !(TAKES_SURE | TAKES_UNSURE);
                }
            }
            takers[side].retain(|(_, how)| how.iter().any(|&m| m != 0));
        }
        let row = |r: i32| (0..cols).fold(0u64, |bits, c| bits | 1u64 << (r * cols + c));
        Lines {
            ways,
            ahead,
            rising: lines.iter().map(|&(dr, dc, _)| dr * cols + dc > 0).collect(),
            direction: lines.iter().map(|&(dr, dc, _)| directions.iter().position(|d| *d == (dr, dc)).unwrap() as u16).collect(),
            past,
            far: [row(rows - 1), row(0)],
            back,
            takers,
            leaps,
        }
    }
}

/// What one walk of each side's reach finds, kept per thread so a position's judgement allocates nothing.
#[derive(Default)]
struct Reach {
    /// Per side and square, how many of the side's pieces could take there: its own pieces' squares included, which
    /// is what defends them.
    attacks: [Vec<u8>; 2],
    /// Per side and kind, the moves its pieces have.
    mobility: [Vec<i32>; 2],
    /// Squares one piece has already counted a move to, marked with that piece's stamp.
    seen: Vec<u32>,
    stamp: u32,
    /// Where the walk went by ``Lines``: per side, the squares it could take on, by their bits; ``attacks`` is then not
    /// counted, for whether a square is reached at all is all that is asked of it.
    hit: [u64; 2],
    by_lines: bool,
}

thread_local! {
    static REACH: std::cell::RefCell<Reach> = std::cell::RefCell::new(Reach::default());
}

impl Reach {
    /// Whether any piece of ``side`` could take on the board square ``sq``.
    #[inline(always)]
    fn reaches(&self, g: &Game, side: usize, sq: usize) -> bool {
        if self.by_lines {
            let at = g.place[sq];
            at != NONE && self.hit[side] >> at & 1 == 1
        } else {
            self.attacks[side][sq] > 0
        }
    }

    fn walked(&mut self, g: &Game, b: &Board) {
        self.by_lines = g.lines.is_some();
        for side in 0..2 {
            if !self.by_lines {
                self.attacks[side].clear();
                self.attacks[side].resize(g.size, 0);
            }
            self.mobility[side].clear();
            self.mobility[side].resize(g.kinds.len(), 0);
        }
        if self.seen.len() != g.size {
            self.seen = vec![0; g.size];
            self.stamp = 0;
        }
        if let Some(lines) = &g.lines {
            let occupied = b.occ;
            debug_assert_eq!(occupied, b.occupied_afresh(g), "each side's squares kept move by move and counted afresh");
            debug_assert_eq!(b.occ_code, b.occupied_by_code_afresh(g), "each kind's squares kept and counted afresh");
            for side in 0..2 {
                self.hit[side] = b.reach_by_lines(g, lines, side, occupied, &mut self.mobility[side]);
            }
            return;
        }
        for side in 0..2 {
            b.reach(g, side, &mut self.attacks[side], &mut self.mobility[side], &mut self.seen, &mut self.stamp);
        }
    }
}

#[derive(Clone)]
struct Board {
    cells: Vec<u8>,
    unmoved: Vec<bool>,
    turn: usize,
    passable: Option<(u16, u16)>,
    count: i32,
    hash: u64,
    history: Vec<u64>,
    /// The side that does not count on its own unsure ways (2: neither). Its first move may use one, for that move is
    /// checked in the world before it is made; its later moves, and its threats, may not. The other side's unsure ways
    /// all count: what is plausible for them is planned against.
    wary: usize,
    /// Set while the first moves of a search are being listed.
    at_root: bool,
    /// Per side, the squares of its royal pieces: changed in place by a move that moved, took or made one, and back
    /// again when it is taken back.
    royal: [Vec<u16>; 2],
    /// Moves the other side has been seen to make, by square, with the share of its moves each was.
    expected: Vec<(u16, u16, f64)>,
    /// How many pieces stand.
    standing: usize,
    /// While a search keeps it: what each move made since the search began changed of the pieces standing, the
    /// position the search began from first. A learned layer is worked out only for a position whose judgement is
    /// asked for, by bringing forward the nearest one before it along the line that was.
    line: Vec<Changed>,
    /// The learned layer of each position along ``line``, before its rectifier, from each side's own view, where it
    /// has been worked out.
    kept_layer: Vec<i32>,
    keeping: bool,
    /// Which kind had most pieces on the board where the keeping began (``Stands::arranged``).
    commonest: usize,
    /// How many of ``history`` were met before the position the look began from: a position met again after it is
    /// one either side could have gone round, and one met only before it is not.
    root: usize,
    /// Whose move the look began from: the side a position the other side could repeat is judged for.
    root_turn: usize,
    /// Per side, the squares its pieces stand on as bits of their places (``Game::place``), where the game's ways are
    /// kept as lines; kept move by move, and nought where they are not.
    occ: [u64; 2],
    /// The same per piece's code (``code``): where each kind of each side stands.
    occ_code: Vec<u64>,
    /// How many pieces of each code stand (``code``), kept move by move in every world: what a learned judgement that
    /// weighs how many of a kind each side has reads (``Learned::kinds_counted``).
    by_code: Vec<u8>,
}

/// How a position stands for having been met before on the way to it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Repeating {
    /// Not met before since the last move that cannot be undone, or met where nothing comes of it.
    No,
    /// Drawn: met again since the look began, or as often as the game's own rule draws it.
    Drawn,
    /// Met before the look began, fewer times than the rule draws: the other side could go round to it again.
    Could,
}

impl Board {
    /// From here, what each move changes is kept for bringing a learned layer forward, and the layer kept so far is
    /// let go: a search keeps it for the line it is on. How the pieces stand is kept with it, in her game's weights.
    fn keep_from_here(&mut self, g: &Game) {
        self.keeping = true;
        self.commonest = self.commonest_kind(g);
        self.line.clear();
        let zone = [self.zone(g, 0) as u8, self.zone(g, 1) as u8];
        self.line.push(Changed { stands: self.stands_afresh(g), zone, ..Changed::none() });
        self.root = self.history.len();
        self.root_turn = self.turn;
    }

    /// The kind with most pieces on the board.
    fn commonest_kind(&self, g: &Game) -> usize {
        let mut counts = vec![0usize; g.kinds.len()];
        for &sq in &g.on_board {
            if self.cells[sq] != EMPTY {
                counts[kind_of(self.cells[sq])] += 1;
            }
        }
        (0..counts.len()).max_by_key(|&k| counts[k]).unwrap_or(0)
    }

    /// How the pieces stand: as kept along the line, or, where none is kept, every piece added afresh.
    fn stands(&self, g: &Game) -> Stands {
        match self.line.last() {
            Some(at) if self.keeping => {
                debug_assert_eq!(at.stands, self.stands_afresh(g), "pieces' worth kept move by move and added afresh");
                at.stands
            }
            _ => self.stands_afresh(g),
        }
    }

    fn stands_afresh(&self, g: &Game) -> Stands {
        let mut stands = Stands::nothing();
        for &sq in &g.on_board {
            if self.cells[sq] != EMPTY {
                stands.changed(g, self.commonest, sq, self.cells[sq], 1);
            }
        }
        stands
    }

    /// Each side's squares as bits of their places, counted afresh; nought where the game's ways are not kept as lines.
    fn occupied_afresh(&self, g: &Game) -> [u64; 2] {
        let mut occ = [0u64; 2];
        if g.lines.is_some() {
            for (i, &sq) in g.on_board.iter().enumerate() {
                let c = self.cells[sq];
                if c != EMPTY {
                    occ[side_of(c)] |= 1u64 << i;
                }
            }
        }
        occ
    }

    /// Where each kind of each side stands, by the code of its pieces, counted afresh; none where the game's ways are not
    /// kept as lines.
    fn occupied_by_code_afresh(&self, g: &Game) -> Vec<u64> {
        if g.lines.is_none() {
            return Vec::new();
        }
        let mut occ = vec![0u64; 2 * g.kinds.len() + 1];
        for (i, &sq) in g.on_board.iter().enumerate() {
            let c = self.cells[sq];
            if c != EMPTY {
                occ[c as usize] |= 1u64 << i;
            }
        }
        occ
    }

    /// ``c`` put on ``sq``, each side's squares and each kind's kept with it.
    #[inline(always)]
    fn set_cell(&mut self, g: &Game, sq: usize, c: u8) {
        let was = self.cells[sq];
        if was != EMPTY && was != OFF {
            self.by_code[was as usize] -= 1;
        }
        if c != EMPTY && c != OFF {
            self.by_code[c as usize] += 1;
        }
        if g.lines.is_some() {
            let bit = 1u64 << g.place[sq];
            let was = self.cells[sq];
            if was != EMPTY {
                self.occ[side_of(was)] &= !bit;
                self.occ_code[was as usize] &= !bit;
            }
            if c != EMPTY {
                self.occ[side_of(c)] |= bit;
                self.occ_code[c as usize] |= bit;
            }
        }
        self.cells[sq] = c;
    }

    fn from(g: &Game, p: &PosD) -> Result<Board, String> {
        let mut cells = vec![OFF; g.size];
        for &sq in &g.on_board {
            cells[sq] = EMPTY;
        }
        for (r, c, side, letter) in &p.cells {
            let k = g.kinds.iter().position(|k| &k.letter == letter).ok_or(format!("unknown kind {letter}"))?;
            cells[g.sq(*r, *c)] = code(k, *side as usize);
        }
        let mut unmoved = vec![false; g.size];
        for (r, c) in &p.unmoved {
            unmoved[g.sq(*r, *c)] = true;
        }
        let passable = p.passable.map(|((a, b), (c, d))| (g.sq(a, b) as u16, g.sq(c, d) as u16));
        let wary = p.wary.map(|w| w as usize).filter(|w| *w < 2).unwrap_or(2);
        let mut b = Board { cells, unmoved, turn: p.turn as usize, passable, count: p.count, hash: 0, history: vec![],
                            wary, at_root: false, royal: [Vec::new(), Vec::new()],
                            expected: p.expected.iter()
                                .map(|&(a, b, c, d, w)| (g.sq(a, b) as u16, g.sq(c, d) as u16, w)).collect(),
                            standing: 0, line: Vec::new(), kept_layer: Vec::new(), keeping: false, commonest: 0, root: 0,
                            root_turn: p.turn as usize, occ: [0; 2], occ_code: Vec::new(),
                            by_code: vec![0; 1 + 2 * g.kinds.len()] };
        b.standing = g.on_board.iter().filter(|&&sq| b.cells[sq] != EMPTY).count();
        for &sq in &g.on_board {
            if b.cells[sq] != EMPTY {
                b.by_code[b.cells[sq] as usize] += 1;
            }
        }
        b.occ = b.occupied_afresh(g);
        b.occ_code = b.occupied_by_code_afresh(g);
        b.commonest = b.commonest_kind(g);
        b.hash = b.full_hash(g);
        b.find_royals(g);
        for h in &p.history {
            let earlier = Board::from(g, h)?;
            b.history.push(earlier.hash);
        }
        b.root = b.history.len();
        Ok(b)
    }

    fn full_hash(&self, g: &Game) -> u64 {
        let mut h = 0u64;
        for &sq in &g.on_board {
            let c = self.cells[sq];
            if c != EMPTY {
                h ^= g.zob_piece[c as usize * g.size + sq];
            }
            if self.unmoved[sq] && c != EMPTY {
                h ^= g.zob_unmoved[sq];
            }
        }
        if let Some((p, _)) = self.passable {
            h ^= g.zob_passable[p as usize];
        }
        if self.turn == 1 {
            h ^= g.zob_turn;
        }
        h
    }

    fn attacked(&self, g: &Game, sq: usize, by: usize) -> bool {
        if let Some(lines) = &g.lines {
            let found = self.attacked_by_lines(g, lines, sq, by);
            debug_assert_eq!(found, self.attacked_by_rays(g, sq, by), "attacked by lines and by walking the rays");
            return found;
        }
        self.attacked_by_rays(g, sq, by)
    }

    /// Whether a piece of ``by`` could take on ``sq``, read off the lines: along each line some kind of ``by`` takes
    /// along, the first piece standing backwards from ``sq`` as far as the line goes is the only one that could.
    fn attacked_by_lines(&self, g: &Game, lines: &Lines, sq: usize, by: usize) -> bool {
        self.attacked_by_lines_with_occupancy(g, lines, sq, by, self.occ[0] | self.occ[1])
    }

    fn attacked_by_lines_with_occupancy(&self, g: &Game, lines: &Lines, sq: usize, by: usize, all: u64) -> bool {
        let at = g.place[sq] as usize;
        let theirs = self.occ[by];
        let wary = by == self.wary;
        for (c, sure, unsure) in &lines.leaps[by] {
            let from = if wary { sure[at] } else { sure[at] | unsure[at] };
            if from & self.occ_code[*c as usize] != 0 {
                return true;
            }
        }
        let (now, unmoved) = if wary {
            (TAKES_SURE, TAKES_SURE_UNMOVED)
        } else {
            (TAKES_SURE | TAKES_UNSURE, TAKES_SURE_UNMOVED | TAKES_UNSURE_UNMOVED)
        };
        for (line, how) in &lines.takers[by] {
            let back = lines.back[*line as usize] as usize;
            let seen = lines.ahead[back * 64 + at] & all;
            if seen == 0 {
                continue;
            }
            let first = if lines.rising[back] { seen.trailing_zeros() } else { 63 - seen.leading_zeros() } as usize;
            if theirs >> first & 1 == 0 {
                continue;
            }
            let x = g.on_board[first];
            let m = how[kind_of(self.cells[x])];
            if m & now != 0 || (m & unmoved != 0 && self.unmoved[x]) {
                return true;
            }
        }
        false
    }

    fn attacked_by_rays(&self, g: &Game, sq: usize, by: usize) -> bool {
        for &ki in &g.taking_over {
            if self.taken_over(sq, by, &g.kinds[ki], code(ki, by)) {
                return true;
            }
        }
        let wary = by == self.wary;
        g.rays[by].iter().any(|ray| self.along(sq, by, ray, wary))
    }

    /// Whether the first piece out from ``sq`` along ``ray`` is one of ``by``'s that takes there along it.
    #[inline(always)]
    fn along(&self, sq: usize, by: usize, ray: &Ray, wary: bool) -> bool {
        let mut t = sq as i32 - ray.d;
        let mut n = 1;
        loop {
            let c = self.cells[t as usize];
            if c == OFF {
                return false;
            }
            if c != EMPTY {
                if side_of(c) != by {
                    return false;
                }
                let r = &ray.reach[kind_of(c)];
                let mut far = if wary { r[0] } else { r[1] };
                if self.unmoved[t as usize] {
                    far = far.max(if wary { r[2] } else { r[3] });
                }
                return n <= far;
            }
            if n >= ray.farthest {
                return false;
            }
            t -= ray.d;
            n += 1;
        }
    }

    /// Whether a royal piece of ``side`` stands attacked after ``m``, which moved no royal piece, where none did
    /// before it: only a line from the royal piece through a square the move changed can have opened.
    fn attacked_after(&self, g: &Game, side: usize, m: &Move, before: bool, moved_royal: bool) -> bool {
        let by = 1 - side;
        let through = &g.through[by];
        if before || moved_royal || through.is_empty() || !g.taking_over.is_empty() {
            return self.in_check(g, side);
        }
        let mut changed = [NONE; 5 + MORE];
        changed[..5].copy_from_slice(&[m.from, m.to, m.taken_at, m.partner_from, m.partner_to]);
        changed[5..5 + m.n_more as usize].copy_from_slice(&m.more[..m.n_more as usize]);
        let wary = by == self.wary;
        for &r in &self.royal[side] {
            let mut lines = 0u128;
            for &v in &changed {
                if v == NONE {
                    continue;
                }
                let apart = r as i64 - v as i64;
                if apart == 0 {
                    return self.in_check(g, side);
                }
                lines |= through[(apart + g.size as i64) as usize];
            }
            while lines != 0 {
                let i = lines.trailing_zeros() as usize;
                lines &= lines - 1;
                if self.along(r as usize, by, &g.rays[by][i], wary) {
                    return true;
                }
            }
        }
        false
    }

    /// Whether ``m``, not yet made, changes a square on any line that could attack a royal piece of ``side``: where it
    /// does not, and none stood attacked before it, none stands attacked after.
    fn could_attack(&self, g: &Game, side: usize, m: &Move) -> bool {
        let through = &g.through[1 - side];
        if through.is_empty() || !g.taking_over.is_empty() || m.n_more > 0 {
            return true;
        }
        self.royal[side].iter().any(|&r| {
            [m.from, m.to, m.taken_at, m.partner_from, m.partner_to].iter()
                .any(|&v| v != NONE && (r == v || through[(r as i64 - v as i64 + g.size as i64) as usize] != 0))
        })
    }

    /// Whether a piece ``want`` of ``by`` could take over the piece on ``sq``: from a square behind it on a line of one
    /// of its take overs, the way clear, onto an empty square beyond.
    fn taken_over(&self, sq: usize, by: usize, k: &Kind, want: u8) -> bool {
        for s in &k.steps {
            if s.may != 3 {
                continue;
            }
            for (i, &d) in s.deltas[by].iter().enumerate() {
                let u = s.units[by][i];
                let n = s.lengths[i];
                if s.rides == 1 {
                    for j in 1..n {
                        let a = sq as i32 - u * j;
                        if a < 0 || a as usize >= self.cells.len() || self.cells[a as usize] != want
                            || (s.only_unmoved && !self.unmoved[a as usize]) {
                            continue;
                        }
                        let end = a + d;
                        if end < 0 || end as usize >= self.cells.len() || self.cells[end as usize] != EMPTY {
                            continue;
                        }
                        if (1..n).all(|x| x == j || self.cells[(a + u * x) as usize] == EMPTY) {
                            return true;
                        }
                    }
                    continue;
                }
                let beyond = sq as i32 + u;
                if beyond < 0 || beyond as usize >= self.cells.len() || self.cells[beyond as usize] != EMPTY {
                    continue;
                }
                let mut t = sq as i32 - u;
                let mut times = 1;
                while t >= 0 && (t as usize) < self.cells.len() {
                    let c = self.cells[t as usize];
                    if c == OFF {
                        break;
                    }
                    if c != EMPTY {
                        if c == want && (s.rides == 0 || times < s.rides) && (!s.only_unmoved || self.unmoved[t as usize]) {
                            return true;
                        }
                        break;
                    }
                    t -= u;
                    times += 1;
                }
            }
        }
        false
    }

    /// One walk of the reach of every piece of ``side``: per kind the moves its pieces have, as ``possible`` counts
    /// them (a promotion once for each kind it may become; crossings left out), and per square how many of the side's
    /// pieces could take there. What ``attacked`` answers for one square, this answers for all of them at once.
    /// What ``reach`` finds, found a line at a time on whole boards of bits (``Lines``).
    fn reach_by_lines(&self, g: &Game, lines: &Lines, side: usize, occupied: [u64; 2], mobility: &mut [i32]) -> u64 {
        let mut hit = 0u64;
        let all = occupied[0] | occupied[1];
        let theirs = occupied[1 - side];
        let in_passing = self.passable.map_or(0u64, |(p, _)| {
            let at = g.place[p as usize];
            if at == NONE { 0 } else { 1u64 << at }
        });
        let far = lines.far[side];
        let mut pieces = occupied[side];
        while pieces != 0 {
            let bit = pieces.trailing_zeros() as usize;
            pieces &= pieces - 1;
            let sq = g.on_board[bit];
            let ki = kind_of(self.cells[sq]);
            let k = &g.kinds[ki];
            let mut reached = 0u64;
            let mut counted = 0i32;
            for &(si, line) in &lines.ways[ki][side] {
                let s = &k.steps[si as usize];
                if (s.only_unmoved && !self.unmoved[sq]) || s.may == 3 || s.may == 4 || (!s.sure && side == self.wary) {
                    continue;
                }
                let line = line as usize;
                let ahead = lines.ahead[line * 64 + bit];
                let blocked = ahead & all;
                let path = if blocked == 0 {
                    ahead
                } else {
                    let first = if lines.rising[line] {
                        blocked.trailing_zeros()
                    } else {
                        63 - blocked.leading_zeros()
                    } as usize;
                    ahead & !lines.past[lines.direction[line] as usize * 64 + first]
                };
                if s.may != 1 {
                    hit |= path;
                }
                let empty = path & !all;
                let mut movable = if s.may != 1 { path & theirs } else { 0 };
                movable |= if s.may != 2 {
                    empty
                } else if s.takes_in_passing {
                    empty & in_passing
                } else {
                    0
                };
                if k.overlapping {
                    reached |= movable;
                } else {
                    counted += Self::moves_to(k, movable, far);
                }
            }
            mobility[ki] += counted + if k.overlapping { Self::moves_to(k, reached, far) } else { 0 };
        }
        hit
    }

    /// The moves a piece of ``k`` has to the squares ``to``: one to each, and one for each kind it may become on its far
    /// row.
    #[inline(always)]
    fn moves_to(k: &Kind, to: u64, far: u64) -> i32 {
        if k.becomes.is_empty() {
            to.count_ones() as i32
        } else {
            (to & !far).count_ones() as i32 + (to & far).count_ones() as i32 * k.becomes.len() as i32
        }
    }

    fn reach(&self, g: &Game, side: usize, attacks: &mut [u8], mobility: &mut [i32], seen: &mut [u32], stamp: &mut u32) {
        let far = g.far_row(side);
        for &sq in &g.on_board {
            let c = self.cells[sq];
            if c == EMPTY || side_of(c) != side {
                continue;
            }
            let ki = kind_of(c);
            let k = &g.kinds[ki];
            // Only a kind two of whose ways can reach one square needs telling which it has counted already.
            let twice = k.overlapping || k.takes_over;
            if twice {
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    seen.fill(0);
                    *stamp = 1;
                }
            }
            if k.takes_over {
                let mut hops = Vec::new();
                self.hops(sq, sq, side, k, &[], &mut hops);
                for (end, victim) in hops {
                    attacks[victim] = attacks[victim].saturating_add(1);
                    if seen[end] != *stamp {
                        seen[end] = *stamp;
                        mobility[ki] += 1;
                    }
                }
            }
            for s in &k.steps {
                if (s.only_unmoved && !self.unmoved[sq]) || s.may == 3 || s.may == 4 || (!s.sure && side == self.wary) {
                    continue;
                }
                for &d in &s.deltas[side] {
                    let mut t = sq as i32 + d;
                    let mut n = 1;
                    loop {
                        let tu = t as usize;
                        let c2 = self.cells[tu];
                        if c2 == OFF {
                            break;
                        }
                        if s.may != 1 {
                            attacks[tu] = attacks[tu].saturating_add(1);
                        }
                        let movable = if c2 == EMPTY {
                            s.may != 2
                                || (s.takes_in_passing && self.passable.is_some_and(|(p, _)| p as usize == tu))
                        } else {
                            side_of(c2) != side && s.may != 1
                        };
                        if movable && (!twice || seen[tu] != *stamp) {
                            seen[tu] = *stamp;
                            mobility[ki] += if !k.becomes.is_empty() && g.row(tu) == far { k.becomes.len() as i32 } else { 1 };
                        }
                        if c2 != EMPTY {
                            break;
                        }
                        if s.rides != 0 && n >= s.rides {
                            break;
                        }
                        t += d;
                        n += 1;
                    }
                }
            }
        }
    }

    /// The zone ``side`` sees the board from, as its learned layer reads zones: by the square, in its own frame, of its
    /// one royal piece. 0 where the layer reads none.
    fn zone(&self, g: &Game, side: usize) -> usize {
        let Some(l) = g.learned.as_deref() else { return 0 };
        if l.zone_of.is_empty() {
            return 0;
        }
        match self.royal[side].as_slice() {
            [sq] => {
                let (r, col) = g.rc(*sq as usize);
                let row = if side == 0 { r } else { g.rows - 1 - r };
                l.zone_of[(row * g.cols + col) as usize] as usize
            }
            _ => l.zone_of[(g.rows * g.cols) as usize] as usize,
        }
    }

    fn royals<'b>(&'b self, _g: &'b Game, side: usize) -> impl Iterator<Item = usize> + 'b {
        self.royal[side].iter().map(|&sq| sq as usize)
    }

    fn royal_moved(&mut self, side: usize, from: u16, to: u16) {
        if let Some(at) = self.royal[side].iter_mut().find(|sq| **sq == from) {
            *at = to;
        }
    }

    fn royal_gone(&mut self, side: usize, at: u16) {
        if let Some(i) = self.royal[side].iter().position(|sq| *sq == at) {
            self.royal[side].remove(i);
        }
    }

    fn find_royals(&mut self, g: &Game) {
        self.royal[0].clear();
        self.royal[1].clear();
        for &sq in &g.on_board {
            let c = self.cells[sq];
            if g.is_royal(c) {
                self.royal[side_of(c)].push(sq as u16);
            }
        }
    }

    /// Whether a piece of ``side`` whose kind wins by arriving stands on that side's far row: only that row is looked at.
    fn arrived(&self, g: &Game, side: usize) -> bool {
        let row = g.far_row(side);
        (0..g.cols).any(|c| {
            let cell = self.cells[g.sq(row, c)];
            cell != EMPTY && cell != OFF && side_of(cell) == side && g.kinds[kind_of(cell)].wins_arriving
        })
    }

    fn in_check(&self, g: &Game, side: usize) -> bool {
        self.royal[side].iter().any(|&sq| self.attacked(g, sq as usize, 1 - side))
    }

    fn possible(&self, g: &Game, out: &mut Vec<Move>, only_takes: bool) {
        let begin = out.len();
        self.possible_from(g, &g.on_board, out, only_takes);
        if g.takes_first && out[begin..].iter().any(|m| m.taken_at != NONE) {
            let takes: Vec<Move> = out.drain(begin..).filter(|m| m.taken_at != NONE).collect();
            out.extend(takes);
        }
    }

    /// The move kept as ``key`` (``packed``), where the side to move could make it here. None where a take must be
    /// made if there is one: whether the move may be made then rests on all the others.
    fn the_move(&self, g: &Game, key: u32, out: &mut Vec<Move>) -> Option<Move> {
        let from = (key & 1023) as usize;
        if g.takes_first || from >= self.cells.len() || self.cells[from] == OFF {
            return None;
        }
        out.clear();
        self.possible_from(g, &[from], out, false);
        let found = found_among(out, key);
        out.clear();
        found
    }

    /// The moves of the side to move's pieces on ``squares``, in their order.
    fn possible_from(&self, g: &Game, squares: &[usize], out: &mut Vec<Move>, only_takes: bool) {
        let side = self.turn;
        let far = g.far_row(side);
        for &sq in squares {
            let c = self.cells[sq];
            if c == EMPTY || side_of(c) != side {
                continue;
            }
            let k = &g.kinds[kind_of(c)];
            if let Some(lines) = &k.goes_plainly {
                for &(d, far) in &lines[side] {
                    let mut t = sq as i32 + d;
                    for n in 1.. {
                        let there = self.cells[t as usize];
                        if there == EMPTY {
                            if !only_takes {
                                out.push(Move { from: sq as u16, to: t as u16, ..Move::null() });
                            }
                        } else {
                            if there != OFF && side_of(there) != side {
                                out.push(Move { from: sq as u16, to: t as u16, taken_at: t as u16, ..Move::null() });
                            }
                            break;
                        }
                        if n >= far {
                            break;
                        }
                        t += d;
                    }
                }
                if let (false, Some(partner), true) = (only_takes, k.crosses_with, self.unmoved[sq]) {
                    self.crossings(g, sq, partner as usize, out);
                }
                continue;
            }
            let start = out.len();
            for s in &k.steps {
                if (s.only_unmoved && !self.unmoved[sq]) || s.may == 3 || (!s.sure && side == self.wary && !self.at_root) {
                    continue;
                }
                if s.may == 4 {
                    // Onto the first piece along the way, where it is one of its own side: the two change places.
                    if !only_takes {
                        for &d in &s.deltas[side] {
                            let mut t = sq as i32 + d;
                            let mut n = 1;
                            loop {
                                let c2 = self.cells[t as usize];
                                if c2 == OFF {
                                    break;
                                }
                                if c2 != EMPTY {
                                    if side_of(c2) == side {
                                        let m = Move { from: sq as u16, to: t as u16, partner_from: t as u16,
                                                       partner_to: sq as u16, ..Move::null() };
                                        if !k.overlapping || !out[start..].contains(&m) {
                                            out.push(m);
                                        }
                                    }
                                    break;
                                }
                                if s.rides != 0 && n >= s.rides {
                                    break;
                                }
                                t += d;
                                n += 1;
                            }
                        }
                    }
                    continue;
                }
                if only_takes && s.may == 1 && k.becomes.is_empty() {
                    continue;
                }
                for &d in &s.deltas[side] {
                    let mut t = sq as i32 + d;
                    let mut n = 1;
                    loop {
                        let c2 = self.cells[t as usize];
                        if c2 == OFF {
                            break;
                        }
                        let mut taken = NONE;
                        let mut ok = false;
                        if c2 == EMPTY {
                            if s.may != 2 {
                                ok = !only_takes || (!k.becomes.is_empty() && g.row(t as usize) == far);
                            } else if s.takes_in_passing {
                                if let Some((p, victim)) = self.passable {
                                    if p as i32 == t {
                                        ok = true;
                                        taken = victim;
                                    }
                                }
                            }
                        } else if side_of(c2) != side && s.may != 1 {
                            ok = true;
                            taken = t as u16;
                        }
                        if ok {
                            let base = Move { from: sq as u16, to: t as u16, taken_at: taken, ..Move::null() };
                            if !k.becomes.is_empty() && g.row(t as usize) == far {
                                for &b in &k.becomes {
                                    let m = Move { becomes: b + 1, ..base };
                                    if !k.overlapping || !out[start..].contains(&m) {
                                        out.push(m);
                                    }
                                }
                            } else if !k.overlapping || !out[start..].contains(&base) {
                                out.push(base);
                            }
                        }
                        if c2 != EMPTY {
                            break;
                        }
                        if s.rides != 0 && n >= s.rides {
                            break;
                        }
                        t += d;
                        n += 1;
                    }
                }
            }
            if !only_takes {
                if let Some(partner) = k.crosses_with {
                    if self.unmoved[sq] {
                        self.crossings(g, sq, partner as usize, out);
                    }
                }
            }
            if k.takes_over {
                let mut taken: Vec<u16> = Vec::with_capacity(MORE + 1);
                let from_here = out.len();
                self.take_over_from(g, sq, sq, side, k, far, &mut taken, out, from_here);
            }
        }
    }

    /// Each take over a piece of ``k`` could make from ``at``, having begun its move on ``origin`` (empty now) and taken
    /// ``taken`` (standing still until the move ends): where it lands, and what it takes.
    fn hops(&self, origin: usize, at: usize, side: usize, k: &Kind, taken: &[u16], found: &mut Vec<(usize, usize)>) {
        let empty = |q: usize| q == origin || self.cells[q] == EMPTY;
        for s in &k.steps {
            if s.may != 3 || (s.only_unmoved && !self.unmoved[origin]) {
                continue;
            }
            for (i, &d) in s.deltas[side].iter().enumerate() {
                let u = s.units[side][i];
                let n = s.lengths[i];
                if s.rides == 1 {
                    let end = (at as i32 + d) as usize;
                    if self.cells[end] == OFF || !empty(end) {
                        continue;
                    }
                    let mut victim = None;
                    let mut standing = 0;
                    for j in 1..n {
                        let q = (at as i32 + u * j) as usize;
                        if !empty(q) {
                            standing += 1;
                            victim = Some(q);
                        }
                    }
                    if standing == 1 {
                        let v = victim.unwrap();
                        if side_of(self.cells[v]) != side && !taken.contains(&(v as u16)) {
                            found.push((end, v));
                        }
                    }
                    continue;
                }
                let mut t = at as i32 + u;
                let mut times = 1;
                let mut victim: Option<usize> = None;
                loop {
                    let q = t as usize;
                    if self.cells[q] == OFF || (s.rides != 0 && times > s.rides) {
                        break;
                    }
                    if !empty(q) {
                        if victim.is_some() || side_of(self.cells[q]) == side || taken.contains(&(q as u16)) {
                            break;
                        }
                        victim = Some(q);
                    } else if let Some(v) = victim {
                        found.push((q, v));
                    }
                    t += u;
                    times += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn take_over_from(&self, g: &Game, origin: usize, at: usize, side: usize, k: &Kind, far: i32, taken: &mut Vec<u16>,
                      out: &mut Vec<Move>, from_here: usize) {
        let mut found = Vec::new();
        self.hops(origin, at, side, k, taken, &mut found);
        if found.is_empty() {
            if !taken.is_empty() {
                Board::push_chain(origin, at, 0, taken, out, from_here);
            }
            return;
        }
        for (end, victim) in found {
            taken.push(victim as u16);
            if !k.becomes.is_empty() && g.row(end) == far {
                for &b in &k.becomes {
                    Board::push_chain(origin, end, b + 1, taken, out, from_here);
                }
            } else if k.takes_again && taken.len() <= MORE {
                self.take_over_from(g, origin, end, side, k, far, taken, out, from_here);
            } else {
                Board::push_chain(origin, end, 0, taken, out, from_here);
            }
            taken.pop();
        }
    }

    fn push_chain(origin: usize, end: usize, becomes: u8, taken: &[u16], out: &mut Vec<Move>, from_here: usize) {
        if taken.is_empty() || taken.len() > MORE + 1 {
            return;
        }
        let mut sorted = taken.to_vec();
        sorted.sort_unstable();
        let mut m = Move { from: origin as u16, to: end as u16, becomes, taken_at: sorted[0], ..Move::null() };
        for (i, &q) in sorted[1..].iter().enumerate() {
            m.more[i] = q;
        }
        m.n_more = (sorted.len() - 1) as u8;
        if !out[from_here..].contains(&m) {
            out.push(m);
        }
    }

    fn crossings(&self, g: &Game, sq: usize, partner: usize, out: &mut Vec<Move>) {
        let side = self.turn;
        let (row, col) = g.rc(sq);
        let want = code(partner, side);
        for c in 0..g.cols {
            let p = g.sq(row, c);
            if self.cells[p] != want || !self.unmoved[p] || p == sq {
                continue;
            }
            let way = if c > col { 1 } else { -1 };
            if (c - col).abs() <= 2 {
                // The partner must stand beyond where the royal lands.
                continue;
            }
            let mut clear = true;
            let mut x = col + way;
            while x != c {
                if self.cells[g.sq(row, x)] != EMPTY {
                    clear = false;
                    break;
                }
                x += way;
            }
            if !clear {
                continue;
            }
            let end_c = col + 2 * way;
            if end_c < 0 || end_c >= g.cols {
                continue;
            }
            let crossed = [sq, g.sq(row, col + way), g.sq(row, end_c)];
            if crossed.iter().any(|&q| self.attacked(g, q, 1 - side)) {
                continue;
            }
            out.push(Move {
                from: sq as u16,
                to: g.sq(row, end_c) as u16,
                partner_from: p as u16,
                partner_to: g.sq(row, col + way) as u16,
                ..Move::null()
            });
        }
    }

    fn clear_unmoved(&mut self, g: &Game, sq: usize, undo: &mut Undo, slot: &mut usize) {
        if self.unmoved[sq] {
            self.unmoved[sq] = false;
            if self.cells[sq] != EMPTY {
                self.hash ^= g.zob_unmoved[sq];
            }
            if *slot < 4 + MORE {
                undo.unmoved_cleared[*slot] = sq as u16;
                *slot += 1;
            }
        }
    }

    fn make(&mut self, g: &Game, m: Move) -> Undo {
        let from = m.from as usize;
        let to = m.to as usize;
        let moved = self.cells[from];
        let mut undo = Undo {
            m,
            moved,
            captured: EMPTY,
            captured_more: [EMPTY; MORE],
            unmoved_cleared: [NONE; 4 + MORE],
            passable: self.passable,
            count: self.count,
            hash: self.hash,
            royal: false,
        };
        self.history.push(self.hash);
        let mut slot = 0;
        // unmoved marks are hashed only on occupied squares: clear them before the pieces go
        self.clear_unmoved(g, from, &mut undo, &mut slot);
        if m.taken_at != NONE {
            let at = m.taken_at as usize;
            self.clear_unmoved(g, at, &mut undo, &mut slot);
            undo.captured = self.cells[at];
            self.hash ^= g.zob_piece[undo.captured as usize * g.size + at];
            self.set_cell(g, at, EMPTY);
        }
        for i in 0..m.n_more as usize {
            let at = m.more[i] as usize;
            self.clear_unmoved(g, at, &mut undo, &mut slot);
            undo.captured_more[i] = self.cells[at];
            self.hash ^= g.zob_piece[undo.captured_more[i] as usize * g.size + at];
            self.set_cell(g, at, EMPTY);
        }
        self.clear_unmoved(g, to, &mut undo, &mut slot);
        // The partner is lifted before the mover lands: where the two change places, it stands on the square the mover
        // takes.
        let mut partner = EMPTY;
        if m.partner_from != NONE {
            let pf = m.partner_from as usize;
            self.clear_unmoved(g, pf, &mut undo, &mut slot);
            partner = self.cells[pf];
            self.hash ^= g.zob_piece[partner as usize * g.size + pf];
            self.set_cell(g, pf, EMPTY);
        }
        self.hash ^= g.zob_piece[moved as usize * g.size + from];
        self.set_cell(g, from, EMPTY);
        let placed = if m.becomes != 0 { code((m.becomes - 1) as usize, side_of(moved)) } else { moved };
        self.set_cell(g, to, placed);
        self.hash ^= g.zob_piece[placed as usize * g.size + to];
        if m.partner_from != NONE {
            let pt = m.partner_to as usize;
            self.set_cell(g, pt, partner);
            self.hash ^= g.zob_piece[partner as usize * g.size + pt];
        }
        if let Some((p, _)) = self.passable {
            self.hash ^= g.zob_passable[p as usize];
        }
        self.passable = None;
        let k = &g.kinds[kind_of(moved)];
        let (fr, fc) = g.rc(from);
        let (tr, tc) = g.rc(to);
        let distance = (tr - fr).abs().max((tc - fc).abs());
        if distance > 1 && m.partner_from == NONE && k.steps.iter().any(|s| s.leaves_passable) {
            let dr = (tr - fr) / distance;
            let dc = (tc - fc) / distance;
            let p = g.sq(fr + dr, fc + dc);
            self.passable = Some((p as u16, to as u16));
            self.hash ^= g.zob_passable[p];
        }
        self.count = if undo.captured != EMPTY || k.cannot_go_back { 0 } else { self.count + 1 };
        self.turn = 1 - self.turn;
        self.hash ^= g.zob_turn;
        undo.royal = g.is_royal(moved) || g.is_royal(placed) || g.is_royal(undo.captured) || g.is_royal(partner)
            || undo.captured_more[..m.n_more as usize].iter().any(|&c| g.is_royal(c));
        self.standing -= (undo.captured != EMPTY) as usize
            + undo.captured_more[..m.n_more as usize].iter().filter(|&&c| c != EMPTY).count();
        if undo.royal {
            if g.is_royal(undo.captured) {
                self.royal_gone(side_of(undo.captured), m.taken_at);
            }
            for i in 0..m.n_more as usize {
                if g.is_royal(undo.captured_more[i]) {
                    self.royal_gone(side_of(undo.captured_more[i]), m.more[i]);
                }
            }
            if g.is_royal(partner) {
                self.royal_moved(side_of(partner), m.partner_from, m.partner_to);
            }
            let side = side_of(moved);
            match (g.is_royal(moved), g.is_royal(placed)) {
                (true, true) => self.royal_moved(side, m.from, m.to),
                (true, false) => self.royal_gone(side, m.from),
                (false, true) => self.royal[side].push(m.to),
                _ => {}
            }
        }
        if self.keeping {
            let kind = self.commonest;
            let before = self.line.last().map_or(Stands::nothing(), |at| at.stands);
            let mut changed = Changed { stands: before, ..Changed::none() };
            changed.add(g, kind, from, moved, -1);
            if undo.captured != EMPTY {
                changed.add(g, kind, m.taken_at as usize, undo.captured, -1);
            }
            for i in 0..m.n_more as usize {
                if undo.captured_more[i] != EMPTY {
                    changed.add(g, kind, m.more[i] as usize, undo.captured_more[i], -1);
                }
            }
            if partner != EMPTY {
                changed.add(g, kind, m.partner_from as usize, partner, -1);
                changed.add(g, kind, m.partner_to as usize, partner, 1);
            }
            changed.add(g, kind, to, placed, 1);
            changed.zone = [self.zone(g, 0) as u8, self.zone(g, 1) as u8];
            self.line.push(changed);
        }
        undo
    }

    fn unmake(&mut self, g: &Game, u: Undo) {
        let m = u.m;
        let from = m.from as usize;
        let to = m.to as usize;
        let partner = if m.partner_from != NONE { self.cells[m.partner_to as usize] } else { EMPTY };
        if u.royal {
            // The move's changes to the royal squares, undone in the reverse order.
            let placed = self.cells[to];
            let side = side_of(u.moved);
            match (g.is_royal(u.moved), g.is_royal(placed)) {
                (true, true) => self.royal_moved(side, m.to, m.from),
                (true, false) => self.royal[side].push(m.from),
                (false, true) => self.royal_gone(side, m.to),
                _ => {}
            }
            if g.is_royal(partner) {
                self.royal_moved(side_of(partner), m.partner_to, m.partner_from);
            }
            for i in (0..m.n_more as usize).rev() {
                if g.is_royal(u.captured_more[i]) {
                    self.royal[side_of(u.captured_more[i])].push(m.more[i]);
                }
            }
            if g.is_royal(u.captured) {
                self.royal[side_of(u.captured)].push(m.taken_at);
            }
        }
        if m.partner_from != NONE {
            self.set_cell(g, m.partner_to as usize, EMPTY);
        }
        self.set_cell(g, to, EMPTY);
        self.set_cell(g, from, u.moved);
        if m.partner_from != NONE {
            self.set_cell(g, m.partner_from as usize, partner);
        }
        if m.taken_at != NONE {
            self.set_cell(g, m.taken_at as usize, u.captured);
        }
        for i in 0..m.n_more as usize {
            self.set_cell(g, m.more[i] as usize, u.captured_more[i]);
        }
        for &sq in &u.unmoved_cleared {
            if sq != NONE {
                self.unmoved[sq as usize] = true;
            }
        }
        self.passable = u.passable;
        self.count = u.count;
        self.hash = u.hash;
        self.turn = 1 - self.turn;
        self.history.pop();
        self.standing += (u.captured != EMPTY) as usize
            + u.captured_more[..m.n_more as usize].iter().filter(|&&c| c != EMPTY).count();
        if self.keeping && self.line.len() > 1 {
            self.line.pop();
        }
    }

    fn make_null(&mut self, g: &Game) -> (Option<(u16, u16)>, u64) {
        let saved = (self.passable, self.hash);
        self.history.push(self.hash);
        if let Some((p, _)) = self.passable {
            self.hash ^= g.zob_passable[p as usize];
        }
        self.passable = None;
        self.turn = 1 - self.turn;
        self.hash ^= g.zob_turn;
        saved
    }

    fn unmake_null(&mut self, saved: (Option<(u16, u16)>, u64)) {
        self.passable = saved.0;
        self.hash = saved.1;
        self.turn = 1 - self.turn;
        self.history.pop();
    }

    /// The moves a proof weighs here: as a search's, every way of the side asked to be wary of counted only at the
    /// first move (``first``), the other side's all.
    fn moves_for_proof(&mut self, g: &Game, first: bool) -> Vec<Move> {
        let mut out = Vec::new();
        let was = self.at_root;
        self.at_root = first;
        self.possible(g, &mut out, false);
        self.at_root = was;
        let side = self.turn;
        let checked = self.in_check(g, side);
        out.retain(|&m| self.keeps_royals_safe(g, side, m, checked));
        out
    }

    fn keeps_royals_safe(&mut self, g: &Game, side: usize, m: Move, checked: bool) -> bool {
        if m.taken_at == NONE && m.n_more == 0 && m.becomes == 0 && m.partner_from == NONE
            && self.cells[m.to as usize] == EMPTY
        {
            let from = m.from as usize;
            let to = m.to as usize;
            // A quiet move changes no opposing piece or move rights. The
            // attack query can use the new occupancy with the old enemy data.
            if let Some(lines) = &g.lines {
                let bit = |sq| 1u64 << g.place[sq];
                let occupied = ((self.occ[0] | self.occ[1]) & !bit(from)) | bit(to);
                return self.royal[side].iter().all(|&at| {
                    let square = if at as usize == from { to } else { at as usize };
                    !self.attacked_by_lines_with_occupancy(g, lines, square, 1 - side, occupied)
                });
            }
            if !checked && !g.is_royal(self.cells[from]) && !self.could_attack(g, side, &m) {
                return true;
            }
        }
        let undo = self.make(g, m);
        let legal = !self.attacked_after(g, side, &m, checked, undo.royal);
        self.unmake(g, undo);
        legal
    }

    fn legal(&mut self, g: &Game) -> Vec<Move> {
        let mut out = Vec::new();
        self.legal_from(g, &g.on_board, &mut out);
        out
    }

    fn legal_from(&mut self, g: &Game, squares: &[usize], out: &mut Vec<Move>) {
        out.clear();
        // The moves of the position asked about: a first move, checked in the world before it is made.
        let was = self.at_root;
        self.at_root = true;
        self.possible_from(g, squares, out, false);
        self.at_root = was;
        if g.takes_first && out.iter().any(|m| m.taken_at != NONE) {
            out.retain(|m| m.taken_at != NONE);
        }
        let side = self.turn;
        let checked = self.in_check(g, side);
        out.retain(|&m| self.keeps_royals_safe(g, side, m, checked));
    }

    /// Test for a terminal position without validating every possible reply.
    fn has_legal_from(&mut self, g: &Game, squares: &[usize], scratch: &mut Vec<Move>) -> bool {
        if g.takes_first {
            // A capture can exclude quiet moves before either is checked.
            self.legal_from(g, squares, scratch);
            return !scratch.is_empty();
        }
        let was = self.at_root;
        let side = self.turn;
        let checked = self.in_check(g, side);
        squares.iter().any(|square| {
            scratch.clear();
            self.at_root = true;
            self.possible_from(g, std::slice::from_ref(square), scratch, false);
            self.at_root = was;
            scratch.iter().any(|&m| self.keeps_royals_safe(g, side, m, checked))
        })
    }

    /// Whether the side to move can go back, by one move it could make back again, to a position met on this line after
    /// the position the look began from: a draw it can have whatever the other side does.
    fn could_go_back(&self, g: &Game) -> bool {
        let n = self.history.len();
        let back = (self.count as usize).min(n);
        if back < 3 || g.made_back.is_empty() {
            return false;
        }
        let mut now = self.hash ^ g.zob_turn;
        if let Some((p, _)) = self.passable {
            now ^= g.zob_passable[p as usize];
        }
        let mut i = 3;
        while i <= back && n - i > self.root {
            if let Some(moves) = g.made_back.get(&(now ^ self.history[n - i])) {
                if moves.iter().any(|m| self.goes_back(m)) {
                    debug_assert!(self.one_move_reaches(g, self.history[n - i]), "a move made back reaches a position met");
                    return true;
                }
            }
            i += 2;
        }
        false
    }

    /// Whether any move the side to move has reaches a position whose key is ``key``: every move made and undone.
    fn one_move_reaches(&self, g: &Game, key: u64) -> bool {
        let mut b = self.clone();
        let mut moves = Vec::new();
        b.possible(g, &mut moves, false);
        moves.into_iter().any(|m| {
            let u = b.make(g, m);
            let there = b.hash == key;
            b.unmake(g, u);
            there
        })
    }

    /// Whether ``m`` can be made now by the side to move, its piece not marked unmoved and nothing in its way.
    fn goes_back(&self, m: &MadeBack) -> bool {
        let (a, b) = (m.a as usize, m.b as usize);
        let (from, d) = if self.cells[a] == m.piece && self.cells[b] == EMPTY {
            (a, m.d)
        } else if self.cells[b] == m.piece && self.cells[a] == EMPTY {
            (b, -m.d)
        } else {
            return false;
        };
        side_of(m.piece) == self.turn && !self.unmoved[from]
            && (1..m.n).all(|j| self.cells[(from as i64 + (d * j) as i64) as usize] == EMPTY)
    }

    /// Whether the position stands drawn by repeating as a look must hold it: met before on this line, after the
    /// position the look began from, where either side could have gone another way; or met at or before that position
    /// as often as the game's own rule draws it (``repeats_to_draw``; never, where the game has no such rule). LIVE 7
    /// December 2026, lost against Stockfish, her king went back to positions met once before in the game and each look
    /// held the return a draw: a draw is worth 2.5 of her commonest piece against that opponent, and a rook down she
    /// said four times she was ahead by about 2.5.
    ///
    /// Met before the look began and fewer times than that, it is ``Could``: the other side can go round to it again
    /// and draw, or go another way, and a look judges it as the worse of the two for the side it began from
    /// (``Searcher::as_the_other_side_would``). Held drawn instead, her rehearsals ran out of positions to learn from:
    /// 16 games of her against herself ended in 2 wins where they had ended in 5, and gave 488 positions where they had
    /// given 1,537, for each side went round freely until the rule drew it.
    fn repeating(&self, repeats_to_draw: i32) -> Repeating {
        let n = self.history.len();
        let back = (self.count as usize).min(n);
        let mut before = 0;
        let mut i = 2;
        while i <= back {
            if self.history[n - i] == self.hash {
                if n - i > self.root {
                    return Repeating::Drawn;
                }
                before += 1;
            }
            i += 2;
        }
        if repeats_to_draw > 1 && before + 1 >= repeats_to_draw as usize {
            Repeating::Drawn
        } else if repeats_to_draw > 1 && before > 0 {
            Repeating::Could
        } else {
            Repeating::No
        }
    }

    fn repeated(&self, times: usize) -> bool {
        // positions since the last irreversible move, same side to move
        let n = self.history.len();
        let back = (self.count as usize).min(n);
        let mut seen = 0;
        let mut i = 2;
        while i <= back {
            if self.history[n - i] == self.hash {
                seen += 1;
                if seen >= times {
                    return true;
                }
            }
            i += 2;
        }
        false
    }
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    depth: i8,
    flag: u8, // 0 exact, 1 lower, 2 upper
    score: i32,
    /// The best move as ``packed``: its squares and what it becomes, which find it again among the moves made.
    best: Option<u32>,
    /// Which of her looks it was last of use to, as the table counts them (`Table::look`).
    look: u8,
    /// Whether a look has found the position on its best line.
    on_line: bool,
}

/// A move as a table keeps it: its two squares and what it becomes. None where a board or a family is too big to pack.
fn packed(m: &Move) -> Option<u32> {
    if m.from >= 1024 || m.to >= 1024 || m.becomes >= 16 {
        return None;
    }
    Some(m.from as u32 | (m.to as u32) << 10 | (m.becomes as u32) << 20)
}

fn found_among(moves: &[Move], key: u32) -> Option<Move> {
    moves.iter().copied().find(|m| packed(m) == Some(key))
}

/// The transposition table, in slots each one word of key and one of what is known, so searchers in threads of their
/// own can share it without a lock: the key is kept xor'd with the word it goes with, and a slot read while another
/// thread wrote it reads as some other position's, and is not used.
struct Table {
    slots: room::Room,
    /// Which of her looks is under way: what an earlier one found goes before what this one has.
    look: AtomicU8,
    /// How far her quick judgement has been off from what looking further found, kept by the side to move and by how
    /// the commonest kind's pieces stand (in sixteenths of a point of judgement): shared by her searchers, and kept with
    /// the table from one move to the next.
    corrections: Vec<AtomicI32>,
    /// What the last search of this game learned of which moves tend to be best: its history and countermoves.
    ordering: Mutex<Option<(Vec<i32>, Vec<Move>)>>,
}

/// The table kept between one search and the next in the same world for as long as her judgement is the same: what the
/// last move's search worked out, in this game or the one before it, is where the next one starts. How she searches
/// (her habits, which her own games tune after each one) does not change what a position is worth, so it does not
/// change the table: with the table keyed by all her weights, every game began with an empty
/// one. A changed judgement keeps only which move was best where, since what each was worth was judged by the old one.
/// Another world is another table, and one is kept, so what is kept is never more than one table's size: (world,
/// judgement, table). A look that asks for more places than the one kept has is given a larger one, with what was kept
/// carried over into it; one that asks for fewer has it folded down to them, and one that does not say keeps it as it is.
static KEPT: OnceLock<Mutex<Option<(u64, u64, Arc<Table>)>>> = OnceLock::new();

fn fnv(parts: &[&str]) -> u64 {
    let mut key: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in part.bytes().chain([0u8]) {
            key = (key ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    key
}

/// The part of her weights that says what a position is worth: all but how she searches. What a drawn game is worth
/// to her is a habit that changes scores, so it stays.
fn judgement_part(weights: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(weights) {
        Ok(serde_json::Value::Object(mut map)) => {
            let draw = map.get("habits").and_then(|h| h.get("draw_worth")).cloned();
            map.remove("habits");
            if let Some(draw) = draw {
                map.insert("draw_worth".into(), draw);
            }
            serde_json::Value::Object(map).to_string()
        }
        _ => weights.to_string(),
    }
}

/// ``asked`` is how many places the look is to have, where it says.
fn kept_table(description: &str, weights: &str, asked: Option<usize>) -> Arc<Table> {
    let entries = asked.unwrap_or_else(|| places_in(HASH_MB));
    let world = fnv(&[description]);
    let judged = fnv(&[&judgement_part(weights)]);
    let mut held = KEPT.get_or_init(|| Mutex::new(None)).lock().unwrap();
    // The room a look is given falls with the memory left, and until 13 December 2026 the table kept stayed as large as
    // it had ever been. It is folded where it lies, so that giving memory back takes none. One a search is still using
    // is left until the next.
    if asked.is_some() {
        if let Some((was_world, was_judged, was)) = held.take() {
            *held = Some((was_world, was_judged, match Arc::try_unwrap(was) {
                Ok(table) => Arc::new(table.folded_to(entries)),
                Err(in_use) => in_use,
            }));
        }
    }
    if let Some((was_world, was_judged, was)) = held.as_ref() {
        if *was_world == world && *was_judged == judged && was.len() >= entries {
            return Arc::clone(was);
        }
    }
    let table = Arc::new(Table::new(entries));
    if let Some((was_world, was_judged, was)) = held.as_ref() {
        if *was_world == world {
            table.look.store(was.look.load(Ordering::Relaxed), Ordering::Relaxed);
            if *was_judged == judged {
                for (into, from) in table.corrections.iter().zip(&was.corrections) {
                    into.store(from.load(Ordering::Relaxed), Ordering::Relaxed);
                }
            }
            for e in (0..was.len()).filter(|&i| !was.empty(i)).map(|i| was.get(i)) {
                if *was_judged == judged {
                    table.keep(e);
                } else if e.best.is_some() {
                    // Judged otherwise now: which move was best where is still where to begin, and what it was worth is
                    // not.
                    table.keep(Entry { depth: 0, flag: 3, score: 0, ..e });
                }
            }
        }
    }
    *held = Some((world, judged, Arc::clone(&table)));
    table
}

/// The room a table has where nothing says how much, in megabytes.
const HASH_MB: usize = 64;

/// How many positions so many megabytes keep.
fn places_in(megabytes: usize) -> usize {
    ((megabytes.max(1) * 1024 * 1024) / std::mem::size_of::<(AtomicU64, AtomicU64)>()).max(1024)
}

/// How many places of the table a position may be kept in: as many as are read from memory together.
const PLACES: usize = 4;

/// How many looks the table tells apart before it counts from the first again.
const LOOKS: u8 = 32;

/// How many plies a game goes on between one of her looks and the next: her move and the answer to it. What a look
/// found to a depth is worth that much less to the next one, which looks as far from further on.
const PLIES_BETWEEN_LOOKS: i32 = 2;

/// Lets go of the table kept between looks: a search under way keeps it until it is done.
#[pyfunction]
fn let_go_of_the_table() {
    if let Some(held) = KEPT.get() {
        *held.lock().unwrap() = None;
    }
}

/// How many megabytes the table kept between looks takes; nought where none is kept.
#[pyfunction]
fn room_of_the_table() -> usize {
    let held = KEPT.get().and_then(|held| held.lock().unwrap().as_ref().map(|(_, _, table)| table.len()));
    held.unwrap_or(0) * std::mem::size_of::<(AtomicU64, AtomicU64)>() / (1024 * 1024)
}

impl Table {
    /// The same table in no more places than ``entries``, halved for as long as it has more: each position of the upper
    /// half goes to the place it has in the lower, where what is worth most of the two is kept. The memory of the upper
    /// half is given back.
    fn folded_to(mut self, entries: usize) -> Table {
        while self.slots.len() > entries && (self.slots.len() / PLACES) % 2 == 0 {
            let half = self.slots.len() / 2;
            for from in (half..self.slots.len()).filter(|&i| !self.empty(i)) {
                let (e, group) = (self.get(from), (from - half) / PLACES * PLACES);
                let worth = |i: usize| if self.empty(i) { i32::MIN } else { self.worth(&self.get(i)) };
                let into = (group..group + PLACES).min_by_key(|&i| worth(i)).expect("a position has places");
                if self.worth(&e) > worth(into) {
                    self.set(into, e);
                }
            }
            self.slots.cut_to(half);
        }
        self
    }

    /// What keeping a position is worth now: how far it was looked into, less how long ago.
    /// Asks the processor to bring the places ``key`` may be kept in near, so that asking for them later waits less.
    #[inline(always)]
    fn bring_near(&self, key: u64) {
        #[cfg(target_arch = "aarch64")]
        {
            let first = (key as usize % (self.slots.len() / PLACES)) * PLACES;
            let at = self.slots[first..].as_ptr();
            // SAFETY: a hint to the processor, which reads nothing into any register and changes nothing.
            unsafe {
                std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) at, options(nostack, readonly, preserves_flags));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = key;
    }

    fn worth(&self, e: &Entry) -> i32 {
        let ago = (self.look.load(Ordering::Relaxed) + LOOKS - e.look) % LOOKS;
        e.depth as i32 - PLIES_BETWEEN_LOOKS * ago as i32
    }

    fn new(entries: usize) -> Table {
        Table {
            slots: room::Room::of(entries.max(1).next_multiple_of(PLACES)),
            look: AtomicU8::new(0),
            // A table of one entry is for a single judgement, where nothing is searched to correct it by.
            corrections: if entries > 1 { (0..6 * CORRECTIONS).map(|_| AtomicI32::new(0)).collect() } else { vec![] },
            ordering: Mutex::new(None),
        }
    }

    fn len(&self) -> usize {
        self.slots.len()
    }

    fn empty(&self, i: usize) -> bool {
        self.slots[i].1.load(Ordering::Relaxed) == 0
    }

    fn another_look(&self) {
        let now = self.look.load(Ordering::Relaxed);
        self.look.store((now + 1) % LOOKS, Ordering::Relaxed);
    }

    /// The places ``key`` may be kept in.
    fn places(&self, key: u64) -> std::ops::Range<usize> {
        let first = (key as usize % (self.slots.len() / PLACES)) * PLACES;
        first..first + PLACES
    }

    /// What is kept of a position: an entry of another key, or of none, where nothing is. What an earlier look kept is
    /// marked as of use to this one.
    fn found(&self, key: u64) -> Entry {
        for i in self.places(key) {
            let e = self.get(i);
            if e.key == key {
                let now = self.look.load(Ordering::Relaxed);
                if e.look != now {
                    self.set(i, Entry { look: now, ..e });
                }
                return e;
            }
        }
        Entry { key: !key, ..Entry::default() }
    }

    /// Keeps what was found of a position: where it is kept already, or over the one of its places that is worth least
    /// now, by how far it was looked into and how many looks ago.
    /// LIVE 12 December 2026: a position had one place and the last to come took it, however far the one there had been
    /// looked into, and a look at 400 to 700 million positions had 4 million places.
    fn keep(&self, e: Entry) {
        let now = self.look.load(Ordering::Relaxed);
        let (mut into, mut least) = (0, i32::MAX);
        for i in self.places(e.key) {
            let held = self.get(i);
            if held.key == e.key {
                return self.set(i, Entry { look: now, best: e.best.or(held.best), ..e });
            }
            let worth = if self.empty(i) { i32::MIN } else { self.worth(&held) };
            if worth < least {
                (into, least) = (i, worth);
            }
        }
        self.set(into, Entry { look: now, ..e });
    }

    fn get(&self, i: usize) -> Entry {
        let data = self.slots[i].1.load(Ordering::Relaxed);
        let key = self.slots[i].0.load(Ordering::Relaxed) ^ data;
        if data == 0 {
            return Entry::default();
        }
        let score = ((data & 0x3F_FFFF) as i32) << 10 >> 10; // 22 bits, sign kept
        let depth = ((data >> 22) & 0xFF) as u8 as i8;
        let flag = ((data >> 30) & 0x3) as u8;
        let best = if (data >> 32) & 1 == 1 { Some(((data >> 33) & 0xFF_FFFF) as u32) } else { None };
        Entry { key, depth, flag, score, best, look: ((data >> 58) & 0x1F) as u8, on_line: (data >> 57) & 1 == 1 }
    }

    fn set(&self, i: usize, e: Entry) {
        let score = (e.score.clamp(-(1 << 21), (1 << 21) - 1) as u32 as u64) & 0x3F_FFFF;
        let mut data = score | (e.depth as u8 as u64) << 22 | (e.flag as u64 & 0x3) << 30;
        if let Some(b) = e.best {
            data |= 1 << 32 | (b as u64 & 0xFF_FFFF) << 33;
        }
        if e.on_line {
            data |= 1 << 57;
        }
        data |= (e.look as u64 & 0x1F) << 58;
        // Never a word of nothing for a position kept: nothing is what an empty slot reads as.
        data |= 1 << 63;
        self.slots[i].0.store(e.key ^ data, Ordering::Relaxed);
        self.slots[i].1.store(data, Ordering::Relaxed);
    }
}

/// What a search did, for knowing what it cost and where its time went: hits in the table that settled a position, the
/// positions looked at past the horizon, the furthest ply reached, and each depth completed with its score, whether its
/// best move changed from the depth before, and the time it had taken by then.
#[derive(Default, Clone)]
struct Accounting {
    tt_hits: u64,
    qnodes: u64,
    short_look_cuts: u64,
    seldepth: usize,
    iterations: Vec<(i32, i32, bool, u64, f64)>,
}

/// The most entries a history of answers to arrivals may have (16 MB of them): a larger board does without.
const FOLLOWS_AT_MOST: usize = 4 << 20;
/// The natural logarithm of each whole number up to 255, for how far a late move's look is shortened.
fn ln_of(n: i32) -> f64 {
    static LN: OnceLock<[f64; 256]> = OnceLock::new();
    let table = LN.get_or_init(|| std::array::from_fn(|i| (i.max(1) as f64).ln()));
    if (0..256).contains(&n) { table[n as usize] } else { (n.max(1) as f64).ln() }
}

/// How many arrangements of the commonest kind `arranged_history` keeps quiet moves' histories for, a power of two.
const ARRANGED_HISTORIES: usize = 1 << 9;

/// Positions whose judgement one search keeps, at most: a power of two, about a megabyte.
const JUDGEMENTS_KEPT: usize = 1 << 16;
/// How many moves of one line may be looked at two plies further than the look they are in, so that no line goes on
/// for ever.
const TWICE_FURTHER_AT_MOST: u8 = 8;

/// What a proof search keeps of a position: how many positions at least must still be shown before the side asked about
/// is shown to win from it (``proof``), and before it is shown not to (``disproof``). Nought settles it either way.
#[derive(Clone, Copy, Default)]
struct Proving {
    key: u64,
    proof: u32,
    disproof: u32,
    /// Where it is shown won: the most plies the win takes from here, by the line the search showed.
    far: u32,
}

/// A count no proof reaches: what a position shown the other way needs.
const NEVER: u32 = u32::MAX / 4;
/// Two proof or disproof numbers added: NEVER only where one of them is, so that a sum grown large down a long line
/// is never read as a position shown.
fn more(a: u32, b: u32) -> u32 {
    if a >= NEVER || b >= NEVER { NEVER } else { (a + b).min(NEVER - 1) }
}

/// How many positions share one place in a proof's table.
const WAYS: usize = 4;

/// One proof search: what it has shown, for which side, and how many positions it may visit.
struct Prover {
    shown: Vec<Proving>,
    attacker: usize,
    nodes: u64,
    most: u64,
    stopped: bool,
}

impl Prover {
    /// The four places a position may be kept in.
    fn places(&self, key: u64) -> std::ops::Range<usize> {
        let at = key as usize & (self.shown.len() - 1) & !(WAYS - 1);
        at..at + WAYS
    }

    fn get(&self, key: u64) -> Option<(u32, u32, u32)> {
        if key == 0 {
            return None;
        }
        self.shown[self.places(key)].iter().find(|e| e.key == key).map(|e| (e.proof, e.disproof, e.far))
    }

    /// Keeps what was found of a position. What is shown (won, or not won) is what the proof is made of, so it is never
    /// put out for what is not: a position still open takes the place of an open one, or goes unkept.
    fn set(&mut self, key: u64, proof: u32, disproof: u32, far: u32) {
        let shown = proof == 0 || disproof == 0;
        let places = self.places(key);
        let slot = places.clone().find(|&i| self.shown[i].key == key)
            .or_else(|| places.clone().find(|&i| self.shown[i].key == 0))
            .or_else(|| places.clone().find(|&i| self.shown[i].proof != 0 && self.shown[i].disproof != 0))
            .or_else(|| shown.then_some(places.start + (key >> 32) as usize % WAYS));
        if let Some(i) = slot {
            self.shown[i] = Proving { key, proof, disproof, far };
        }
    }

    /// Where the position after a move is shown won for the side asked about, the most plies the win takes from there;
    /// None where it is not shown won.
    fn won_in(&self, key: u64, ended: Option<bool>) -> Option<u32> {
        match ended {
            Some(true) => Some(0),
            Some(false) => None,
            None => self.get(key).and_then(|(proof, _, far)| (proof == 0).then_some(far)),
        }
    }
}

struct Searcher<'a> {
    /// One more than the ply of a node being looked at again to settle a position the other side could repeat; nought
    /// where none is.
    repeat_settled_at: usize,
    /// The judgements this search has made, by the position's key: a position met again, by other moves or by a
    /// deeper pass, is not judged again. Everything a judgement reads is in the key (the pieces, which are unmoved,
    /// what may be taken in passing, whose turn), and the search's own setting (who is wary) does not change within it.
    judgements: Vec<(u64, i32)>,
    /// Kept for ordering moves, so a node's ordering allocates nothing.
    keyed: Vec<u64>,
    /// Per ply, a position (its key) and whether the side to move stands attacked in it, as the move that made it
    /// already found.
    checks_told: Vec<(u64, bool)>,
    listed: Vec<Move>,
    /// A board's cells, copied to play an exchange out on.
    scratch: Vec<u8>,
    /// Where `follow_up` is weighed: per arrival (a piece of a kind and side on a square) and the answer to it (the
    /// same), how often the answer has refuted it; empty otherwise.
    follow: Vec<i32>,
    /// Lists of moves given back once a look at a position is done, for the next look to fill: a list is made once.
    spare: Vec<Vec<Move>>,
    /// Where `takes_learned` is weighed: per piece, square it comes to and kind it takes, how often the take refuted
    /// the move before it; empty otherwise.
    takes_history: Vec<i32>,
    /// Where `history_by_arrangement` is weighed: per arrangement of the commonest kind, piece and square it comes
    /// to, how often a quiet move refuted the move before it; empty otherwise.
    arranged_history: Vec<i32>,
    /// Per ply, which of the moves in the order they were put in are takes that lose; and, kept for ordering, which
    /// in the order they were listed.
    losing: Vec<Vec<bool>>,
    losing_listed: Vec<bool>,
    /// Her quick judgement of the position at each ply of the line being looked at, for the side to move there;
    /// -INF where it was not judged (in check).
    stands: Vec<i32>,
    /// Whether the look was taken a ply further at each ply of the line, for her judgements disagreeing there.
    extended: Vec<bool>,
    /// How many moves of the line down to each ply were looked at two plies further (``far_alone_margins``).
    twice_further: Vec<u8>,
    /// At each ply, the move left out while the others are asked whether any comes near it; NONE-filled for none.
    left_out: Vec<Option<u32>>,
    /// Which searcher beside the first this is (0 for the first): the phase it spreads over depths in.
    helper: usize,
    /// Positions looked at under each first move in the pass under way.
    root_effort: Vec<(Move, u64)>,
    /// In the depth under way, the move looked at whole at the root that beat the bound, the latest, and its score.
    root_found: Option<(Move, i32)>,
    /// The move that did best in the look past the horizon just ended.
    best_past: Option<u32>,
    /// How many plies shorter the move made at each ply of the line is being looked at.
    shortened: Vec<i32>,
    /// How many of the positions at each ply of the line, since the ply two before it, were refuted.
    refuted: Vec<u32>,
    g: &'a Game,
    b: Board,
    tt: &'a Table,
    /// Set by the searcher whose answer is used, when it is done: the others stop with it.
    halt: Option<&'a AtomicBool>,
    killers: Vec<[Move; 2]>,
    history: Vec<i32>,
    nodes: u64,
    started: Instant,
    seconds: f64,
    stop: bool,
    max_nodes: u64,
    excluded: Vec<Move>,
    /// How far the best score moved between the last two depths completed: the search's own unsteadiness, under
    /// which two moves' scores do not tell them apart.
    unsteady: i32,
    /// The move made at each ply of the line being searched, and per move the answer that last refuted it.
    played: Vec<Move>,
    counter: Vec<Move>,
    /// The time a search means to take, where its hard limit (`seconds`) is longer: it stops between depths by how
    /// likely another depth is to change its answer (`Habits`). Nought: it searches until the hard limit.
    soft: f64,
    /// Where given, the search is asked one thing at each depth, whether the score reaches this mark, and the score it
    /// answers with is a bound: at the mark or above where it does, below where it does not.
    asks: Option<i32>,
    acc: Accounting,
}

/// How many arrangements of the commonest kind a searcher keeps corrections for, a power of two.
const CORRECTIONS: usize = 1 << 14;

impl<'a> Searcher<'a> {
    /// Where the corrections for this position are kept: by the side to move, and by how the pieces of the kind with
    /// most pieces on the board stand (the kind that changes slowest in most games of pieces, and whose arrangement
    /// decides much of what a quick judgement misses). Kept also by how each side's other pieces stand, MEASURED 12
    /// December 2026 in her model of chess, they scored 0.480 +- 0.015 a game against this.
    fn correction_at(&self) -> usize {
        self.b.turn * CORRECTIONS + (self.b.stands(self.g).arranged as usize & (CORRECTIONS - 1))
    }

    /// Where what her judgement has been found off by is kept by how the other pieces stand (`corrected_by_others`):
    /// the side to move's, then the other side's, each by the side to move.
    fn corrections_by_others(&self) -> [usize; 2] {
        let (turn, others) = (self.b.turn, self.b.stands(self.g).others);
        [2 * CORRECTIONS + turn * CORRECTIONS + (others[turn] as usize & (CORRECTIONS - 1)),
         4 * CORRECTIONS + turn * CORRECTIONS + (others[1 - turn] as usize & (CORRECTIONS - 1))]
    }

    /// Her quick judgement, drawn toward a draw's worth as the count toward a draw runs up (`count_nears_draw`), with
    /// what it has been found off by in positions whose commonest pieces stand as these do.
    fn judged(&mut self) -> (i32, usize) {
        let mut raw = self.evaluate();
        let habits = self.g.habits;
        if habits.count_nears_draw > 0.0 && self.g.count_to_draw > 0 && self.b.count > 0 {
            let gone = (self.b.count as f64 / self.g.count_to_draw as f64).min(1.0);
            let draw = self.drawn();
            raw = draw + ((raw - draw) as f64 * (1.0 - habits.count_nears_draw * gone / 2.0).max(0.0)) as i32;
        }
        if habits.corrected <= 0.0 || self.tt.corrections.is_empty() {
            return (raw, usize::MAX);
        }
        let at = self.correction_at();
        let mut kept = self.tt.corrections[at].load(Ordering::Relaxed) as f64 * habits.corrected;
        if habits.corrected_by_others > 0.0 {
            for by in self.corrections_by_others() {
                kept += self.tt.corrections[by].load(Ordering::Relaxed) as f64 * habits.corrected_by_others;
            }
        }
        (raw + (kept / 16.0) as i32, at)
    }

    /// What looking further found against what the quick judgement said, kept: weighed by how far it looked.
    fn found_off_by(&mut self, at: usize, judged: i32, found: i32, depth: i32) {
        if at == usize::MAX || found.abs() >= MATE - 1000 {
            return;
        }
        let unit = self.g.margin.load(Ordering::Relaxed).max(1);
        // At most a few quiet moves' worth: a correction is of a judgement, not a replacement for one.
        let most = 16 * 4 * unit;
        let off = ((found - judged) * 16).clamp(-most, most);
        let weight = (depth + 1).clamp(1, 16);
        let by_others = if self.g.habits.corrected_by_others > 0.0 {
            self.corrections_by_others().to_vec()
        } else {
            vec![]
        };
        for at in std::iter::once(at).chain(by_others) {
            let e = self.tt.corrections[at].load(Ordering::Relaxed);
            let now = ((e as i64 * (256 - weight) as i64 + off as i64 * weight as i64) / 256) as i32;
            self.tt.corrections[at].store(now, Ordering::Relaxed);
        }
    }

    /// A drawn game's worth to the side to move: what it is worth to her side where she is to move, the less of it
    /// where they are; nought where the look is wary for neither side.
    fn drawn(&self) -> i32 {
        let worth = self.g.habits.draw_worth;
        if worth == 0.0 || self.b.wary > 1 {
            0
        } else if self.b.turn == self.b.wary {
            worth.round() as i32
        } else {
            -(worth.round() as i32)
        }
    }

    /// How the position stands for repeating, where this node has not already been settled for it: the look that
    /// settles a ``Could`` looks at the same node again without asking.
    fn repeating_here(&mut self, ply: usize) -> Repeating {
        let settled = self.repeat_settled_at == ply + 1;
        self.repeat_settled_at = 0;
        if settled {
            Repeating::No
        } else {
            self.b.repeating(self.g.repeats_to_draw)
        }
    }

    /// A position the other side could go round to again, judged as the worse for the side the look began from of a
    /// draw and of playing on (``look``, within the bounds given): where a draw is worse for that side it is taken
    /// that the other side draws, and where it is better that the other side goes another way. From the side to move:
    /// the lesser of the two where it is the side the look began from, the greater where it is the other. LIVE 7
    /// December 2026 she held such a position a draw worth 2.5 pawns to her against Stockfish, a rook down, and
    /// Stockfish played on.
    fn as_the_other_side_would(&mut self, alpha: i32, beta: i32, ply: usize,
                               look: impl FnOnce(&mut Self, i32, i32) -> i32) -> i32 {
        let draw = self.drawn();
        let hers = self.b.turn == self.b.root_turn;
        if (hers && draw <= alpha) || (!hers && draw >= beta) {
            return draw;
        }
        let (a, b) = if hers { (alpha, beta.min(draw)) } else { (alpha.max(draw), beta) };
        self.repeat_settled_at = ply + 1;
        let on = look(self, a, b);
        if hers { on.min(draw) } else { on.max(draw) }
    }

    fn evaluate(&mut self) -> i32 {
        let key = self.b.hash;
        let at = key as usize & (self.judgements.len() - 1);
        let (kept_key, kept) = self.judgements[at];
        if kept_key == key && key != 0 {
            return kept;
        }
        let judged = self.evaluate_afresh();
        self.judgements[at] = (key, judged);
        judged
    }

    fn evaluate_afresh(&mut self) -> i32 {
        let g = self.g;
        let stands = self.b.stands(g);
        let mut score = stands.worth;
        if g.any_emptying {
            let gone = emptied(g, self.b.standing as i32);
            for side in 0..2 {
                score[side] += (stands.late[side] as f32 * gone).round() as i32;
            }
        }
        let walks = !g.learned.as_ref().is_some_and(|l| l.by_pieces_alone);
        let any_mobility = walks && g.kinds.iter().any(|k| k.mobility != 0);
        let any_exposed = walks && g.kinds.iter().any(|k| k.exposed != 0);
        let any_beyond = walks && g.beyond.iter().any(|w| *w != 0.0);
        let royal_pressed = if walks { g.royal_pressed } else { 0 };
        let threats = g.habits.double_threats > 0.0 && g.taking_over.is_empty();
        let me = self.b.turn;
        let mut threatened = [NONE; 16];
        let mut n_threatened = 0;
        if any_mobility || any_exposed || any_beyond || royal_pressed != 0 || threats {
            // One walk of each side's reach answers mobility, pressure on a royal piece and what is left exposed: it
            // used to be a whole move generation per side and a ray scan for every square asked about.
            let b = &self.b;
            REACH.with(|cell| {
                let mut reach = cell.borrow_mut();
                reach.walked(g, b);
                for side in 0..2 {
                    for (ki, k) in g.kinds.iter().enumerate().filter(|_| any_mobility) {
                        score[side] += reach.mobility[side][ki] * k.mobility;
                    }
                }
                if royal_pressed != 0 {
                    for side in 0..2 {
                        for r in b.royals(g, side) {
                            for dr in -1..=1 {
                                for dc in -1..=1 {
                                    let t = (r as i32 + dr * g.stride + dc) as usize;
                                    if b.cells[t] != OFF && reach.reaches(g, 1 - side, t) {
                                        score[side] -= royal_pressed;
                                    }
                                }
                            }
                        }
                    }
                }
                if any_exposed {
                    for &sq in &g.on_board {
                        let c = b.cells[sq];
                        if c == EMPTY {
                            continue;
                        }
                        let s = side_of(c);
                        let k = &g.kinds[kind_of(c)];
                        if k.exposed != 0 && reach.reaches(g, 1 - s, sq) && !reach.reaches(g, s, sq) {
                            score[s] -= k.exposed;
                        }
                    }
                }
                if threats {
                    // The mover's pieces the other side could take: each is played out below.
                    for &sq in &g.on_board {
                        let c = b.cells[sq];
                        if c != EMPTY && side_of(c) == me && !g.kinds[kind_of(c)].royal && reach.reaches(g, 1 - me, sq)
                            && n_threatened < threatened.len()
                        {
                            threatened[n_threatened] = sq as u16;
                            n_threatened += 1;
                        }
                    }
                }
                if any_beyond {
                    let counted = beyond_the_horizon(g, b, &reach);
                    for side in 0..2 {
                        let worth: f32 = (0..BEYOND).map(|i| g.beyond[i] * counted[side][i]).sum();
                        score[side] += worth.round() as i32;
                    }
                }
            });
        }
        let mut second_loss = 0;
        if n_threatened >= 2 {
            let mut scratch = std::mem::take(&mut self.scratch);
            let (mut most, mut next) = (0, 0);
            for &sq in &threatened[..n_threatened] {
                let Some(at) = self.least_taker(&self.b.cells, sq as usize, 1 - me) else { continue };
                let take = Move { from: at as u16, to: sq, taken_at: sq, ..Move::null() };
                let lost = self.exchange(&take, &mut scratch);
                if lost > most {
                    next = most;
                    most = lost;
                } else if lost > next {
                    next = lost;
                }
            }
            self.scratch = scratch;
            second_loss = (next as f64 * g.habits.double_threats) as i32;
        }
        score[me] - score[1 - me] + g.tempo + self.learned_judgement() - second_loss
    }

    /// Which (kind, the mover's or not, square in the mover's frame) each piece is: the learned judgement's inputs.
    fn cells_seen_by_the_mover(&self) -> Vec<u16> {
        let g = self.g;
        let me = self.b.turn;
        let squares = (g.rows * g.cols) as usize;
        let mut seen = Vec::with_capacity(32);
        for &sq in &g.on_board {
            let c = self.b.cells[sq];
            if c == EMPTY {
                continue;
            }
            let rel = (side_of(c) != me) as usize;
            let (r, col) = g.rc(sq);
            let row = if me == 0 { r } else { g.rows - 1 - r };
            seen.push(((kind_of(c) * 2 + rel) * squares + (row * g.cols + col) as usize) as u16);
        }
        seen
    }

    /// Her learned judgement of the position for the side to move. While her search keeps the line (Board::keeping),
    /// the layer is brought forward from the nearest position before it whose layer was worked out, by what each move
    /// since changed; otherwise, and where the layer also weighs how far pieces stand from the royal ones (which every
    /// royal move changes throughout), it is worked out afresh. Either way the sums are whole thousandths, so the two
    /// agree exactly.
    fn learned_judgement(&mut self) -> i32 {
        let g = self.g;
        let Some(l) = &g.learned else { return 0 };
        if !l.around.is_empty() || !self.b.keeping || self.b.line.is_empty() {
            return self.learned_judgement_afresh();
        }
        let both = 2 * l.hidden;
        let top = self.b.line.len() - 1;
        if self.b.kept_layer.len() < (top + 1) * both {
            self.b.kept_layer.resize((top + 1) * both, 0);
        }
        for p in 0..2 {
            // The other side's view is brought forward only where it is read.
            if p == self.b.turn || l.sides == 2 {
                self.bring_forward(l, top, p);
            }
        }
        let me = self.b.turn;
        let counted = self.b.standing * l.hidden;
        if l.second > 0 {
            let at = |side: usize| top * both + side * l.hidden;
            let (mine, theirs) = (at(me), at(1 - me));
            let sum = weighed_above(l, [&self.b.kept_layer[mine..mine + l.hidden],
                                        &self.b.kept_layer[theirs..theirs + l.hidden]],
                                    l.count.get(counted..counted + l.hidden));
            let kept = learned_out(l, sum);
            debug_assert_eq!(kept, self.learned_judgement_afresh(), "a learned layer brought forward and one afresh");
            return kept;
        }
        let view = |out: &[f32], side: usize| {
            let at = top * both + side * l.hidden;
            let h = &self.b.kept_layer[at..at + l.hidden];
            match l.count.get(counted..counted + l.hidden) {
                Some(more) => weighed_with(out, h, more),
                None => weighed(out, h),
            }
        };
        let mut sum = view(&l.out, me);
        if !l.across.is_empty() {
            sum += view(&l.across, 1 - me);
        }
        let kept = learned_out(l, sum);
        debug_assert_eq!(kept, self.learned_judgement_afresh(), "a learned layer brought forward and one afresh");
        kept
    }

    /// The learned layer of the position at the end of the line, as side ``p`` sees it, from the nearest position before
    /// it that was worked out as that side sees it.
    fn bring_forward(&mut self, l: &Learned, top: usize, p: usize) {
        if self.b.line[top].worked_out[p] {
            return;
        }
        let g = self.g;
        let both = 2 * l.hidden;
        let of = |i: usize| i * both + p * l.hidden..i * both + (p + 1) * l.hidden;
        // A layer is brought forward only from a position seen from the same zone: every row is another zone's before.
        let zone = self.b.line[top].zone[p];
        let mut from = top;
        while !self.b.line[from].worked_out[p] && from > 0 && top - from < BROUGHT_FORWARD_AT_MOST
            && self.b.line[from - 1].zone[p] == zone
        {
            from -= 1;
        }
        let zone = zone as usize;
        if !self.b.line[from].worked_out[p] {
            // Nothing worked out near enough before it: this position's layer afresh, from the pieces standing.
            let Board { cells, kept_layer, by_code, .. } = &mut self.b;
            let layer = &mut kept_layer[of(top)];
            layer.copy_from_slice(&l.first_bias);
            if l.counted_up_to > 0 {
                kinds_counted_added(l, by_code, p, layer);
            }
            for &sq in &g.on_board {
                if cells[sq] != EMPTY {
                    for (h, w) in layer.iter_mut().zip(row_of(g, l, p, sq, cells[sq], zone)) {
                        *h += w;
                    }
                }
            }
            self.b.line[top].worked_out[p] = true;
            return;
        }
        // How many of each code stood at ``from``, where the layer weighs it: as many as stand now, less what each move
        // since changed. A move changes them where it takes a piece or one changes kind, and the rows for what a code
        // went from and to are then swapped.
        let mut counts = [0i32; CODES_COUNTED_AT_MOST];
        if l.counted_up_to > 0 {
            for (c, &n) in self.b.by_code.iter().enumerate() {
                counts[c] = n as i32;
            }
            for i in from + 1..=top {
                let changed = &self.b.line[i];
                for n in 0..changed.n as usize {
                    counts[changed.pieces[n] as usize] -= changed.signs[n] as i32;
                }
            }
        }
        for i in from + 1..=top {
            let changed = self.b.line[i];
            let (before, after) = self.b.kept_layer.split_at_mut(i * both);
            let (before, layer) = (&before[of(i - 1)], &mut after[p * l.hidden..(p + 1) * l.hidden]);
            let row = |n: usize| row_of(g, l, p, changed.squares[n] as usize, changed.pieces[n], zone);
            // A plain move and a plain take, one pass over the layer each: they are nearly all there are.
            match (changed.n, changed.signs[0], changed.signs[1], changed.signs[2]) {
                (2, -1, 1, _) => {
                    for (((h, b), gone), come) in layer.iter_mut().zip(before).zip(row(0)).zip(row(1)) {
                        *h = b - gone + come;
                    }
                }
                (3, -1, -1, 1) => {
                    for ((((h, b), gone), taken), come) in layer.iter_mut().zip(before).zip(row(0)).zip(row(1)).zip(row(2)) {
                        *h = b - gone - taken + come;
                    }
                }
                _ => {
                    layer.copy_from_slice(before);
                    for n in 0..changed.n as usize {
                        let sign = changed.signs[n] as i32;
                        for (h, w) in layer.iter_mut().zip(row(n)) {
                            *h += sign * w;
                        }
                    }
                }
            }
            if l.counted_up_to > 0 {
                for n in 0..changed.n as usize {
                    let c = changed.pieces[n];
                    if changed.pieces[..n].contains(&c) {
                        continue;
                    }
                    let went: i32 = (n..changed.n as usize).filter(|&k| changed.pieces[k] == c)
                        .map(|k| changed.signs[k] as i32).sum();
                    let was = counts[c as usize];
                    counts[c as usize] += went;
                    if went != 0 {
                        for ((h, gone), come) in layer.iter_mut().zip(counted_row(l, c, was, p))
                            .zip(counted_row(l, c, was + went, p)) {
                            *h += come - gone;
                        }
                    }
                }
            }
            self.b.line[i].worked_out[p] = true;
        }
    }

    /// Her learned judgement of the position, every piece added afresh.
    fn learned_judgement_afresh(&self) -> i32 {
        let Some(l) = &self.g.learned else { return 0 };
        if l.second > 0 {
            let mine = self.seen_afresh(l, self.b.turn);
            let theirs = if l.sides == 2 { self.seen_afresh(l, 1 - self.b.turn) } else { [0i32; HIDDEN_AT_MOST] };
            return learned_out(l, weighed_above(l, [&mine[..l.hidden], &theirs[..l.hidden]], None));
        }
        let mut sum = weighed(&l.out, &self.seen_afresh(l, self.b.turn));
        if !l.across.is_empty() {
            sum += weighed(&l.across, &self.seen_afresh(l, 1 - self.b.turn));
        }
        learned_out(l, sum)
    }

    /// The rows for how many of each kind side ``p`` has and the other side has, added to ``into``.
    fn add_kinds_counted(&self, l: &Learned, p: usize, into: &mut [i32]) {
        kinds_counted_added(l, &self.b.by_code, p, into);
    }

    /// The hidden layer before its rectifier as ``me`` sees the position, every piece added afresh.
    fn seen_afresh(&self, l: &Learned, me: usize) -> [i32; HIDDEN_AT_MOST] {
        let g = self.g;
        let mut h = [0i32; HIDDEN_AT_MOST];
        h[..l.hidden].copy_from_slice(&l.first_bias);
        let mut standing = 0usize;
        let zone = self.b.zone(g, me);
        for &sq in &g.on_board {
            let c = self.b.cells[sq];
            if c == EMPTY {
                continue;
            }
            standing += 1;
            for (x, w) in h.iter_mut().zip(row_of(g, l, me, sq, c, zone)) {
                *x += w;
            }
        }
        // How many pieces stand, as one more input.
        let at = standing * l.hidden;
        if at + l.hidden <= l.count.len() {
            for j in 0..l.hidden {
                h[j] += l.count[at + j];
            }
        }
        // How many of each kind each side has.
        if l.counted_up_to > 0 {
            self.add_kinds_counted(l, me, &mut h);
        }
        // How far each piece stands from each side's royal pieces, in steps of one square any way.
        if !l.around.is_empty() {
            let span = g.rows.max(g.cols) as usize;
            for whose in 0..2usize {
                let side = if whose == 0 { me } else { 1 - me };
                for royal in self.b.royals(g, side) {
                    let (rr, rc) = g.rc(royal);
                    for &sq in &g.on_board {
                        let c = self.b.cells[sq];
                        if c == EMPTY {
                            continue;
                        }
                        let rel = (side_of(c) != me) as usize;
                        let (r, col) = g.rc(sq);
                        let steps = (r - rr).abs().max((col - rc).abs()) as usize;
                        let at = (((kind_of(c) * 2 + rel) * 2 + whose) * span + steps) * l.hidden;
                        let w = &l.around[at..at + l.hidden];
                        for j in 0..l.hidden {
                            h[j] += w[j];
                        }
                    }
                }
            }
        }
        h
    }

    fn worth_of(&self, c: u8) -> i32 {
        if c == EMPTY || c == OFF {
            0
        } else {
            self.g.kinds[kind_of(c)].worth.max(1)
        }
    }

    /// What an ending worked out to the end says this position comes to for the side to move: a win or a loss in so
    /// many plies, scored as one found by looking, or nought where neither side can force one. None where no ending
    /// held has these pieces.
    fn known_ending(&self, ply: usize) -> Option<i32> {
        let g = self.g;
        g.endings.as_ref()?;
        if self.b.standing > g.endings_most || self.b.standing > PIECES_AT_MOST || self.b.passable.is_some() {
            return None;
        }
        for &sq in &g.on_board {
            let c = self.b.cells[sq];
            if c != EMPTY {
                let (row, _) = g.rc(sq);
                if g.unmoved_home_rows.contains(&(side_of(c), kind_of(c), row)) {
                    return None;
                }
                if self.b.unmoved[sq] {
                    let kind = &g.kinds[kind_of(c)];
                    if kind.steps.iter().any(|step| step.only_unmoved)
                        || kind.crosses_with.is_some_and(|partner| {
                            g.on_board.iter().any(|&square| {
                                square != sq && self.b.unmoved[square]
                                    && self.b.cells[square] == code(partner as usize, side_of(c))
                            })
                        })
                    {
                        return None;
                    }
                }
            }
        }
        let v = held_value(g, &self.b)?;
        if v == 0 {
            return Some(0);
        }
        let distance = v.unsigned_abs() as i32 - 1;
        if distance > 0 && g.count_to_draw > 0
            && self.b.count.saturating_add(distance - 1) >= g.count_to_draw
        {
            return None;
        }
        if distance > 0 && g.repeats_to_draw > 0 {
            let threshold = (g.repeats_to_draw - 1) as usize;
            if threshold == 0 {
                return None;
            }
            let history = &self.b.history[self.b.history.len().saturating_sub(self.b.count as usize)..];
            if history.len() >= threshold {
                // The winning policy strictly decreases distance. Only repetition
                // against the history already on the board can draw that line.
                let mut occurrences = HashMap::new();
                for &position in history {
                    if (distance > 1 || position == self.b.hash)
                        && *occurrences.entry(position).and_modify(|count| *count += 1).or_insert(1) >= threshold
                    {
                        return None;
                    }
                }
            }
        }
        let plies = distance + ply as i32;
        let winner = if v > 0 { 0 } else { 1 };
        Some(if winner == self.b.turn { MATE - plies } else { -(MATE - plies) })
    }

    /// What taking with ``m`` comes to once both sides have taken back on its square while it pays them, each with
    /// the least worth piece that can, in the worth of kinds. A piece behind another on a line it takes along joins in
    /// when the one in front has gone, and a royal piece takes only where nothing can take it back. A move that is not
    /// one plain take or plain move, or a game whose pieces take over, is worth what it takes. A quiet move comes to
    /// what the piece moved is lost for, where it is.
    fn exchange(&self, m: &Move, cells: &mut Vec<u8>) -> i32 {
        let g = self.g;
        let to = m.to as usize;
        let victim = if m.taken_at == NONE { EMPTY } else { self.b.cells[m.taken_at as usize] };
        if (m.taken_at != NONE && m.taken_at as usize != to) || m.becomes != 0 || m.n_more > 0
            || m.partner_from != NONE || !g.taking_over.is_empty()
        {
            return self.worth_of(victim);
        }
        if let Some(lines) = &g.lines {
            let found = self.exchange_by_lines(lines, m, victim);
            debug_assert_eq!(found, self.exchange_by_cells(m, victim, cells), "an exchange counted by lines and by cells");
            return found;
        }
        self.exchange_by_cells(m, victim, cells)
    }

    /// The exchange on ``m``'s square counted off the lines: the pieces that have taken are let go of as bits, and what
    /// stood behind one along a line is then the first piece back along it.
    fn exchange_by_lines(&self, lines: &Lines, m: &Move, victim: u8) -> i32 {
        let g = self.g;
        let b = &self.b;
        let at = g.place[m.to as usize] as usize;
        let mut gain = [0i32; 48];
        gain[0] = self.worth_of(victim);
        let mut on_it = b.cells[m.from as usize];
        let mut gone = 1u64 << g.place[m.from as usize];
        let mut side = 1 - side_of(on_it);
        let mut d = 0;
        while d + 1 < gain.len() {
            let Some(x) = self.least_taker_by_lines(lines, at, side, gone) else { break };
            let taker = b.cells[g.on_board[x]];
            if g.kinds[kind_of(taker)].royal && self.least_taker_by_lines(lines, at, 1 - side, gone | 1u64 << x).is_some() {
                break;
            }
            d += 1;
            gain[d] = self.worth_of(on_it) - gain[d - 1];
            if (-gain[d - 1]).max(gain[d]) < 0 {
                break;
            }
            gone |= 1u64 << x;
            on_it = taker;
            side = 1 - side;
        }
        while d > 0 {
            gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
            d -= 1;
        }
        gain[0]
    }

    /// The place of the least worth piece of ``by`` that could take on the place ``at``, the pieces ``gone`` let go of.
    fn least_taker_by_lines(&self, lines: &Lines, at: usize, by: usize, gone: u64) -> Option<usize> {
        let g = self.g;
        let b = &self.b;
        let all = (b.occ[0] | b.occ[1]) & !gone;
        let theirs = b.occ[by] & !gone;
        let wary = by == b.wary;
        let mut best: Option<(i32, usize)> = None;
        let mut consider = |worth: i32, x: usize| {
            if best.map_or(true, |(w, _)| worth < w) {
                best = Some((worth, x));
            }
        };
        for (c, sure, unsure) in &lines.leaps[by] {
            let from = (if wary { sure[at] } else { sure[at] | unsure[at] }) & b.occ_code[*c as usize] & !gone;
            if from != 0 {
                consider(self.worth_of(*c), from.trailing_zeros() as usize);
            }
        }
        let (now, unmoved) = if wary {
            (TAKES_SURE, TAKES_SURE_UNMOVED)
        } else {
            (TAKES_SURE | TAKES_UNSURE, TAKES_SURE_UNMOVED | TAKES_UNSURE_UNMOVED)
        };
        for (line, how) in &lines.takers[by] {
            let back = lines.back[*line as usize] as usize;
            let seen = lines.ahead[back * 64 + at] & all;
            if seen == 0 {
                continue;
            }
            let first = if lines.rising[back] { seen.trailing_zeros() } else { 63 - seen.leading_zeros() } as usize;
            if theirs >> first & 1 == 0 {
                continue;
            }
            let x = g.on_board[first];
            let c = b.cells[x];
            let way = how[kind_of(c)];
            if way & now != 0 || (way & unmoved != 0 && b.unmoved[x]) {
                consider(self.worth_of(c), first);
            }
        }
        best.map(|(_, x)| x)
    }

    fn exchange_by_cells(&self, m: &Move, victim: u8, cells: &mut Vec<u8>) -> i32 {
        let g = self.g;
        let to = m.to as usize;
        cells.clear();
        cells.extend_from_slice(&self.b.cells);
        let mut gain = [0i32; 48];
        gain[0] = self.worth_of(victim);
        let mut on_it = cells[m.from as usize];
        cells[m.from as usize] = EMPTY;
        let mut side = 1 - side_of(on_it);
        let mut d = 0;
        while d + 1 < gain.len() {
            let Some(at) = self.least_taker(cells, to, side) else { break };
            let taker = cells[at];
            if g.kinds[kind_of(taker)].royal {
                cells[at] = EMPTY;
                let answered = self.least_taker(cells, to, 1 - side).is_some();
                cells[at] = taker;
                if answered {
                    break;
                }
            }
            d += 1;
            gain[d] = self.worth_of(on_it) - gain[d - 1];
            if (-gain[d - 1]).max(gain[d]) < 0 {
                break;
            }
            cells[at] = EMPTY;
            on_it = taker;
            side = 1 - side;
        }
        while d > 0 {
            gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
            d -= 1;
        }
        gain[0]
    }

    /// The square of the least worth piece of ``by`` that could take on ``sq`` in ``cells``.
    fn least_taker(&self, cells: &[u8], sq: usize, by: usize) -> Option<usize> {
        let g = self.g;
        let wary = by == self.b.wary;
        let mut best: Option<(i32, usize)> = None;
        for ray in &g.rays[by] {
            let mut t = sq as i32 - ray.d;
            let mut n = 1;
            loop {
                let c = cells[t as usize];
                if c == OFF {
                    break;
                }
                if c != EMPTY {
                    if side_of(c) == by {
                        let r = &ray.reach[kind_of(c)];
                        let mut far = if wary { r[0] } else { r[1] };
                        if self.b.unmoved[t as usize] {
                            far = far.max(if wary { r[2] } else { r[3] });
                        }
                        if n <= far {
                            let worth = self.worth_of(c);
                            if best.map_or(true, |(w, _)| worth < w) {
                                best = Some((worth, t as usize));
                            }
                        }
                    }
                    break;
                }
                if n >= ray.farthest {
                    break;
                }
                t -= ray.d;
                n += 1;
            }
        }
        best.map(|(_, at)| at)
    }

    /// Where in `follow` the answer ``m`` to the move made at the ply before stands; None where there is no such move
    /// or no history of answers.
    fn follow_at(&self, m: &Move, ply: usize) -> Option<usize> {
        self.follow_after(m, ply, 1)
    }

    /// The same for the move made ``back`` plies before: two is the side's own last move.
    fn follow_after(&self, m: &Move, ply: usize, back: usize) -> Option<usize> {
        if self.follow.is_empty() || ply < back || ply > MAX_PLY {
            return None;
        }
        let p = self.played[ply - back];
        if p == Move::null() {
            return None;
        }
        let g = self.g;
        let squares = g.on_board.len();
        let span = (1 + 2 * g.kinds.len()) * squares;
        let (before, after) = (g.place[p.to as usize], g.place[m.to as usize]);
        if before == NONE || after == NONE {
            return None;
        }
        let arrived = self.b.cells[p.to as usize] as usize * squares + before as usize;
        let answer = self.b.cells[m.from as usize] as usize * squares + after as usize;
        Some(arrived * span + answer)
    }

    /// Where in `history` the move of the side to move stands.
    fn moves_at(&self, m: &Move) -> usize {
        m.from as usize * self.g.size + m.to as usize
    }

    /// An empty list of moves to fill: one given back, or a new one.
    #[inline(always)]
    fn a_list(&mut self) -> Vec<Move> {
        self.spare.pop().unwrap_or_else(|| Vec::with_capacity(64))
    }

    /// A list of moves done with, kept to be filled again.
    #[inline(always)]
    fn give_back(&mut self, mut list: Vec<Move>) {
        list.clear();
        self.spare.push(list);
    }

    /// Where in `takes_history` the take ``m`` stands, asked before it is made; None for a move that takes nothing.
    #[inline(always)]
    fn takes_at(&self, m: &Move) -> Option<usize> {
        if self.takes_history.is_empty() || m.taken_at == NONE {
            return None;
        }
        let taken = self.b.cells[m.taken_at as usize];
        if taken == EMPTY {
            return None;
        }
        Some((self.b.cells[m.from as usize] as usize * self.g.size + m.to as usize) * self.g.kinds.len() + kind_of(taken))
    }

    /// Where in `arranged_history` the quiet move ``m`` stands, asked before it is made.
    #[inline(always)]
    fn arranged_at(&self, m: &Move) -> Option<usize> {
        if self.arranged_history.is_empty() {
            return None;
        }
        let at = self.b.stands(self.g).arranged as usize & (ARRANGED_HISTORIES - 1);
        Some((at * (1 + 2 * self.g.kinds.len()) + self.b.cells[m.from as usize] as usize) * self.g.size + m.to as usize)
    }

    /// What is known of how a quiet move does: in itself, as an answer to the other side's last move, after the
    /// side's own, as an answer to the moves before those, and where the commonest kind's pieces stand as now.
    fn does_well(&self, m: &Move, ply: usize) -> f64 {
        let h = &self.g.habits;
        let after = |back: usize, weight: f64| {
            if weight > 0.0 { self.follow_after(m, ply, back).map_or(0.0, |at| self.follow[at] as f64 * weight) } else { 0.0 }
        };
        let arranged = self.arranged_at(m).map_or(0.0, |at| self.arranged_history[at] as f64 * h.history_by_arrangement);
        self.history[self.moves_at(m)] as f64 + after(1, h.follow_up) + after(2, h.own_follow_up)
            + after(3, h.follow_further) + after(4, h.follow_further) + arranged
    }

    /// One history moved by what a move just did, ``well`` or not, at ``depth``.
    fn learned(kept: i32, well: bool, depth: i32, settles: f64) -> i32 {
        let by = depth * depth;
        if settles <= 0.0 {
            return if well { (kept + by).min(1 << 20) } else { (kept - by).max(-(1 << 20)) };
        }
        let most = settles as i64;
        let by = (16 * by as i64).min(most / 8) * if well { 1 } else { -1 };
        (kept as i64 + by - kept as i64 * by.abs() / most) as i32
    }

    /// Whether taking with ``m`` loses once both sides have taken back on its square. A take of a piece worth as
    /// much as the one taking cannot: the worst that can follow is losing the taker for what it took.
    fn loses(&self, m: &Move, scratch: &mut Vec<u8>) -> bool {
        if m.taken_at == NONE || m.becomes != 0 {
            return false;
        }
        if self.worth_of(self.b.cells[m.taken_at as usize]) >= self.worth_of(self.b.cells[m.from as usize]) {
            return false;
        }
        self.exchange(m, scratch) < 0
    }

    fn order(&mut self, moves: &mut [Move], best: Option<u32>, ply: usize) {
        let mut keyed = std::mem::take(&mut self.keyed);
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut losing = std::mem::take(&mut self.losing_listed);
        losing.clear();
        losing.resize(moves.len(), false);
        let exchanges = self.g.habits.weighs_exchanges > 0.0;
        keyed.clear();
        keyed.extend(moves.iter().enumerate().map(|(i, &m)| {
                let key: i64 = if best.is_some() && packed(&m) == best {
                    1 << 40
                } else if m.taken_at != NONE {
                    let learned = self.takes_at(&m)
                        .map_or(0, |at| (self.takes_history[at] as f64 * self.g.habits.takes_learned) as i64);
                    let victim = self.worth_of(self.b.cells[m.taken_at as usize]) as i64 * 64 + learned;
                    let attacker = self.worth_of(self.b.cells[m.from as usize]) as i64;
                    let lost = exchanges && self.loses(&m, &mut scratch);
                    losing[i] = lost;
                    if lost {
                        // A take that loses once the square is fought over comes after the quiet moves.
                        -(1 << 30) + victim - attacker / 16
                    } else {
                        (1 << 30) + victim - attacker / 16
                    }
                } else if m.becomes != 0 {
                    (1 << 30) + self.g.kinds[(m.becomes - 1) as usize].worth as i64 * 64
                } else if ply < MAX_PLY && self.killers[ply][0] == m {
                    1 << 29
                } else if ply < MAX_PLY && self.killers[ply][1] == m {
                    (1 << 29) - 1
                } else if ply > 0 && ply < MAX_PLY && {
                    // The answer that last refuted the move just made, tried after the killers.
                    let p = self.played[ply - 1];
                    p != Move::null() && self.counter[p.from as usize * self.g.size + p.to as usize] == m
                } {
                    (1 << 29) - 2
                } else {
                    self.does_well(&m, ply) as i64
                };
                (((1i64 << 41) - key) as u64) << 16 | i as u64
            }));
        // Highest key first, and among equal keys the order they were listed in: a stable sort's order, sorted as one
        // word a move, how far its key falls short of any there can be and then its place, in a buffer the searcher
        // keeps.
        keyed.sort_unstable();
        let mut listed = std::mem::take(&mut self.listed);
        listed.clear();
        listed.extend_from_slice(moves);
        for (i, &at) in keyed.iter().enumerate() {
            moves[i] = listed[(at & 0xFFFF) as usize];
        }
        // Which of the moves, in the order they are now in, are takes that lose: asked once, here.
        if ply < self.losing.len() {
            let mut flags = std::mem::take(&mut self.losing[ply]);
            flags.clear();
            flags.resize(moves.len(), false);
            for (i, &at) in keyed.iter().enumerate() {
                flags[i] = losing[(at & 0xFFFF) as usize];
            }
            self.losing[ply] = flags;
        }
        self.losing_listed = losing;
        self.listed = listed;
        self.keyed = keyed;
        self.scratch = scratch;
    }

    fn time_up(&mut self) -> bool {
        if self.nodes & 1023 == 0
            && (self.started.elapsed().as_secs_f64() > self.seconds
                || (self.max_nodes > 0 && self.nodes > self.max_nodes)
                || self.halt.is_some_and(|h| h.load(Ordering::Relaxed)))
        {
            self.stop = true;
        }
        self.stop
    }

    /// A position's worth past the horizon of a look: her judgement of it where she may stand on it, or the best of
    /// the takes, and at the horizon itself (``at_the_horizon``) also of the moves that leave the other side's royal
    /// piece attacked. A move like that leaves them only its answers, so where it leads is decided by them and not by
    /// how the position looks: a look that stops before them misses what it forces.
    /// Measured 23 November 2026 against Stockfish held to depth 5 at 0.2 s a move, 40 games on each of four seeds:
    /// 0.438, 0.525, 0.425 and 0.450 with these followed, 0.388, 0.463, 0.412 and 0.412 without.
    /// Whether the side to move stands attacked, from the move that made the position where it was found then.
    fn stands_checked(&self, ply: usize) -> bool {
        let (position, checked) = self.checks_told[ply];
        if position != self.b.hash || position == 0 {
            return self.b.in_check(self.g, self.b.turn);
        }
        debug_assert_eq!(checked, self.b.in_check(self.g, self.b.turn), "check as the move before found it");
        checked
    }

    fn quiesce_from(&mut self, alpha: i32, beta: i32, ply: usize, at_the_horizon: bool) -> i32 {
        self.quiesce_inner(alpha, beta, ply, at_the_horizon)
    }

    fn quiesce(&mut self, alpha: i32, beta: i32, ply: usize) -> i32 {
        self.quiesce_inner(alpha, beta, ply, false)
    }

    fn quiesce_inner(&mut self, alpha: i32, beta: i32, ply: usize, with_checks: bool) -> i32 {
        let found = self.quiesce_looked(alpha, beta, ply, with_checks);
        if self.g.habits.keeps_the_horizon > 0.0 && !self.stop && found.abs() < INF {
            let entry = self.tt.found(self.b.hash);
            let depth = self.depth_past_the_horizon(with_checks);
            if entry.key != self.b.hash || entry.depth <= depth {
                let flag = if found >= beta { 1 } else if found <= alpha { 2 } else { 0 };
                let mut stored = found;
                if stored > MATE - 1000 {
                    stored += ply as i32;
                } else if stored < -MATE + 1000 {
                    stored -= ply as i32;
                }
                self.tt.keep(Entry { key: self.b.hash, depth, flag, score: stored,
                                     best: if self.g.habits.hints_the_horizon > 0.0 { self.best_past } else { None },
                                     look: 0, on_line: false });
            }
        }
        found
    }

    /// How deep a look past the horizon is, as the table counts it: one that asked about quiet moves that attack their
    /// royal piece is worth more than one that asked about takes alone, and stands in for it, and not the other way.
    fn depth_past_the_horizon(&self, with_checks: bool) -> i8 {
        if with_checks || self.g.habits.checks_at_the_horizon <= 0.0 { 0 } else { -1 }
    }

    fn quiesce_looked(&mut self, mut alpha: i32, beta: i32, ply: usize, with_checks: bool) -> i32 {
        self.nodes += 1;
        self.acc.qnodes += 1;
        self.acc.seldepth = self.acc.seldepth.max(ply);
        self.best_past = None;
        if self.time_up() {
            return 0;
        }
        let mut hint = None;
        {
            // What a search of this position already found, where it settles the bound.
            let entry = self.tt.found(self.b.hash);
            if entry.key == self.b.hash && self.g.habits.hints_the_horizon > 0.0 {
                hint = entry.best;
            }
            if entry.key == self.b.hash && entry.depth >= self.depth_past_the_horizon(with_checks) {
                let mut s = entry.score;
                if s > MATE - 1000 {
                    s -= ply as i32;
                } else if s < -MATE + 1000 {
                    s += ply as i32;
                }
                let settles = match entry.flag {
                    0 => true,
                    1 => s >= beta,
                    2 => s <= alpha,
                    _ => false,
                };
                if settles {
                    self.acc.tt_hits += 1;
                    return s;
                }
            }
        }
        if self.g.arrival_wins && self.b.arrived(self.g, 1 - self.b.turn) {
            return -MATE + ply as i32;
        }
        let ends = self.g.habits.ends_past_the_horizon > 0.0;
        if ply > 0 {
            // As in the search: a position repeated, or counted out, is drawn wherever the look meets it.
            if ends {
                match self.repeating_here(ply) {
                    Repeating::Drawn => return self.drawn(),
                    Repeating::Could => {
                        return self.as_the_other_side_would(alpha, beta, ply,
                                                            |s, a, b| s.quiesce_looked(a, b, ply, with_checks));
                    }
                    Repeating::No => {}
                }
                if self.g.count_to_draw > 0 && self.b.count >= self.g.count_to_draw {
                    return self.drawn();
                }
            }
            if let Some(known) = self.known_ending(ply) {
                return known;
            }
        }
        let side = self.b.turn;
        let checked = self.stands_checked(ply);
        let mut stand = -INF;
        if !checked {
            stand = self.judged().0;
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
        }
        if ply >= MAX_PLY - 1 {
            return alpha;
        }
        let mut moves = self.a_list();
        // At the horizon, every move is generated so that the quiet ones that attack their royal piece can be found.
        let unit = self.g.margin.load(Ordering::Relaxed);
        let asked = self.g.habits.checks_at_the_horizon;
        let checks_too = with_checks && !checked && asked > 0.0 && self.g.kinds.iter().any(|k| k.royal)
            && (unit <= 0 || stand as f64 + asked * unit as f64 >= alpha as f64);
        // Whether their royal piece already stands attacked: only where the search began, for a position reached by a
        // move she let stand never has it (a turn is passed only out of check). Each move then asks only about the
        // lines it changed.
        let theirs_checked = checks_too && ply == 0 && self.b.in_check(self.g, 1 - side);
        self.b.possible(self.g, &mut moves, !checked && !checks_too);
        self.order(&mut moves, hint, ply);
        let mut best_move = None;
        let mut any = false;
        let mut legal_seen = false;
        let mut best = if checked { -MATE + ply as i32 } else { alpha };
        let exchanges = self.g.habits.weighs_exchanges > 0.0;
        for i in 0..moves.len() {
            let m = moves[i];
            let quiet = m.taken_at == NONE && m.becomes == 0;
            // A take that would leave her short of the bound even with what it takes and two margins cannot raise the
            // bound: not looked at.
            if !checked && unit > 0 && m.becomes == 0 && m.taken_at != NONE
                && stand + self.worth_of(self.b.cells[m.taken_at as usize]) + ((self.g.habits.take_margins * unit as f64) as i32) < alpha
            {
                continue;
            }
            // A take that loses once both sides have taken back on its square is not looked at past the horizon.
            if !checked && exchanges && self.losing[ply].get(i).copied().unwrap_or(false) {
                continue;
            }
            let u = self.b.make(self.g, m);
            self.tt.bring_near(self.b.hash);
            if self.b.attacked_after(self.g, side, &m, checked, u.royal) {
                self.b.unmake(self.g, u);
                continue;
            }
            legal_seen = true;
            if checks_too && quiet && !self.b.attacked_after(self.g, 1 - side, &m, theirs_checked, u.royal) {
                // A quiet move that forces nothing is past the horizon as before.
                self.b.unmake(self.g, u);
                continue;
            }
            any = true;
            let score = -self.quiesce(-beta, -alpha, ply + 1);
            self.b.unmake(self.g, u);
            if self.stop {
                return 0;
            }
            if score > best {
                best = score;
            }
            if score > alpha {
                alpha = score;
                best_move = packed(&m);
                if alpha >= beta {
                    break;
                }
            }
        }
        self.give_back(moves);
        self.best_past = best_move;
        if checked && !any {
            return -MATE + ply as i32;
        }
        // A side left no move is not judged as it stands: by the rules it has lost, or drawn. At the horizon, where
        // the look begins past it, a side with no move among those it made is asked whether it has any at all, the
        // ones passed over unmade and the ones not listed among takes included.
        if ends && with_checks && !checked && !legal_seen && !self.has_a_legal_move() {
            return if self.g.no_move_draws { 0 } else { -MATE + ply as i32 };
        }
        best.max(if checked { best } else { alpha }).min(INF)
    }

    /// Whether the side to move has any move its rules allow.
    fn has_a_legal_move(&mut self) -> bool {
        let side = self.b.turn;
        let checked = self.b.in_check(self.g, side);
        let mut moves = self.a_list();
        self.b.possible(self.g, &mut moves, false);
        let mut any = false;
        for &m in &moves {
            let u = self.b.make(self.g, m);
            let illegal = self.b.attacked_after(self.g, side, &m, checked, u.royal);
            self.b.unmake(self.g, u);
            if !illegal {
                any = true;
                break;
            }
        }
        self.give_back(moves);
        any
    }

    fn has_pieces_beyond_irreversible(&self, side: usize) -> bool {
        self.g.on_board.iter().any(|&sq| {
            let c = self.b.cells[sq];
            c != EMPTY && side_of(c) == side && {
                let k = &self.g.kinds[kind_of(c)];
                !k.royal && !k.cannot_go_back
            }
        })
    }

    /// ``past`` says the position is expected to come out past the bound: it was come to by a move thought poor.
    fn search(&mut self, mut depth: i32, mut alpha: i32, beta: i32, ply: usize, null_ok: bool, past: bool) -> i32 {
        self.nodes += 1;
        self.acc.seldepth = self.acc.seldepth.max(ply);
        if self.time_up() {
            return 0;
        }
        let g = self.g;
        if ply > 0 {
            if g.arrival_wins && self.b.arrived(g, 1 - self.b.turn) {
                return -MATE + ply as i32;
            }
            match self.repeating_here(ply) {
                Repeating::Drawn => return self.drawn(),
                Repeating::Could => {
                    return self.as_the_other_side_would(alpha, beta, ply, |s, a, b| s.search(depth, a, b, ply, null_ok, past));
                }
                Repeating::No => {}
            }
            if g.count_to_draw > 0 && self.b.count >= g.count_to_draw {
                return self.drawn();
            }
            if let Some(known) = self.known_ending(ply) {
                return known;
            }
        }
        // No side can be found to win sooner than the next ply allows, nor to lose sooner than this one.
        let beta = if ply > 0 && g.habits.outcome_bounds > 0.0 {
            alpha = alpha.max(-MATE + ply as i32);
            let most = beta.min(MATE - ply as i32 - 1);
            if alpha >= most {
                return alpha;
            }
            most
        } else {
            beta
        };
        if ply > 0 && g.habits.goes_back_draws > 0.0 {
            let draw = self.drawn();
            if alpha < draw && self.b.could_go_back(g) {
                alpha = draw;
                if alpha >= beta {
                    return alpha;
                }
            }
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate();
        }
        let side = self.b.turn;
        let checked = self.stands_checked(ply);
        // In check at the horizon a look goes on whatever the habit: past it a side in check has no quick judgement.
        if checked && (g.habits.check_goes_further > 0.0 || depth <= 0) {
            depth += 1;
        }
        self.extended[ply] = false;
        if depth == 1 && !checked && ply > 0 && g.habits.unsure_extends > 0.0 && !self.extended[ply - 1]
            && (ply < 2 || !self.extended[ply - 2])
        {
            let unit = g.margin.load(Ordering::Relaxed);
            if unit > 0 && self.learned_judgement().abs() as f64 > g.habits.unsure_extends * unit as f64 {
                depth += 1;
                self.extended[ply] = true;
            }
        }
        if depth <= 0 {
            return self.quiesce_from(alpha, beta, ply, true);
        }
        let key = self.b.hash;
        let entry = self.tt.found(key);
        let mut tt_move = None;
        let leaving_out = self.left_out[ply];
        if entry.key == key {
            tt_move = entry.best;
            if ply > 0 && entry.depth as i32 >= depth && leaving_out.is_none() {
                let mut s = entry.score;
                if s > MATE - 1000 {
                    s -= ply as i32;
                } else if s < -MATE + 1000 {
                    s += ply as i32;
                }
                let settles = match entry.flag {
                    0 => true,
                    1 => s >= beta,
                    2 => s <= alpha,
                    _ => false,
                };
                if settles {
                    self.acc.tt_hits += 1;
                    return s;
                }
            }
        }
        let pv_node = beta - alpha > 1;
        let on_line = pv_node || (entry.key == key && entry.on_line);
        self.refuted[ply + 2] = 0;
        let unit = g.margin.load(Ordering::Relaxed);
        let habits = g.habits;
        if tt_move.is_none() && habits.unhinted_from > 0.0 && depth as f64 >= habits.unhinted_from && !checked
            && (pv_node || past) && leaving_out.is_none()
        {
            depth -= 1;
        }
        let (stand, corrected_at) = if !checked && (!pv_node || habits.improving > 0.0) {
            self.judged()
        } else {
            (-INF, usize::MAX)
        };
        let corrected_at = if pv_node { usize::MAX } else { corrected_at };
        self.stands[ply] = stand;
        let judged = stand;
        if habits.told_by_the_last > 0.0 && ply > 0 && leaving_out.is_none() && stand > -INF && self.stands[ply - 1] > -INF {
            let (by, theirs) = (self.shortened[ply - 1], self.stands[ply - 1]);
            if by >= 3 && stand <= -theirs {
                depth += 1;
            } else if by >= 2 && depth >= 2 && stand + theirs > unit * 2 / 5 {
                depth -= 1;
            }
        }
        let improving = habits.improving <= 0.0
            || (stand > -INF && (ply < 2 || self.stands[ply - 2] == -INF || stand > self.stands[ply - 2]));
        let stand = if pv_node {
            -INF
        } else {
            stand
        };
        // A position past the bound by more than a margin for each ply still to look: what those plies could find
        // against it is not worth looking for.
        // Measured 30 November 2026 in her model of chess, 100 paired games each: these margins counted instead from how
        // far her judgement had missed what her looks found at each depth, by pieces standing (98 in 100 of 300 positions
        // from her games), scored 0.435 and 0.417 against these; at 99.5 in 100, 0.415; at 90, 0.338. Ranges read where a
        // look begins understate how far her judgement misses deeper in it, where these cuts are made.
        if !checked && !pv_node && unit > 0 && (depth as f64) <= habits.margin_within && beta.abs() < MATE - 1000 {
            let plies = depth as f64 - if improving { habits.past_margins_improving } else { 0.0 };
            let over = (unit as f64 * habits.past_margins * plies.max(0.0)) as i32;
            if stand - over >= beta {
                return stand - over;
            }
        }
        // Near the end of a look, a position short of the bound by more than two margins a ply is asked only what its
        // takes, and the moves that force, can win back.
        if !checked && !pv_node && unit > 0 && (depth as f64) <= habits.asked_takes_within && alpha.abs() < MATE - 1000
            && stand + ((habits.asked_takes_margins * (unit * depth) as f64) as i32) < alpha
        {
            let q = self.quiesce_from(alpha, alpha + 1, ply, true);
            if self.stop {
                return 0;
            }
            if q <= alpha {
                return q;
            }
        }
        if !checked && null_ok && !pv_node && depth >= 3 && leaving_out.is_none() && self.has_pieces_beyond_irreversible(side) {
            if stand >= beta {
                let above = if habits.passed_turn_margins > 0.0 && unit > 0 {
                    ((stand - beta) as f64 / unit as f64).clamp(0.0, habits.passed_turn_margins)
                } else {
                    0.0
                };
                let r = (habits.passed_turn + depth as f64 / habits.passed_turn_by.max(1.0) + above) as i32;
                if ply < MAX_PLY {
                    self.played[ply] = Move::null();
                }
                let saved = self.b.make_null(g);
                self.shortened[ply] = 0;
                let score = -self.search(depth - 1 - r, -beta, -beta + 1, ply + 1, false, !past);
                self.b.unmake_null(saved);
                if self.stop {
                    return 0;
                }
                if score >= beta && score < MATE - 1000 {
                    return beta;
                }
            }
        }
        // A take that a look four plies shorter finds already past the bound by margins puts the position past it:
        // what the full look would find is not worth looking for. Not where the table already says the position
        // falls short of that at nearly this depth.
        if habits.short_look_cuts_from > 0.0 && !checked && !pv_node && unit > 0 && ply > 0 && leaving_out.is_none()
            && depth as f64 >= habits.short_look_cuts_from && beta.abs() < MATE - 1000
        {
            let above = beta + (habits.short_look_cuts_margins * unit as f64) as i32;
            let table_says_short = entry.key == key && entry.depth as i32 >= depth - 3 && entry.score < above
                && entry.flag != 1;
            if !table_says_short && above < MATE - 1000 {
                let mut takes = Vec::with_capacity(16);
                self.b.possible(g, &mut takes, true);
                self.order(&mut takes, tt_move, ply);
                let mut scratch = std::mem::take(&mut self.scratch);
                for m in takes {
                    if m.taken_at == NONE && m.becomes == 0 {
                        continue;
                    }
                    // A take that, once its square is fought over, cannot lift her from where she stands to the
                    // raised bound is not asked.
                    if stand > -INF && stand + self.exchange(&m, &mut scratch) < above {
                        continue;
                    }
                    let u = self.b.make(g, m);
                    if self.b.attacked_after(g, side, &m, checked, u.royal) {
                        self.b.unmake(self.g, u);
                        continue;
                    }
                    if ply < MAX_PLY {
                        self.played[ply] = m;
                    }
                    self.shortened[ply] = 0;
                    let mut score = -self.quiesce_from(-above, -above + 1, ply + 1, true);
                    if score >= above && !self.stop {
                        score = -self.search(depth - 4, -above, -above + 1, ply + 1, true, !past);
                    }
                    self.b.unmake(self.g, u);
                    if self.stop {
                        self.scratch = scratch;
                        return 0;
                    }
                    if score >= above {
                        self.scratch = scratch;
                        self.acc.short_look_cuts += 1;
                        return score - (above - beta);
                    }
                }
                self.scratch = scratch;
            }
        }
        let mut moves: Vec<Move> = self.a_list();
        let mut losing: Vec<bool> = vec![];
        // The table's move is looked at before any other is listed: where it already passes the bound, none need be.
        let hinted = match tt_move {
            Some(hint) if ply > 0 && leaving_out.is_none() => self.b.the_move(g, hint, &mut moves),
            _ => None,
        };
        let mut all_listed = false;
        let mut next = 0;
        let original_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = None;
        let mut legal = 0;
        let mut quiets_tried: Vec<Move> = self.a_list();
        let mut takes_tried: Vec<Move> = self.a_list();
        let theirs_checked = ply == 0 && self.b.in_check(g, 1 - side);
        // Whether the table's best move alone holds the position: every other move, looked at half as far, falls short
        // of what the table says it is worth.
        let mut singular = None;
        let mut singular_by = 0;
        let mut take_first = false;
        if habits.singular_from > 0.0 && ply > 0 && depth as f64 >= habits.singular_from && leaving_out.is_none()
            && entry.key == key && tt_move.is_some() && (entry.flag == 0 || entry.flag == 1)
            && entry.depth as i32 >= depth - 3 && entry.score.abs() < MATE - 1000 && unit > 0
        {
            let short_of = entry.score - (habits.singular_margins * (unit * depth) as f64 / 64.0) as i32;
            self.left_out[ply] = tt_move;
            let others = self.search((depth - 1) / 2, short_of - 1, short_of, ply, false, past);
            self.left_out[ply] = None;
            if self.stop {
                return 0;
            }
            let twice = habits.far_alone_margins > 0.0 && !pv_node && self.twice_further[ply - 1] < TWICE_FURTHER_AT_MOST
                && others < short_of - (habits.far_alone_margins * unit as f64) as i32;
            if others < short_of {
                singular = tt_move;
                singular_by = 1 + twice as i32;
            } else if habits.others_pass_too > 0.0 && others >= beta && others.abs() < MATE - 1000 {
                return others;
            } else if habits.not_alone_shortens > 0.0 && entry.score >= beta {
                singular = tt_move;
                singular_by = -(habits.not_alone_shortens as i32);
            }
        }
        loop {
            if next == moves.len() {
                if all_listed {
                    break;
                }
                if let (0, Some(hint)) = (next, hinted) {
                    moves.push(hint);
                } else {
                    all_listed = true;
                    moves.clear();
                    self.b.at_root = ply == 0;
                    self.b.possible(g, &mut moves, false);
                    self.b.at_root = false;
                    // The table's move comes first of them all, and has been looked at.
                    self.order(&mut moves, tt_move, ply);
                    if habits.losing_takes_shortened > 0.0 && ply < self.losing.len() {
                        losing.clone_from(&self.losing[ply]);
                    }
                    if next == moves.len() {
                        break;
                    }
                }
            }
            let (listed, m) = (next, moves[next]);
            next += 1;
            take_first |= tt_move.is_some() && packed(&m) == tt_move && m.taken_at != NONE;
            if ply == 0 && self.excluded.contains(&m) {
                continue;
            }
            if leaving_out.is_some() && packed(&m) == leaving_out {
                continue;
            }
            let further = if singular.is_some() && packed(&m) == singular { singular_by } else { 0 };
            self.twice_further[ply] = if ply > 0 { self.twice_further[ply - 1] } else { 0 } + (further > 1) as u8;
            let quiet = m.taken_at == NONE && m.becomes == 0;
            // Asked before the move is made: what is known of it is kept by the pieces as they stand.
            let does_well = if quiet && (habits.history_lengthens_by > 0.0 || habits.history_passes_within > 0.0) {
                self.does_well(&m, ply)
            } else {
                0.0
            };
            // Near the end of a look, a move that could not lift her to the bound, or that comes late and forces
            // nothing, is not looked at: asked before it is made wherever it can be seen then that it forces nothing.
            let may_force = theirs_checked || self.b.could_attack(g, 1 - side, &m);
            // How many plies shorter a late quiet move is looked at. The later a move comes in the order and the deeper
            // the look, the less it is likely to be the one: shortened by both, in proportion to their logarithms.
            let refuted_before = self.refuted[ply + 1] > 2;
            let shortened_by = |legal: i32| {
                let mut r = habits.shorten_from + ln_of(depth) * ln_of(legal) / habits.shorten_by.max(0.1);
                if habits.history_lengthens_by > 0.0 {
                    r -= does_well / habits.history_lengthens_by;
                }
                if past {
                    r += habits.expected_past_shortens;
                }
                if pv_node {
                    r -= habits.best_line_lengthens;
                } else if on_line {
                    r -= habits.once_on_best_line;
                }
                if !improving {
                    r += habits.worsening_shortens;
                }
                if take_first {
                    r += habits.take_first_shortens;
                }
                if refuted_before {
                    r += habits.refuted_at_once_shortens;
                }
                r
            };
            let passed_over = |s: &mut Self, legal: i32| {
                if pv_node || checked || best_score <= -MATE + 1000 {
                    return false;
                }
                let by_what_is_left = habits.cuts_by_what_is_left > 0.0;
                let left = if quiet && by_what_is_left {
                    (depth as f64 - 1.0 - shortened_by(legal).max(0.0)).max(0.0)
                } else {
                    depth as f64
                };
                if quiet {
                    let tried = habits.quiet_tried + (depth * depth) as f64;
                    let late = (depth as f64) <= habits.quiet_tried_within
                        && legal as f64 > if improving { tried } else { tried / 2.0 };
                    let futile = unit > 0 && left <= habits.futile_within
                        && stand + (((habits.futile_base + habits.futile_margins * left) * unit as f64) as i32) <= alpha;
                    let fails = left <= habits.history_passes_within
                        && does_well < -habits.history_fails_by * depth as f64;
                    if late || futile || fails {
                        return true;
                    }
                }
                if unit > 0 && left <= habits.exchange_within && m.becomes == 0 {
                    let most = if quiet {
                        habits.exchange_quiet_margins * unit as f64 * left * left
                    } else {
                        habits.exchange_takes_margins * (unit * depth) as f64
                    };
                    let mut scratch = std::mem::take(&mut s.scratch);
                    let comes_to = s.exchange(&m, &mut scratch);
                    s.scratch = scratch;
                    return (comes_to as f64) < -most;
                }
                false
            };
            // A move passed over unmade counts among those tried, as one made and found legal does.
            let over = legal > 0 && passed_over(self, legal + 1);
            if over && !may_force {
                legal += 1;
                continue;
            }
            let u = self.b.make(g, m);
            self.tt.bring_near(self.b.hash);
            if self.b.attacked_after(g, side, &m, checked, u.royal) {
                self.b.unmake(self.g, u);
                continue;
            }
            legal += 1;
            if ply < MAX_PLY {
                self.played[ply] = m;
            }
            let gives_check = may_force && self.b.attacked_after(g, 1 - side, &m, theirs_checked, u.royal);
            if over && !gives_check {
                self.b.unmake(self.g, u);
                continue;
            }
            self.checks_told[ply + 1] = (self.b.hash, gives_check);
            let looked_before = self.nodes;
            let mut score;
            self.shortened[ply] = 0;
            if legal == 1 {
                score = -self.search(depth - 1 + further, -beta, -alpha, ply + 1, true, !pv_node && !past);
            } else {
                let mut reduction = 0;
                let loses = losing.get(listed).copied().unwrap_or(false);
                if loses && depth >= 3 && legal as f64 > habits.in_full && !checked && !gives_check {
                    reduction = (habits.losing_takes_shortened as i32 + (past && habits.expected_past_shortens > 0.0) as i32)
                        .clamp(0, depth - 2);
                }
                if depth >= 3 && legal as f64 > habits.in_full && quiet && !checked && !gives_check {
                    let least = (habits.history_lengthens_by <= 0.0) as i32;
                    reduction = (shortened_by(legal) as i32).clamp(least, depth - 2);
                }
                self.shortened[ply] = reduction;
                score = -self.search(depth - 1 + further - reduction, -alpha - 1, -alpha, ply + 1, true, reduction > 0 || !past);
                self.shortened[ply] = 0;
                if score > alpha && reduction > 0 {
                    let mut again = 0;
                    if habits.asks_again_by_how_far > 0.0 && unit > 0 {
                        again = (score > best_score + unit / 4 + unit * depth / 100) as i32 - (score < best_score + unit / 24) as i32;
                    }
                    if again >= 0 || reduction > 1 {
                        score = -self.search(depth - 1 + further + again, -alpha - 1, -alpha, ply + 1, true, !past);
                    }
                }
                if score > alpha && score < beta {
                    score = -self.search(depth - 1 + further, -beta, -alpha, ply + 1, true, false);
                }
            }
            self.b.unmake(self.g, u);
            if ply == 0 {
                let looked = self.nodes - looked_before;
                match self.root_effort.iter_mut().find(|e| e.0 == m) {
                    Some(e) => e.1 += looked,
                    None => self.root_effort.push((m, looked)),
                }
            }
            if self.stop {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = Some(m);
            }
            if score > alpha {
                alpha = score;
                if ply == 0 {
                    self.root_found = Some((m, score));
                }
                if alpha >= beta {
                    self.refuted[ply] += 1;
                    if quiet && ply < MAX_PLY {
                        if self.killers[ply][0] != m {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = m;
                        }
                        let settles = habits.history_settles;
                        let at = self.moves_at(&m);
                        let h = &mut self.history[at];
                        *h = if settles > 0.0 { Self::learned(*h, true, depth, settles) } else { *h + depth * depth };
                        if *h > 1 << 20 {
                            for v in self.history.iter_mut() {
                                *v /= 2;
                            }
                        }
                        // The answer that refuted the move before it is tried early after that move next time.
                        if ply > 0 {
                            let p = self.played[ply - 1];
                            if p != Move::null() {
                                self.counter[p.from as usize * g.size + p.to as usize] = m;
                            }
                        }
                        // The quiet moves tried before it and found wanting are tried later next time.
                        for q in &quiets_tried {
                            let at = self.moves_at(q);
                            let h = &mut self.history[at];
                            *h = Self::learned(*h, false, depth, settles);
                        }
                        for q in &quiets_tried {
                            if let Some(at) = self.arranged_at(q) {
                                self.arranged_history[at] = Self::learned(self.arranged_history[at], false, depth, settles);
                            }
                        }
                        if let Some(at) = self.arranged_at(&m) {
                            self.arranged_history[at] = Self::learned(self.arranged_history[at], true, depth, settles);
                        }
                        // And as answers to the move just made, by its piece arriving where it did.
                        if !self.follow.is_empty() {
                            let backs: &[usize] = match (habits.own_follow_up > 0.0, habits.follow_further > 0.0) {
                                (false, false) => &[1],
                                (true, false) => &[1, 2],
                                (false, true) => &[1, 3, 4],
                                (true, true) => &[1, 2, 3, 4],
                            };
                            for &back in backs {
                                if let Some(at) = self.follow_after(&m, ply, back) {
                                    self.follow[at] = Self::learned(self.follow[at], true, depth, settles);
                                }
                                for q in &quiets_tried {
                                    if let Some(at) = self.follow_after(q, ply, back) {
                                        self.follow[at] = Self::learned(self.follow[at], false, depth, settles);
                                    }
                                }
                            }
                        }
                    }
                    // Takes: the one that refuted it is tried earlier next time, those tried before it later.
                    if !self.takes_history.is_empty() {
                        let settles = habits.history_settles;
                        if let Some(at) = self.takes_at(&m) {
                            self.takes_history[at] = Self::learned(self.takes_history[at], true, depth, settles);
                        }
                        for q in &takes_tried {
                            if let Some(at) = self.takes_at(q) {
                                self.takes_history[at] = Self::learned(self.takes_history[at], false, depth, settles);
                            }
                        }
                    }
                    break;
                }
            }
            if quiet {
                quiets_tried.push(m);
            } else if m.taken_at != NONE {
                takes_tried.push(m);
            }
        }
        self.give_back(moves);
        self.give_back(quiets_tried);
        self.give_back(takes_tried);
        if legal == 0 {
            // With its best move left out and no other, nothing comes near it.
            if leaving_out.is_some() {
                return alpha;
            }
            return if checked || !g.no_move_draws { -MATE + ply as i32 } else { self.drawn() };
        }
        let flag = if best_score <= original_alpha {
            2
        } else if best_score >= beta {
            1
        } else {
            0
        };
        if habits.cut_blends > 0.0 && !pv_node && best_score >= beta && best_score.abs() < MATE - 1000
            && beta.abs() < MATE - 1000
        {
            best_score = (best_score * depth + beta) / (depth + 1);
        }
        let mut stored = best_score;
        if stored > MATE - 1000 {
            stored += ply as i32;
        } else if stored < -MATE + 1000 {
            stored -= ply as i32;
        }
        let replace = (entry.key != key || depth >= entry.depth as i32 || flag == 0) && leaving_out.is_none();
        if replace {
            self.tt.keep(Entry { key, depth: depth.min(127) as i8, flag, score: stored,
                                 best: best_move.and_then(|m| packed(&m)), look: 0, on_line });
        }
        // What looking further found, where it says how far off the quick judgement was: a quiet best move (a take's
        // worth is the take's, not the judgement's), and a bound only where it bounds on the side it was off.
        let best_quiet = best_move.map_or(true, |m| m.taken_at == NONE && m.becomes == 0);
        if corrected_at != usize::MAX && best_quiet && leaving_out.is_none()
            && !(flag == 1 && best_score <= judged) && !(flag == 2 && best_score >= judged)
        {
            self.found_off_by(corrected_at, judged, best_score, depth);
        }
        best_score
    }

    fn line(&mut self, first: Move, most: usize) -> Vec<Move> {
        let mut line = vec![first];
        let mut undos = vec![self.b.make(self.g, first)];
        let mut seen = vec![self.b.hash];
        while line.len() < most {
            let e = self.tt.found(self.b.hash);
            if e.key != self.b.hash {
                break;
            }
            let Some(k) = e.best else { break };
            let legal = self.b.legal(self.g);
            let Some(m) = found_among(&legal, k) else { break };
            undos.push(self.b.make(self.g, m));
            line.push(m);
            if seen.contains(&self.b.hash) {
                break;
            }
            seen.push(self.b.hash);
        }
        while let Some(u) = undos.pop() {
            self.b.unmake(self.g, u);
        }
        line
    }
}

impl<'a> Searcher<'a> {
    /// What the game has come to here by its rules alone, for ``attacker``: Some(true) won for it, Some(false) not won
    /// (lost, or drawn: a position met before on this line counts as drawn, which only ever makes a win harder to
    /// show), None where it goes on.
    fn settled_for(&self, attacker: usize, ply: usize) -> Option<bool> {
        let g = self.g;
        let side = self.b.turn;
        if g.arrival_wins && self.b.arrived(g, 1 - side) {
            return Some(side != attacker);
        }
        if ply > 0 {
            if self.b.repeated(1) || (g.count_to_draw > 0 && self.b.count >= g.count_to_draw) {
                return Some(false);
            }
            if let Some(v) = self.known_ending(ply) {
                return Some(v != 0 && (v > 0) == (side == attacker));
            }
        }
        None
    }

    /// Depth-first proof-number search (Nagai 2002) of whether ``p.attacker`` can force a win from here, whatever the
    /// other side does: it always goes on with the position whose answer settles the most for the least still to show,
    /// and comes back when what it needs passes the bounds it was given. Returns the position's proof and disproof
    /// numbers.
    fn prove_from(&mut self, p: &mut Prover, most_proof: u32, most_disproof: u32, ply: usize) -> (u32, u32) {
        p.nodes += 1;
        if p.nodes > p.most {
            p.stopped = true;
            return (1, 1);
        }
        let g = self.g;
        let key = self.b.hash;
        if let Some(done) = self.settled_for(p.attacker, ply) {
            return if done { (0, NEVER) } else { (NEVER, 0) };
        }
        if ply >= MAX_PLY - 2 {
            // Too long a line to follow: not shown won here, and kept so, which only ever makes a win harder to show.
            p.set(key, NEVER, 0, 0);
            return (NEVER, 0);
        }
        let moves = self.b.moves_for_proof(g, ply == 0);
        let side = self.b.turn;
        let attacking = side == p.attacker;
        if moves.is_empty() {
            let lost = self.b.in_check(g, side) || !g.no_move_draws;
            let r = if lost && !attacking { (0, NEVER) } else { (NEVER, 0) };
            p.set(key, r.0, r.1, 0);
            return r;
        }
        // Each move's position, and those that end the game on this very line (a repeat, the count run out, arriving,
        // no move left). A position not yet looked at starts from how many moves its mover has (Allis 1994): where the
        // side asked about moves, it takes every one of them to show it does not win there; where the other side moves,
        // every one to show it does. So the search goes first where the other side has fewest answers.
        let mut keys = Vec::with_capacity(moves.len());
        let mut ends = Vec::with_capacity(moves.len());
        let mut first = Vec::with_capacity(moves.len());
        for &m in &moves {
            let u = self.b.make(g, m);
            let child = self.b.hash;
            keys.push(child);
            let mut end = self.settled_for(p.attacker, ply + 1);
            let mut start = (1u32, 1u32);
            if end.is_none() && p.get(child).is_none() {
                let answers = self.b.moves_for_proof(g, false).len() as u32;
                let mover = self.b.turn;
                if answers == 0 {
                    let won = mover != p.attacker && (self.b.in_check(g, mover) || !g.no_move_draws);
                    p.set(child, if won { 0 } else { NEVER }, if won { NEVER } else { 0 }, 0);
                    end = None;
                    start = if won { (0, NEVER) } else { (NEVER, 0) };
                } else if mover == p.attacker {
                    start = (1, answers);
                } else {
                    start = (answers, 1);
                }
            }
            ends.push(end);
            first.push(start);
            self.b.unmake(g, u);
        }
        loop {
            let (mut proof, mut disproof) = if attacking { (NEVER, 0u32) } else { (0u32, NEVER) };
            let (mut best, mut least, mut next, mut other) = (0usize, NEVER, NEVER, 0u32);
            // Where it is shown won, the most plies the win takes: by the quickest move shown won where the side asked
            // about moves, by the slowest answer where the other side moves (every answer is then shown won).
            let mut far = if attacking { NEVER } else { 0u32 };
            for i in 0..moves.len() {
                let (cp, cd, cf) = match ends[i] {
                    Some(true) => (0, NEVER, 0),
                    Some(false) => (NEVER, 0, 0),
                    None => p.get(keys[i]).unwrap_or((first[i].0, first[i].1, 0)),
                };
                if cp == 0 {
                    far = if attacking { far.min(cf) } else { far.max(cf) };
                }
                // Where the side asked about moves, one move shown won is enough and every move must be shown not to
                // be; where the other side moves, the other way round.
                let (mine, theirs) = if attacking {
                    proof = proof.min(cp);
                    disproof = more(disproof, cd);
                    (cp, cd)
                } else {
                    proof = more(proof, cp);
                    disproof = disproof.min(cd);
                    (cd, cp)
                };
                if mine < least {
                    next = least;
                    least = mine;
                    best = i;
                    other = theirs;
                } else if mine < next {
                    next = mine;
                }
            }
            if proof >= most_proof || disproof >= most_disproof || proof == 0 || disproof == 0 || p.stopped {
                if !p.stopped {
                    p.set(key, proof, disproof, if proof == 0 { far.saturating_add(1) } else { 0 });
                }
                return (proof, disproof);
            }
            let (child_proof, child_disproof) = if attacking {
                (most_proof.min(more(next, 1)), more(most_disproof - disproof, other))
            } else {
                (more(most_proof - proof, other), most_disproof.min(more(next, 1)))
            };
            let u = self.b.make(g, moves[best]);
            self.prove_from(p, child_proof, child_disproof, ply + 1);
            self.b.unmake(g, u);
        }
    }

    /// Whether what ``p`` showed holds when played out on this very line, won within ``left`` plies: at each of the
    /// attacker's turns a move shown won in fewer plies than are left (the quickest first), against every answer the
    /// other side has, to the end, with repeats and the count as they fall here. The plies left fall at every move, so
    /// the playing out cannot go round in a circle. Anything the visits allowed (``budget``) do not reach is not taken
    /// as shown.
    fn proof_holds(
        &mut self, p: &Prover, ply: usize, left: u32, budget: &mut u64, first_move: &mut Option<Move>,
    ) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let g = self.g;
        if let Some(done) = self.settled_for(p.attacker, ply) {
            return done;
        }
        let moves = self.b.legal(g);
        let side = self.b.turn;
        if moves.is_empty() {
            return side != p.attacker && (self.b.in_check(g, side) || !g.no_move_draws);
        }
        if left == 0 || ply >= MAX_PLY - 2 {
            return false;
        }
        if side == p.attacker {
            let mut shown: Vec<(u32, Move)> = Vec::new();
            for &m in &moves {
                let u = self.b.make(g, m);
                if let Some(far) = p.won_in(self.b.hash, self.settled_for(p.attacker, ply + 1)) {
                    if far < left {
                        shown.push((far, m));
                    }
                }
                self.b.unmake(g, u);
            }
            shown.sort_by_key(|x| x.0);
            for (_, m) in shown.iter().copied() {
                let u = self.b.make(g, m);
                let holds = self.proof_holds(p, ply + 1, left - 1, budget, first_move);
                self.b.unmake(g, u);
                if holds {
                    if ply == 0 {
                        *first_move = Some(m);
                    }
                    return true;
                }
            }
            false
        } else {
            for m in moves {
                let u = self.b.make(g, m);
                let holds = self.proof_holds(p, ply + 1, left - 1, budget, first_move);
                self.b.unmake(g, u);
                if !holds {
                    return false;
                }
            }
            true
        }
    }
}

impl<'a> Searcher<'a> {
    /// One that will judge positions and look no further than each: without the tables a look learns its order of
    /// moves in, and with the fewest judgements kept that its masks allow. MEASURED 12 December 2026, clearing those
    /// tables to measure the margin before every move took a quarter of the time of a game she plays against herself
    /// at a glance a move.
    fn that_only_judges(g: &'a Game, b: Board, tt: &'a Table) -> Searcher<'a> {
        Searcher::with_room(g, b, tt, 1e9, Instant::now(), 0, false)
    }

    fn fresh(g: &'a Game, b: Board, tt: &'a Table, seconds: f64, started: Instant, max_nodes: u64) -> Searcher<'a> {
        Searcher::with_room(g, b, tt, seconds, started, max_nodes, true)
    }

    fn with_room(
        g: &'a Game, b: Board, tt: &'a Table, seconds: f64, started: Instant, max_nodes: u64, looks: bool,
    ) -> Searcher<'a> {
        let mut history = vec![0; if looks { g.size * g.size } else { 0 }];
        if looks && g.habits.expected_weight > 0.0 {
            for &(from, to, share) in &b.expected {
                history[from as usize * g.size + to as usize] += (share * g.habits.expected_weight) as i32;
            }
        }
        Searcher {
            g,
            b,
            tt,
            halt: None,
            killers: vec![[Move::null(); 2]; MAX_PLY],
            history,
            nodes: 0,
            started,
            seconds,
            stop: false,
            max_nodes,
            excluded: vec![],
            unsteady: 0,
            played: vec![Move::null(); MAX_PLY],
            counter: vec![Move::null(); if looks { g.size * g.size } else { 0 }],
            soft: 0.0,
            asks: None,
            acc: Accounting::default(),
            judgements: vec![(0, 0); if looks { JUDGEMENTS_KEPT } else { 1 }],
            keyed: Vec::new(),
            checks_told: vec![(0, false); MAX_PLY + 2],
            listed: Vec::new(),
            scratch: Vec::new(),
            follow: {
                let span = (1 + 2 * g.kinds.len()) * g.on_board.len();
                if looks && g.habits.follow_up > 0.0 && span * span <= FOLLOWS_AT_MOST { vec![0; span * span] } else { Vec::new() }
            },
            spare: Vec::new(),
            takes_history: if looks && g.habits.takes_learned > 0.0 {
                vec![0; (1 + 2 * g.kinds.len()) * g.size * g.kinds.len()]
            } else {
                Vec::new()
            },
            arranged_history: if looks && g.habits.history_by_arrangement > 0.0 {
                vec![0; ARRANGED_HISTORIES * (1 + 2 * g.kinds.len()) * g.size]
            } else {
                Vec::new()
            },
            losing: vec![Vec::new(); MAX_PLY + 1],
            losing_listed: Vec::new(),
            stands: vec![-INF; MAX_PLY + 1],
            extended: vec![false; MAX_PLY + 1],
            twice_further: vec![0; MAX_PLY + 1],
            left_out: vec![None; MAX_PLY + 1],
            helper: 0,
            root_effort: Vec::new(),
            root_found: None,
            best_past: None,
            shortened: vec![0; MAX_PLY + 1],
            refuted: vec![0; MAX_PLY + 3],
            repeat_settled_at: 0,
        }
    }
}

impl<'a> Searcher<'a> {
    /// Iterative deepening at the root over ``legal``: the best move, its score, and the depth completed.
    fn best(&mut self, deepest: i32, legal: &[Move]) -> (Option<Move>, i32, i32) {
        self.tt.another_look();
        self.best_from(1, deepest, legal)
    }

    /// The same, beginning at ``first``: a searcher beside another begins a depth on from it, to look where it has
    /// not yet.
    fn best_from(&mut self, first: i32, deepest: i32, legal: &[Move]) -> (Option<Move>, i32, i32) {
        if legal.is_empty() {
            return (None, 0, 0);
        }
        self.b.keep_from_here(self.g);
        let mut best = legal[0];
        let mut best_score = 0;
        let mut done = 0;
        let mut last_best: Option<Move> = None;
        // Asked only whether the score reaches a mark, every depth is searched for that and no more.
        let mark = self.asks.map(|m| (m.saturating_sub(1).max(-INF), m.min(INF)));
        let mut window = mark.unwrap_or((-INF, INF));
        // How often the best move has changed between depths, fading, and how many depths it has held.
        let mut changes = 0.0f64;
        let mut held = 0;
        for depth in first.max(1)..=deepest.max(first.max(1)) {
            if self.helper > 0 && self.g.habits.helpers_spread > 0.0 && done > 0 {
                // Each searcher beside the first passes over depths in its own phase: groups of one, two, three and
                // four depths, every other group passed over, each searcher starting at a different point.
                const SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
                const PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];
                let i = (self.helper - 1) % 20;
                if ((depth + PHASE[i]) / SIZE[i]) % 2 == 1 {
                    continue;
                }
            }
            self.root_found = None;
            let mut score = self.search(depth, window.0, window.1, 0, false, false);
            // Outside the window, it is widened on that side, twice as far each time, until the score is inside.
            let mut widen = self.g.habits.window.max(1.0) as i32;
            while mark.is_none() && !self.stop && (score <= window.0 || score >= window.1) {
                widen *= 2;
                if score <= window.0 {
                    window.0 = if widen > 1600 { -INF } else { (score - widen).max(-INF) };
                } else {
                    window.1 = if widen > 1600 { INF } else { (score + widen).min(INF) };
                }
                score = self.search(depth, window.0, window.1, 0, false, false);
            }
            if self.stop {
                if let (true, Some((m, score))) = (self.g.habits.keeps_the_unfinished > 0.0, self.root_found) {
                    (best, best_score) = (m, score);
                }
                break;
            }
            let e = self.tt.found(self.b.hash);
            if e.key == self.b.hash {
                if let Some(m) = e.best.and_then(|k| found_among(legal, k)) {
                    best = m;
                }
            }
            if done > 0 {
                self.unsteady = (score - best_score).abs();
            }
            let changed = last_best.is_some_and(|b| b != best);
            // What share of the pass's positions were looked at under the move it chose: where nearly all, the
            // others fell quickly and the answer is settled; where few, the others held out as long.
            let spent: u64 = self.root_effort.iter().map(|e| e.1).sum();
            let share = if spent > 0 {
                self.root_effort.iter().find(|e| e.0 == best).map_or(0.0, |e| e.1 as f64 / spent as f64)
            } else {
                0.0
            };
            self.root_effort.clear();
            self.acc.iterations.push((depth, score, changed, (self.started.elapsed().as_secs_f64() * 1000.0) as u64,
                                      share));
            if self.soft > 0.0 && done > 0 {
                // Between depths, given a soft time: go on while another depth is likely to change the answer.
                let h = self.g.habits;
                changes *= h.unsteady_kept;
                if Some(best) != last_best {
                    changes += 1.0;
                    held = 0;
                } else {
                    held += 1;
                }
                let unit = self.g.margin.load(Ordering::Relaxed).max(1);
                let fell = score < best_score - unit;
                let learned = h.flip_mean > 0.0;
                let fell_by = ((best_score - score) as f64 / unit as f64).clamp(-4.0, 4.0);
                let now = Signs { changes, held, fell_by, depth, share };
                let wanted = if learned {
                    self.soft * now.chance(&h) / h.flip_mean
                } else {
                    self.soft * (1.0 + h.unsteady_by * changes) * if fell { 1.0 + h.falling_by } else { 1.0 }
                };
                let elapsed = self.started.elapsed().as_secs_f64();
                let meant = wanted.min(self.seconds);
                let settled = h.flip_enough > 0.0
                    && now.chance_of_any_to_come(&h, &self.acc.iterations, deepest, self.seconds) < h.flip_enough;
                if elapsed >= meant
                    || settled
                    || (!learned && held >= 3 && elapsed >= self.soft * h.steady_share)
                    || (h.predicts_the_next > 0.0 && next_depth_takes(&self.acc.iterations) >= 2.0 * (meant - elapsed))
                {
                    best_score = score;
                    done = depth;
                    break;
                }
            }
            last_best = Some(best);
            best_score = score;
            done = depth;
            let half = self.g.habits.window.max(1.0) as i32;
            window = mark.unwrap_or(
                if score.abs() < MATE - 1000 { (score - half, score + half) } else { (-INF, INF) });
            if score.abs() > MATE - 1000 || legal.len() == 1 {
                break;
            }
        }
        (Some(best), best_score, done)
    }

    /// What a position is made of, from the first side's view, for fitting weights to outcomes: per kind the count
    /// held more than the other side, per kind the moves it has more, the squares next to a royal piece the other
    /// side attacks fewer, whose turn it is, and per kind and square (each side's own frame) the pieces standing there.
    fn features(&mut self) -> Vec<f32> {
        let g = self.g;
        let k = g.kinds.len();
        let squares = (g.rows * g.cols) as usize;
        let mut f = vec![0f32; 2 * k + 2 + k * squares + k + BEYOND + k * squares];
        let standing = g.on_board.iter().filter(|&&sq| self.b.cells[sq] != EMPTY).count() as i32;
        let gone = emptied(g, standing);
        let emptying_at = 2 * k + 2 + k * squares + k + BEYOND;
        for &sq in &g.on_board {
            let c = self.b.cells[sq];
            if c == EMPTY {
                continue;
            }
            let side = side_of(c);
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let kind = kind_of(c);
            f[kind] += sign;
            let (r, col) = g.rc(sq);
            let own_row = if side == 0 { r } else { g.rows - 1 - r };
            f[2 * k + 2 + kind * squares + (own_row * g.cols + col) as usize] += sign;
            f[emptying_at + kind * squares + (own_row * g.cols + col) as usize] += sign * gone;
        }
        // Moves, pressure on a royal piece and what is left exposed, from the same walk of each side's reach the
        // search judges positions by, so what is fitted is what is searched with.
        let b = &self.b;
        REACH.with(|cell| {
            let mut reach = cell.borrow_mut();
            reach.walked(g, b);
            for side in 0..2 {
                let sign = if side == 0 { 1.0 } else { -1.0 };
                for kind in 0..k {
                    f[k + kind] += sign * reach.mobility[side][kind] as f32;
                }
                for r in b.royals(g, side) {
                    for dr in -1..=1 {
                        for dc in -1..=1 {
                            let t = (r as i32 + dr * g.stride + dc) as usize;
                            if b.cells[t] != OFF && reach.reaches(g, 1 - side, t) {
                                f[2 * k] -= sign;
                            }
                        }
                    }
                }
            }
            // Per kind, the pieces of it each side leaves attacked and undefended: the second side's less the first's.
            let exposed_at = 2 * k + 2 + k * squares;
            for &sq in &g.on_board {
                let c = b.cells[sq];
                if c == EMPTY {
                    continue;
                }
                let s = side_of(c);
                if reach.reaches(g, 1 - s, sq) && !reach.reaches(g, s, sq) {
                    f[exposed_at + kind_of(c)] += if s == 0 { -1.0 } else { 1.0 };
                }
            }
            // What lies beyond the horizon: the first side's less the second's.
            let counted = beyond_the_horizon(g, b, &reach);
            for i in 0..BEYOND {
                f[exposed_at + k + i] = counted[0][i] - counted[1][i];
            }
        });
        f[2 * k + 1] = if self.b.turn == 0 { 1.0 } else { -1.0 };
        f
    }
}

/// The share of the pieces at the start that are gone, nought to one: how far the board has emptied.
fn emptied(g: &Game, standing: i32) -> f32 {
    if g.start_count <= 0 {
        return 0.0;
    }
    (1.0 - standing as f32 / g.start_count as f32).clamp(0.0, 1.0)
}

/// What lies beyond a search's horizon at ``b``, per side, in BEYOND's order, from the rules and the walk of each side's
/// reach. Nothing here knows a game: a piece that only goes forward and becomes another kind is read from its steps.
fn beyond_the_horizon(g: &Game, b: &Board, reach: &Reach) -> [[f32; BEYOND]; 2] {
    // One pass over the board: every square's ground, every piece held, and where the runners and royal pieces stand;
    // then only those few. Walking the board once per quantity cost a sixth of her search's pace.
    const MAX_COLS: usize = 32;
    const MOST: usize = 64;
    let mut out = [[0f32; BEYOND]; 2];
    let last = (g.rows - 1).max(1) as f32;
    let cols = (g.cols as usize).min(MAX_COLS);
    let half = g.rows;
    // Per line, how far up the board the second side's runners reach and how far down the first side's do.
    let mut second_highest = [-1i32; MAX_COLS];
    let mut first_lowest = [g.rows; MAX_COLS];
    let mut runners = [(0usize, 0usize, 0i32, 0i32); MOST];
    let mut n_runners = 0;
    let mut royals = [(0usize, 0usize); 4];
    let mut n_royals = 0;
    for &sq in &g.on_board {
        let r = g.row(sq);
        let (a0, a1) = (reach.reaches(g, 0, sq), reach.reaches(g, 1, sq));
        // Ground: a square in the other side's half that one side reaches and the other does not.
        if 2 * r >= half && a0 && !a1 {
            out[0][3] += 1.0;
        } else if 2 * (g.rows - 1 - r) >= half && a1 && !a0 {
            out[1][3] += 1.0;
        }
        let c = b.cells[sq];
        if c == EMPTY {
            continue;
        }
        let s = side_of(c);
        let k = &g.kinds[kind_of(c)];
        if k.royal {
            if n_royals < royals.len() {
                royals[n_royals] = (sq, s);
                n_royals += 1;
            }
        } else if reach.reaches(g, s, sq) {
            out[s][2] += 1.0;
        }
        if k.runner {
            let col = sq as i32 % g.stride - g.border;
            if (col as usize) < cols {
                if s == 1 {
                    second_highest[col as usize] = second_highest[col as usize].max(r);
                } else {
                    first_lowest[col as usize] = first_lowest[col as usize].min(r);
                }
            }
            if n_runners < MOST {
                runners[n_runners] = (sq, s, r, col);
                n_runners += 1;
            }
        }
    }
    for &(sq, s, r, col) in &runners[..n_runners] {
        let k = &g.kinds[kind_of(b.cells[sq])];
        let mut opposed = false;
        for cc in (col - 1)..=(col + 1) {
            if cc < 0 || cc as usize >= cols {
                continue;
            }
            let cc = cc as usize;
            if (s == 0 && second_highest[cc] > r) || (s == 1 && first_lowest[cc] < r) {
                opposed = true;
            }
        }
        if !opposed {
            let own_row = if s == 0 { r } else { g.rows - 1 - r };
            let share = own_row as f32 / last;
            out[s][0] += share * share;
        }
        let mut quiet_ways = 0;
        let mut open = false;
        for step in &k.steps {
            if step.may == 2 || step.may == 3 || step.only_unmoved {
                continue;
            }
            for d in &step.units[s] {
                quiet_ways += 1;
                if b.cells[(sq as i32 + d) as usize] == EMPTY {
                    open = true;
                }
            }
        }
        if quiet_ways > 0 && !open {
            out[s][1] += 1.0;
        }
    }
    for &(sq, s) in &royals[..n_royals] {
        for dr in -1..=1 {
            for dc in -1..=1 {
                if dr == 0 && dc == 0 {
                    continue;
                }
                let o = b.cells[(sq as i32 + dr * g.stride + dc) as usize];
                if o != EMPTY && o != OFF && side_of(o) == s {
                    out[s][4] += 1.0;
                }
            }
        }
    }
    out
}

/// The most one quiet move moves her judgement at ``b``, the turn's own worth left aside: set as the game's margin.
fn measure_the_margin(g: &Game, b: &Board) {
    let table = Table::new(1);
    let mut s = Searcher::that_only_judges(g, b.clone(), &table);
    s.b.keep_from_here(g);
    let before = s.evaluate();
    let mut most = 0;
    for m in s.b.legal(g) {
        if m.taken_at != NONE || m.becomes != 0 {
            continue;
        }
        let u = s.b.make(g, m);
        let after = -s.evaluate();
        s.b.unmake(g, u);
        most = most.max((after - before + 2 * g.tempo).abs());
    }
    g.margin.store(most, Ordering::Relaxed);
}

fn move_out(g: &Game, m: &Move) -> (i32, i32, i32, i32, String) {
    let (fr, fc) = g.rc(m.from as usize);
    let (tr, tc) = g.rc(m.to as usize);
    let becomes = if m.becomes != 0 { g.kinds[(m.becomes - 1) as usize].letter.clone() } else { String::new() };
    (fr, fc, tr, tc, becomes)
}

fn parse(description: &str, position: &str, weights: &str) -> PyResult<(Game, Board)> {
    let f: FamilyD = serde_json::from_str(description).map_err(|e| PyValueError::new_err(format!("description: {e}")))?;
    let w: WeightsD = if weights.trim().is_empty() {
        WeightsD::default()
    } else {
        serde_json::from_str(weights).map_err(|e| PyValueError::new_err(format!("weights: {e}")))?
    };
    let p: PosD = serde_json::from_str(position).map_err(|e| PyValueError::new_err(format!("position: {e}")))?;
    let g = Game::new(&f, &w).map_err(PyValueError::new_err)?;
    let b = Board::from(&g, &p).map_err(PyValueError::new_err)?;
    Ok((g, b))
}

fn perft_inner(g: &Game, b: &mut Board, depth: u32) -> u64 {
    let moves = b.legal(g);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut n = 0;
    for m in moves {
        let u = b.make(g, m);
        n += perft_inner(g, b, depth - 1);
        b.unmake(g, u);
    }
    n
}

/// The number of move sequences of ``depth`` from the position: a check of the description and the move maker against
/// published counts.
#[pyfunction]
fn perft(description: &str, position: &str, depth: u32) -> PyResult<u64> {
    let (g, mut b) = parse(description, position, "")?;
    Ok(if depth == 0 { 1 } else { perft_inner(&g, &mut b, depth) })
}

/// The legal moves of the position, each as (from row, from column, to row, to column, kind it becomes).
#[pyfunction]
fn legal_moves(description: &str, position: &str) -> PyResult<Vec<(i32, i32, i32, i32, String)>> {
    let (g, mut b) = parse(description, position, "")?;
    Ok(b.legal(&g).iter().map(|m| move_out(&g, m)).collect())
}

/// Whether ``attacker`` (the side to move where not given) can force a win from the position, whatever the other side
/// does, by depth-first proof-number search over at most ``nodes`` positions: "proven" where it can and the proof held
/// when played out on this line, with the move that wins where it is the attacker's turn and the most plies the win
/// takes. "Disproven" is reserved for a checked terminal with no attacker win. An unverified search disproof remains
/// open.
#[pyfunction]
#[pyo3(signature = (description, position, nodes, attacker=None, endings="", verify_nodes=0, table_bits=20))]
#[allow(clippy::too_many_arguments)]
fn prove(
    py: Python<'_>,
    description: &str,
    position: &str,
    nodes: u64,
    attacker: Option<usize>,
    endings: &str,
    verify_nodes: u64,
    table_bits: u32,
) -> PyResult<PyObject> {
    let (mut g, b) = parse(description, position, "")?;
    attach_ending_proofs(&mut g, endings);
    let attacker = attacker.unwrap_or(b.turn);
    if attacker > 1 {
        return Err(PyValueError::new_err("attacker is a side, 0 or 1"));
    }
    let g = &g;
    let started = Instant::now();
    let (proof, disproof, shown_no_win, found, visited, held, plies) = py.allow_threads(move || {
        let table = Table::new(1);
        let mut s = Searcher::fresh(g, b, &table, 1e9, Instant::now(), 0);
        let mut p = Prover { shown: vec![Proving::default(); 1usize << table_bits.clamp(10, 28)], attacker, nodes: 0,
                             most: nodes.max(1), stopped: false };
        let (proof, disproof) = s.prove_from(&mut p, NEVER, NEVER, 0);
        let mut found = None;
        let plies = p.get(s.b.hash).filter(|e| e.0 == 0).map(|e| e.2);
        let held = (proof == 0).then(|| {
            let mut budget = if verify_nodes > 0 { verify_nodes } else { 4 * p.nodes.max(1000) };
            s.proof_holds(&p, 0, plies.unwrap_or(0), &mut budget, &mut found)
        });
        // Search disproof can come from a bounded line or an assumed
        // repetition. Claim non-victory only for an actual terminal root.
        let shown_no_win = disproof == 0 && (s.settled_for(attacker, 0) == Some(false)
            || (s.b.legal(g).is_empty() && (s.b.turn == attacker
                || (!s.b.in_check(g, s.b.turn) && g.no_move_draws))));
        (proof, disproof, shown_no_win, found, p.nodes, held, plies)
    });
    let d = PyDict::new_bound(py);
    d.set_item("proven", proof == 0 && held == Some(true))?;
    d.set_item("shown_but_not_held", proof == 0 && held != Some(true))?;
    d.set_item("disproven", shown_no_win)?;
    d.set_item("disproof_unverified", disproof == 0 && !shown_no_win)?;
    d.set_item("proof", proof)?;
    d.set_item("disproof", disproof)?;
    d.set_item("move", found.map(|m| move_out(g, &m)))?;
    d.set_item("plies", plies)?;
    d.set_item("nodes", visited)?;
    d.set_item("ms", started.elapsed().as_millis() as u64)?;
    Ok(d.into())
}

/// What lies beyond the horizon at a position, per side, in BEYOND's order (core/agency/what_lies_beyond_the_horizon.py).
#[pyfunction]
fn beyond_counts(description: &str, position: &str) -> PyResult<Vec<Vec<f32>>> {
    let (g, b) = parse(description, position, "{}")?;
    let counted = REACH.with(|cell| {
        let mut reach = cell.borrow_mut();
        reach.walked(&g, &b);
        beyond_the_horizon(&g, &b, &reach)
    });
    Ok(counted.iter().map(|side| side.to_vec()).collect())
}

/// The value of the position for the side to move, by the weights, without search.
#[pyfunction]
fn evaluate(description: &str, position: &str, weights: &str) -> PyResult<i32> {
    let (g, b) = parse(description, position, weights)?;
    let table = Table::new(1);
    let mut s = Searcher::that_only_judges(&g, b, &table);
    Ok(s.evaluate())
}

/// One judgement, the game and the weights parsed once: what each position is worth to the side to move, without
/// search, as ``evaluate`` says it. Parsing the weights cost nine tenths of a millisecond a call against a tenth for
/// judging, so a reader of many positions by one judgement holds it here.
#[pyclass(unsendable)]
struct Judgement {
    g: Game,
    table: Table,
}

#[pymethods]
impl Judgement {
    #[new]
    fn new(description: &str, weights: &str) -> PyResult<Self> {
        let f: FamilyD = serde_json::from_str(description).map_err(|e| PyValueError::new_err(format!("description: {e}")))?;
        let w: WeightsD = if weights.trim().is_empty() {
            WeightsD::default()
        } else {
            serde_json::from_str(weights).map_err(|e| PyValueError::new_err(format!("weights: {e}")))?
        };
        let g = Game::new(&f, &w).map_err(PyValueError::new_err)?;
        Ok(Judgement { g, table: Table::new(1) })
    }

    /// What each position is worth to its side to move, in order. Read with Python's lock let go, as
    /// seen_as_practice_sees is.
    fn of_each(&self, py: Python<'_>, positions: Vec<String>) -> PyResult<Vec<i32>> {
        let (g, table) = (&self.g, &self.table);
        py.allow_threads(|| {
            let mut judged = Vec::with_capacity(positions.len());
            let mut searcher: Option<Searcher> = None;
            for position in &positions {
                let p: PosD =
                    serde_json::from_str(position).map_err(|e| PyValueError::new_err(format!("position: {e}")))?;
                let b = Board::from(g, &p).map_err(PyValueError::new_err)?;
                let s = match searcher.as_mut() {
                    Some(s) => {
                        s.b = b;
                        s
                    }
                    None => searcher.insert(Searcher::fresh(g, b, table, 1e9, Instant::now(), 0)),
                };
                judged.push(s.evaluate_afresh());
            }
            Ok(judged)
        })
    }

    /// What each position is made of, as self-play's samples are: from the first side's view, for fitting weights to
    /// how games ended. For positions she met in games played in the world, not in her model. Read with Python's lock
    /// let go.
    fn features_of_each(&self, py: Python<'_>, positions: Vec<String>) -> PyResult<Vec<Vec<f32>>> {
        let (g, table) = (&self.g, &self.table);
        py.allow_threads(|| {
            let mut rows = Vec::with_capacity(positions.len());
            let mut searcher: Option<Searcher> = None;
            for position in &positions {
                let p: PosD =
                    serde_json::from_str(position).map_err(|e| PyValueError::new_err(format!("position: {e}")))?;
                let b = Board::from(g, &p).map_err(PyValueError::new_err)?;
                let s = match searcher.as_mut() {
                    Some(s) => {
                        s.b = b;
                        s
                    }
                    None => searcher.insert(Searcher::fresh(g, b, table, 1e9, Instant::now(), 0)),
                };
                rows.push(s.features());
            }
            Ok(rows)
        })
    }
}

/// Positions as her practice reads the ones it keeps for learning how the pieces stand together: for each, which kind
/// stands where as the side to move sees it, her first judgement of it for that side without the learned one, whether
/// it is quiet (a look at the takes alone changes her judgement by no more than one quiet move could), and whose turn it
/// is; and the kinds in the order the first of those counts them. For positions met in the world, not in her model.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn seen_as_practice_sees(
    py: Python<'_>,
    description: &str,
    positions: Vec<String>,
    weights: &str,
) -> PyResult<(Vec<String>, Vec<(Vec<u16>, i32, bool, u8)>)> {
    let f: FamilyD = serde_json::from_str(description).map_err(|e| PyValueError::new_err(format!("description: {e}")))?;
    let w: WeightsD = if weights.trim().is_empty() {
        WeightsD::default()
    } else {
        serde_json::from_str(weights).map_err(|e| PyValueError::new_err(format!("weights: {e}")))?
    };
    let g = Game::new(&f, &w).map_err(PyValueError::new_err)?;
    // Read with Python's lock let go, as her searches are. MEASURED 8 December 2026: her practice reads every position
    // she keeps before a fit, 100,000 of them in 23.3 s, and another thread of hers waited 22.1 s of it. Her event loop
    // was held 21.2 s at the end of one practice round that morning. Let go, the other thread waited 0.3 s at most.
    let rows = py.allow_threads(|| -> PyResult<Vec<(Vec<u16>, i32, bool, u8)>> {
        let table = Table::new(1 << 12);
        let mut rows = Vec::with_capacity(positions.len());
        for position in &positions {
            let p: PosD =
                serde_json::from_str(position).map_err(|e| PyValueError::new_err(format!("position: {e}")))?;
            let b = Board::from(&g, &p).map_err(PyValueError::new_err)?;
            measure_the_margin(&g, &b);
            let mut s = Searcher::fresh(&g, b.clone(), &table, 1e9, Instant::now(), 0);
            let judged = s.evaluate();
            let first_look = judged - s.learned_judgement();
            let (stands, _) = s.judged();
            let takes_settled = s.quiesce(-INF, INF, 0);
            let quiet = (takes_settled - stands).abs() <= g.margin.load(Ordering::Relaxed);
            rows.push((s.cells_seen_by_the_mover(), first_look, quiet, b.turn as u8));
        }
        Ok(rows)
    })?;
    Ok((g.kinds.iter().map(|k| k.letter.clone()).collect(), rows))
}

/// Her search's habits as they were set, before anything of hers moved them: each by name, as weights carry them.
#[pyfunction]
fn habits_as_set() -> PyResult<String> {
    serde_json::to_string(&Habits::default()).map_err(|e| PyValueError::new_err(format!("habits: {e}")))
}

/// Hold endings worked out to the end under ``key``, for searches given that key: each as its pieces (side, kind
/// letter) in the order its situations are named by, its board's rows and columns, and its values as little-endian
/// 16-bit numbers. Held once and kept, so a game's searches do not pass them again.
#[pyfunction]
fn hold_endings(
    py: Python<'_>, description: &str, key: &str, endings: Vec<(Vec<(usize, String)>, i32, i32, PyObject)>,
) -> PyResult<usize> {
    let f: FamilyD = serde_json::from_str(description).map_err(|e| PyValueError::new_err(format!("description: {e}")))?;
    let mut held = Vec::new();
    for (pieces, rows, cols, bytes) in endings {
        if rows != f.rows || cols != f.columns || rows <= 0 || cols <= 0 || pieces.len() > PIECES_AT_MOST {
            return Err(PyValueError::new_err("ending dimensions or material do not match the game"));
        }
        let squares = (rows as usize).checked_mul(cols as usize)
            .ok_or_else(|| PyValueError::new_err("ending dimensions overflow"))?;
        let slots = squares.checked_pow(pieces.len() as u32).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| PyValueError::new_err("the ending address space overflows"))?;
        let mut kinds = Vec::new();
        for (side, letter) in pieces {
            if side > 1 {
                return Err(PyValueError::new_err("a piece must belong to a side of the board"));
            }
            let k = f.kinds.iter().position(|k| k.letter == letter)
                .ok_or_else(|| PyValueError::new_err(format!("unknown kind {letter}")))?;
            kinds.push((side, k));
        }
        let data = bytes.bind(py);
        let (values, length, compact_index) = if let Ok(native) = data.extract::<PyRef<'_, EndingValueBuffer>>() {
            if native.compact_index.is_some() && (native.description != description || native.kinds != kinds) {
                return Err(PyValueError::new_err("the compact ending belongs to a different rule scope"));
            }
            (EndingStorage::Memory(Arc::clone(&native.values)), native.values.len(), native.compact_index.clone())
        } else if let Ok(paged) = data.extract::<PyRef<'_, EndingPagedBuffer>>() {
            if paged.description != description || paged.kinds != kinds {
                return Err(PyValueError::new_err("the paged ending belongs to a different rule scope"));
            }
            (EndingStorage::Disk(Arc::clone(&paged.values)), paged.values.slots(), paged.compact_index.clone())
        } else {
            let raw = data.downcast::<PyBytes>()?.as_bytes();
            if raw.len() % 2 != 0 {
                return Err(PyValueError::new_err("an ending value needs two bytes"));
            }
            let values = raw.chunks_exact(2).map(|b| i16::from_ne_bytes([b[0], b[1]])).collect();
            (EndingStorage::Memory(Arc::new(values)), raw.len() / 2, None)
        };
        if compact_index.is_none() && length != slots {
            return Err(PyValueError::new_err("ending values do not cover the supplied material and board"));
        }
        held.push(EndingHeld { pieces: kinds, squares, values, compact_index });
    }
    let n = held.len();
    ENDINGS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().insert(key.to_string(), Arc::new(held));
    Ok(n)
}

/// Release a temporary solve's capture tables. Active users retain their own Arc.
#[pyfunction]
fn release_endings(key: &str) -> bool {
    let released = ENDINGS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().remove(key);
    released.is_some()
}

/// What the move from (r, c) to (r2, c2) comes to once both sides have taken back on its square while it pays them, in
/// the worth of kinds: its first listed form, where a move has several.
#[pyfunction]
fn exchange(description: &str, position: &str, weights: &str, start: (i32, i32), end: (i32, i32)) -> PyResult<i32> {
    let (g, mut b) = parse(description, position, weights)?;
    let (from, to) = (g.sq(start.0, start.1) as u16, g.sq(end.0, end.1) as u16);
    let m = b.legal(&g).into_iter().find(|m| m.from == from && m.to == to)
        .ok_or_else(|| PyValueError::new_err("no such move"))?;
    let table = Table::new(1);
    let s = Searcher::fresh(&g, b, &table, 1e9, Instant::now(), 0);
    let mut cells = Vec::new();
    Ok(s.exchange(&m, &mut cells))
}

fn attach_ending_proofs(game: &mut Game, key: &str) {
    if !key.is_empty() {
        game.endings = ENDINGS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().get(key).cloned();
        game.endings_most = game.endings.as_ref().map_or(0, |e| e.iter().map(|x| x.pieces.len()).max().unwrap_or(0));
    }
}

/// The best move found in ``seconds`` (or ``nodes``, when given): a dict with the move, its score for the side to move,
/// the depth completed, the nodes looked at, and the line expected after it. ``hash_mb`` is the room for what it finds: the
/// table kept is made as large or as small; where it is not said, the one kept stays as it is. ``asks``, where given, is
/// a mark: each depth answers only whether the score reaches it, and the score given back is a bound.
#[pyfunction]
#[pyo3(signature = (description, position, weights, seconds, deepest=64, hash_mb=None, nodes=0, excluded=vec![], threads=1, soft=0.0, endings="", asks=None))]
#[allow(clippy::too_many_arguments)]
fn search(
    py: Python<'_>,
    description: &str,
    position: &str,
    weights: &str,
    seconds: f64,
    deepest: i32,
    hash_mb: Option<usize>,
    nodes: u64,
    excluded: Vec<(i32, i32, i32, i32, String)>,
    threads: usize,
    soft: f64,
    endings: &str,
    asks: Option<i32>,
) -> PyResult<PyObject> {
    let (mut g, b) = parse(description, position, weights)?;
    if !endings.is_empty() {
        g.endings = ENDINGS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().get(endings).cloned();
        g.endings_most = g.endings.as_ref().map_or(0, |e| e.iter().map(|x| x.pieces.len()).max().unwrap_or(0));
    }
    measure_the_margin(&g, &b);
    let asked = hash_mb.map(places_in);
    if threads > 1 && nodes == 0 {
        // Searchers in threads of their own over the same position, sharing one table, so what each finds is there
        // for the others. The first one's answer is the answer; the rest stop with it.
        let result = py.allow_threads(|| {
            let table = kept_table(description, weights, asked);
            let table: &Table = &table;
            let halt = AtomicBool::new(false);
            let started = Instant::now();
            let mut main = Searcher::fresh(&g, b.clone(), table, seconds, started, 0);
            main.soft = soft;
            main.asks = asks;
            let all = main.b.legal(&g);
            let legal: Vec<Move> = all.iter().copied().filter(|m| !excluded.contains(&move_out(&g, m))).collect();
            if legal.is_empty() {
                return (None, 0, 0, 0u64, vec![], 0, 0, Accounting::default());
            }
            main.excluded = all.into_iter().filter(|m| !legal.contains(m)).collect();
            let kept_ordering = if g.habits.keeps_ordering > 0.0 { table.ordering.lock().unwrap().clone() } else { None };
            if let Some((h, c)) = &kept_ordering {
                if h.len() == main.history.len() && c.len() == main.counter.len() {
                    main.history = h.iter().map(|v| v / 2).collect();
                    main.counter = c.clone();
                }
            }
            let mut helpers: Vec<Searcher> = (1..threads)
                .map(|n| {
                    let mut h = Searcher::fresh(&g, b.clone(), table, seconds, started, 0);
                    h.helper = n;
                    h.asks = asks;
                    h.halt = Some(&halt);
                    h.excluded = main.excluded.clone();
                    h.history = main.history.clone();
                    h.counter = main.counter.clone();
                    h
                })
                .collect();
            let spread = g.habits.helpers_spread > 0.0;
            table.another_look();
            let (found, best_score, done) = std::thread::scope(|scope| {
                let mut answers = Vec::new();
                for (n, helper) in helpers.iter_mut().enumerate() {
                    let legal = &legal;
                    answers.push(scope.spawn(move || {
                        helper.best_from(if spread { 1 } else { 1 + (n as i32 % 2) }, deepest, legal)
                    }));
                }
                let mut answer = main.best_from(1, deepest, &legal);
                halt.store(true, Ordering::Relaxed);
                for handle in answers {
                    if let Ok(theirs) = handle.join() {
                        // The deepest completed look answers; between two as deep, the better score.
                        if g.habits.deepest_answers > 0.0 && theirs.0.is_some()
                            && (theirs.2 > answer.2 || (theirs.2 == answer.2 && theirs.1 > answer.1))
                        {
                            answer = theirs;
                        }
                    }
                }
                answer
            });
            let best = found.unwrap_or(legal[0]);
            let line = main.line(best, 12);
            let n = main.nodes + helpers.iter().map(|h| h.nodes).sum::<u64>();
            let ms = (started.elapsed().as_secs_f64() * 1000.0) as u64;
            if g.habits.keeps_ordering > 0.0 {
                *table.ordering.lock().unwrap() = Some((main.history.clone(), main.counter.clone()));
            }
            let mut acc = main.acc.clone();
            for h in &helpers {
                acc.tt_hits += h.acc.tt_hits;
                acc.qnodes += h.acc.qnodes;
                acc.short_look_cuts += h.acc.short_look_cuts;
                acc.seldepth = acc.seldepth.max(h.acc.seldepth);
            }
            (Some(best), best_score, done, n, line, ms, main.unsteady, acc)
        });
        return search_result(py, &g, result);
    }
    let result = py.allow_threads(|| {
        // Searched by time, a search starts where the last one of this game left its table; searched by a count of
        // nodes, it starts from nothing, so that a count means the same thing every time.
        let table = if nodes == 0 {
            kept_table(description, weights, asked)
        } else {
            // No more places than it will look at positions.
            Arc::new(Table::new(asked.unwrap_or_else(|| places_in(HASH_MB)).min(nodes.max(1024) as usize)))
        };
        let mut s = Searcher::fresh(&g, b, &table, seconds, Instant::now(), nodes);
        s.soft = soft;
        s.asks = asks;
        let all = s.b.legal(&g);
        let legal: Vec<Move> = all.into_iter().filter(|m| !excluded.contains(&move_out(&g, m))).collect();
        s.excluded = s.b.legal(&g).into_iter().filter(|m| !legal.contains(m)).collect();
        if legal.is_empty() {
            return (None, 0, 0, 0u64, vec![], 0, 0, Accounting::default());
        }
        if g.habits.keeps_ordering > 0.0 && nodes == 0 {
            if let Some((h, c)) = table.ordering.lock().unwrap().clone() {
                if h.len() == s.history.len() && c.len() == s.counter.len() {
                    s.history = h.iter().map(|v| v / 2).collect();
                    s.counter = c;
                }
            }
        }
        let (found, best_score, done) = s.best(deepest, &legal);
        let best = found.unwrap_or(legal[0]);
        let line = s.line(best, 12);
        let n = s.nodes;
        let ms = (s.started.elapsed().as_secs_f64() * 1000.0) as u64;
        if g.habits.keeps_ordering > 0.0 && nodes == 0 {
            *table.ordering.lock().unwrap() = Some((s.history.clone(), s.counter.clone()));
        }
        (Some(best), best_score, done, n, line, ms, s.unsteady, s.acc.clone())
    });
    search_result(py, &g, result)
}

#[allow(clippy::type_complexity)]
fn search_result(py: Python<'_>, g: &Game, result: (Option<Move>, i32, i32, u64, Vec<Move>, u64, i32, Accounting))
                 -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    let (best, score, depth, n, line, ms, unsteady, acc) = result;
    d.set_item("tt_hits", acc.tt_hits)?;
    d.set_item("qnodes", acc.qnodes)?;
    d.set_item("short_look_cuts", acc.short_look_cuts)?;
    d.set_item("seldepth", acc.seldepth)?;
    d.set_item("iterations", acc.iterations)?;
    d.set_item("margin", g.margin.load(Ordering::Relaxed))?;
    match best {
        Some(m) => d.set_item("move", move_out(g, &m))?,
        None => d.set_item("move", py.None())?,
    }
    d.set_item("score", score)?;
    d.set_item("depth", depth)?;
    d.set_item("nodes", n)?;
    d.set_item("ms", ms)?;
    d.set_item("mate", score.abs() > MATE - 1000)?;
    d.set_item("unsteady", unsteady)?;
    let line_out: Vec<(i32, i32, i32, i32, String)> = line.iter().map(|m| move_out(g, m)).collect();
    d.set_item("line", line_out)?;
    Ok(d.into())
}

/// A position as it is given to her search: each piece (row, column, side, kind), whose turn, the squares of pieces
/// not yet moved, where a piece may be taken in passing and the square of the piece that passed, and the count.
type Place = (Vec<(i32, i32, i32, String)>, i32, Vec<(i32, i32)>, Option<((i32, i32), (i32, i32))>, i32);

fn place_of(g: &Game, b: &Board) -> Place {
    let mut cells = Vec::new();
    let mut unmoved = Vec::new();
    for &sq in &g.on_board {
        let c = b.cells[sq];
        if c == EMPTY {
            continue;
        }
        let (r, col) = g.rc(sq);
        cells.push((r, col, side_of(c) as i32, g.kinds[kind_of(c)].letter.clone()));
        if b.unmoved[sq] {
            unmoved.push((r, col));
        }
    }
    let passable = b.passable.map(|(at, by)| (g.rc(at as usize), g.rc(by as usize)));
    (cells, b.turn as i32, unmoved, passable, b.count)
}

fn practice_outcome(game: &Game, board: &Board, has_move: bool) -> Option<f64> {
    if game.arrival_wins && board.arrived(game, 1 - board.turn) {
        return Some(if board.turn == 1 { 1.0 } else { 0.0 });
    }
    if !has_move {
        let lost = board.in_check(game, board.turn) || !game.no_move_draws;
        return Some(if lost { if board.turn == 0 { 0.0 } else { 1.0 } } else { 0.5 });
    }
    if (game.repeats_to_draw > 1 && board.repeated((game.repeats_to_draw - 1) as usize))
        || (game.count_to_draw > 0 && board.count >= game.count_to_draw)
    {
        return Some(0.5);
    }
    None
}

/// Games played in the model between two sets of weights, colours swapped each game, the first ``random_plies``
/// of each chosen at random for variety: the points the first weights won, and samples of quiet positions (features,
/// and the game's result for the first side: 1, 0.5, 0) for fitting weights to what happened. With them, which game
/// each sample came from, and each game's count of every kind where it stopped (first side less second): a game that
/// stopped without a result can still be judged by how it stood.
#[pyfunction]
#[pyo3(signature = (description, start, weights_a, weights_b, games, nodes_per_move, random_plies=4, seed=1, max_plies=300, sample_every=2, deep_nodes=0, nodes_per_move_b=0, deep_quiet_only=false, endings=""))]
#[allow(clippy::too_many_arguments)]
fn self_play(
    py: Python<'_>,
    description: &str,
    start: &str,
    weights_a: &str,
    weights_b: &str,
    games: u32,
    nodes_per_move: u64,
    random_plies: u32,
    seed: u64,
    max_plies: u32,
    sample_every: u32,
    deep_nodes: u64,
    nodes_per_move_b: u64,
    deep_quiet_only: bool,
    endings: &str,
) -> PyResult<PyObject> {
    let (mut ga, b0) = parse(description, start, weights_a)?;
    let (mut gb, _) = parse(description, start, weights_b)?;
    attach_ending_proofs(&mut ga, endings);
    gb.endings = ga.endings.clone();
    gb.endings_most = ga.endings_most;
    let (points, results, finished, samples, lengths, sample_games, final_counts, sample_scores, sample_cells, sample_static,
         sample_quiet, sample_turns, sample_places, sample_endings) = py.allow_threads(|| {
        let mut rng = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
        let entries = (4 * 1024 * 1024) / std::mem::size_of::<Entry>();
        let mut points = 0.0f64;
        let mut results: Vec<f64> = Vec::new();
        let mut finished: Vec<bool> = Vec::new();
        let mut lengths: Vec<u32> = Vec::new();
        let mut samples: Vec<(Vec<f32>, f64)> = Vec::new();
        let mut sample_games: Vec<u32> = Vec::new();
        let mut final_counts: Vec<Vec<f32>> = Vec::new();
        // What her search found each sampled position worth, for the first side, in the order the game reached them:
        // what a position turned out to be worth, by the positions after it, is learned from these.
        let mut sample_scores: Vec<i32> = Vec::new();
        // For a judgement learned over where each kind stands: each sample's pieces as the mover sees them, her first
        // judgement of it for the mover, whether a look at the takes alone leaves that judgement as it is, and whose
        // turn it was.
        let mut sample_cells: Vec<Vec<u16>> = Vec::new();
        let mut sample_static: Vec<i32> = Vec::new();
        let mut sample_quiet: Vec<bool> = Vec::new();
        let mut sample_turns: Vec<u8> = Vec::new();
        // Each sample whole, as a position is given to her search: so that a judge outside her can be asked of it.
        let mut sample_places: Vec<Place> = Vec::new();
        let mut sample_endings: Vec<Option<i32>> = Vec::new();
        for game in 0..games {
            let a_is_first = game % 2 == 0;
            let (ta, tb) = (Table::new(entries), Table::new(entries));
            let mut sa = Searcher::fresh(&ga, b0.clone(), &ta, 1e9, Instant::now(), nodes_per_move);
            let mut sb = Searcher::fresh(&gb, b0.clone(), &tb, 1e9, Instant::now(), nodes_per_move);
            // The second side looks at as many positions as its own pace affords in the same time, where it is given.
            if nodes_per_move_b > 0 {
                sb.max_nodes = nodes_per_move_b;
            }
            let mut board = b0.clone();
            let mut taken: Vec<Vec<f32>> = Vec::new();
            let mut taken_scores: Vec<i32> = Vec::new();
            let mut outcome = None;
            let mut last_took = false;
            let mut plies = 0u32;
            for ply in 0..max_plies {
                plies = ply;
                let legal = board.legal(&ga);
                if let Some(result) = practice_outcome(&ga, &board, !legal.is_empty()) {
                    outcome = Some(result);
                    break;
                }
                // Stop an exhausted practice loop even in a game with no rule making it a draw.
                if ga.repeats_to_draw <= 1 && board.repeated(2) {
                    break;
                }
                let first_moves = (board.turn == 0) == a_is_first;
                let mut found_score = 0;
                let chosen = if ply < random_plies {
                    legal[(rng.next() % legal.len() as u64) as usize]
                } else {
                    measure_the_margin(if first_moves { &ga } else { &gb }, &board);
                    let s = if first_moves { &mut sa } else { &mut sb };
                    s.b = board.clone();
                    s.nodes = 0;
                    s.stop = false;
                    s.started = Instant::now();
                    let (best, score, _) = s.best(64, &legal);
                    found_score = if board.turn == 0 { score } else { -score };
                    best.unwrap_or(legal[0])
                };
                if ply >= random_plies && sample_every > 0 && ply % sample_every == 0 && !last_took
                    && !board.in_check(&ga, board.turn)
                {
                    sa.b = board.clone();
                    taken.push(sa.features());
                    sample_cells.push(sa.cells_seen_by_the_mover());
                    let judged = sa.evaluate();
                    // Her first judgement without the learned one: what a learned judgement is fitted on top of.
                    let first_look = judged - sa.learned_judgement();
                    // What a look at the takes alone begins from: her judgement as corrected by what her looks have
                    // found of it. A position is quiet where no take moves that. LIVE-like 26 November 2026, compared
                    // with her judgement uncorrected instead, two positions a game in her model of chess counted as
                    // quiet once corrections had gathered, against thirty-seven in a seven-square world.
                    let (stands, _) = sa.judged();
                    sa.nodes = 0;
                    sa.stop = false;
                    sa.started = Instant::now();
                    let saved_nodes = sa.max_nodes;
                    sa.max_nodes = 0;
                    let takes_settled = sa.quiesce(-INF, INF, 0);
                    sa.max_nodes = saved_nodes;
                    sample_static.push(first_look);
                    // Quiet where the takes change her judgement by no more than one quiet move could: what is left to
                    // learn there is how the pieces stand. Exactly equal is too strict for a judgement that is not a
                    // plain sum of its parts: LIVE-like 26 November 2026, her learned layer made nine in ten positions
                    // of her model of chess unquiet, where her first guess left nine in ten quiet.
                    if !first_moves {
                        // Measured already for her own look at this position.
                        measure_the_margin(&ga, &board);
                    }
                    let quiet = (takes_settled - stands).abs() <= ga.margin.load(Ordering::Relaxed);
                    sample_quiet.push(quiet);
                    sample_turns.push(board.turn as u8);
                    sample_places.push(place_of(&ga, &board));
                    if ga.endings.is_some() {
                        sample_endings.push(sa.known_ending(0).map(|score| {
                            score.signum() * if board.turn == 0 { 1 } else { -1 }
                        }));
                    }
                    // With ``deep_nodes``, what a much longer look of hers finds the position worth: her slow
                    // thinking, kept to teach her quick judgement what it would have found.
                    // With ``deep_quiet_only``, only a quiet position is given the longer look: what is gathered to
                    // teach how the pieces stand together keeps only quiet ones, and the rest keep the look the game
                    // gave them.
                    let score = if deep_nodes > 0 && (!deep_quiet_only || quiet) {
                        let saved = sa.max_nodes;
                        sa.max_nodes = deep_nodes;
                        sa.nodes = 0;
                        sa.stop = false;
                        sa.started = Instant::now();
                        let (_, deep, _) = sa.best(64, &legal);
                        sa.max_nodes = saved;
                        if board.turn == 0 { deep } else { -deep }
                    } else {
                        found_score
                    };
                    taken_scores.push(score);
                }
                last_took = chosen.taken_at != NONE;
                board.make(&ga, chosen);
            }
            if outcome.is_none() {
                let has_move = !board.legal(&ga).is_empty();
                outcome = practice_outcome(&ga, &board, has_move);
            }
            finished.push(outcome.is_some());
            // Keep the scores of legacy callers stable for games with no observed end.
            let result_first = outcome.unwrap_or(0.5);
            let a_points = if a_is_first { result_first } else { 1.0 - result_first };
            points += a_points;
            results.push(a_points);
            lengths.push(plies);
            for f in taken {
                samples.push((f, result_first));
                sample_games.push(game);
            }
            sample_scores.extend(taken_scores);
            sa.b = board.clone();
            let k = ga.kinds.len();
            final_counts.push(sa.features()[..k].to_vec());
        }
        (points, results, finished, samples, lengths, sample_games, final_counts, sample_scores, sample_cells, sample_static,
         sample_quiet, sample_turns, sample_places, sample_endings)
    });
    let d = PyDict::new_bound(py);
    d.set_item("points", points)?;
    d.set_item("results", results)?;
    d.set_item("finished", finished)?;
    d.set_item("plies", lengths)?;
    d.set_item("samples", samples)?;
    d.set_item("sample_games", sample_games)?;
    d.set_item("final_counts", final_counts)?;
    d.set_item("sample_scores", sample_scores)?;
    d.set_item("sample_cells", sample_cells)?;
    d.set_item("sample_static", sample_static)?;
    d.set_item("sample_quiet", sample_quiet)?;
    d.set_item("sample_turns", sample_turns)?;
    d.set_item("sample_places", sample_places)?;
    if !sample_endings.is_empty() {
        d.set_item("sample_endings", sample_endings)?;
    }
    d.set_item("kind_order", ga.kinds.iter().map(|k| k.letter.clone()).collect::<Vec<_>>())?;
    Ok(d.into())
}

// ── a small world of pieces worked out back from its ends ───────────────────────────────────────────────────────────
//
// The general working-out (core/cognition/what_a_small_world_comes_to.py ``worked_out_by_number``) for a world of
// pieces, compiled, since a board ending of four pieces has 33 million situations and a call back into Python for each
// would take hours. The same rules hold: a situation is named by its number and nothing else is kept of it; one no game
// reaches is never listed; no act between situations is kept; each pass settles what is one ply further from an end than
// the last, from what the passes before it settled; and what no pass settles comes to neither.

/// A placement no game reaches, never listed.
const NEVER_LISTED: i16 = i16::MIN;
/// The most pieces an ending worked out here may have.
const PIECES_AT_MOST: usize = 8;

/// What a situation of a held ending comes to, as kept (above nought won for the first side in that many plies less
/// one), where the pieces on the board are one of them.
fn held_value(g: &Game, b: &Board) -> Option<i16> {
    let held = g.endings.as_ref()?;
    if g.lines.is_some() {
        // The occupancy masks already index the compact board. Use their
        // counts and ordered set bits to name the capture's destination.
        return ending_value_by_masks(held, b.standing, b.turn, |code| b.occ_code[code]);
    }
    let mut pieces = [(0usize, 0usize, 0usize); PIECES_AT_MOST];
    let mut count = 0;
    for &sq in &g.on_board {
        let c = b.cells[sq];
        if c != EMPTY {
            let (r, col) = g.rc(sq);
            *pieces.get_mut(count)? = (side_of(c), kind_of(c), (r * g.cols + col) as usize);
            count += 1;
        }
    }
    let here = &pieces[..count];
    'endings: for e in held.iter() {
        if e.pieces.len() != here.len() {
            continue;
        }
        let mut index = 0usize;
        let mut i = 0;
        while i < e.pieces.len() {
            let piece = e.pieces[i];
            let alike = e.pieces[i..].iter().take_while(|p| **p == piece).count();
            let mut squares = [0usize; PIECES_AT_MOST];
            let mut matching = 0;
            for &(_, _, sq) in here.iter().filter(|h| (h.0, h.1) == piece) {
                squares[matching] = sq;
                matching += 1;
            }
            if matching != alike {
                continue 'endings;
            }
            squares[..matching].sort_unstable();
            for &sq in &squares[..matching] {
                index = index * e.squares + sq;
            }
            i += alike;
        }
        return e.value_at(index * 2 + b.turn);
    }
    None
}

fn ending_value_by_masks(
    held: &[EndingHeld], standing: usize, turn: usize, occupancy: impl Fn(usize) -> u64,
) -> Option<i16> {
    'tables: for ending in held.iter().filter(|ending| ending.pieces.len() == standing) {
        let mut index = 0usize;
        let mut at = 0usize;
        while at < ending.pieces.len() {
            let piece = ending.pieces[at];
            let alike = ending.pieces[at..].iter().take_while(|p| **p == piece).count();
            let mut mask = occupancy(code(piece.1, piece.0) as usize);
            if mask.count_ones() as usize != alike {
                continue 'tables;
            }
            while mask != 0 {
                index = index * ending.squares + mask.trailing_zeros() as usize;
                mask &= mask - 1;
            }
            at += alike;
        }
        return ending.value_at(index * 2 + turn);
    }
    None
}

fn held_after_simple_capture(g: &Game, board: &Board, m: Move) -> Option<i16> {
    let held = g.endings.as_ref()?;
    let from = m.from as usize;
    let to = m.to as usize;
    let taking = board.cells[from] as usize;
    let taken = board.cells[to] as usize;
    let from_bit = 1u64 << g.place[from];
    let to_bit = 1u64 << g.place[to];
    ending_value_by_masks(held, board.standing - 1, 1 - board.turn, |code| {
        let mask = board.occ_code[code];
        if code == taking {
            (mask & !from_bit) | to_bit
        } else if code == taken {
            mask & !to_bit
        } else {
            mask
        }
    })
}

struct WorkedBack {
    /// Per situation, from the first side's view: above nought won in that many plies less one, below lost, nought
    /// neither (or never listed).
    values: Vec<i16>,
    compact_index: Option<CompactEndingIndex>,
    listed: usize,
    passes: u32,
    complete: bool,
    /// Acts into an ending that was not held: what they lead to is open, so the situations they leave are never lost.
    missing: usize,
}

struct CompactEndingIndex {
    squares: usize,
    pieces: usize,
    span: usize,
    prefixes: Vec<Option<usize>>,
    run_end: [usize; PIECES_AT_MOST],
    frames: Vec<Vec<usize>>,
    distinct: Option<DistinctEndingIndex>,
}

/// Lexicographic combination ranks on the squares left by earlier groups.
/// The first square is fixed by the geometry block.
struct DistinctEndingIndex {
    bases: [usize; PIECES_AT_MOST],
    choose: Vec<[usize; PIECES_AT_MOST + 1]>,
    blocks: Vec<usize>,
    slots: usize,
}

impl DistinctEndingIndex {
    fn new(layout: &CompactEndingIndex) -> Self {
        let n = layout.pieces;
        let squares = layout.squares;
        let mut choose = vec![[0; PIECES_AT_MOST + 1]; squares + 1];
        choose[0][0] = 1;
        for at in 1..=squares {
            choose[at][0] = 1;
            for count in 1..=n.min(at) {
                choose[at][count] = choose[at - 1][count - 1] + choose[at - 1][count];
            }
        }
        let first_end = layout.run_end[0];
        let mut bases = [0; PIECES_AT_MOST];
        let (mut group, mut tail) = (first_end, 1);
        while group < n {
            let end = layout.run_end[group];
            bases[group] = choose[squares - group][end - group];
            tail *= bases[group];
            group = end;
        }
        let mut slots = 0;
        let blocks = layout.prefixes.iter().enumerate().map(|(first, base)| {
            let at = slots;
            if base.is_some() {
                slots += 2 * choose[squares - first - 1][first_end - 1] * tail;
            }
            at
        }).collect();
        Self { bases, choose, blocks, slots }
    }

    fn locate(&self, layout: &CompactEndingIndex, position: &[usize], turn: usize) -> Option<usize> {
        let first = position[0];
        let mut rank = 0usize;
        let mut group = 0;
        let fits_mask = layout.squares <= u64::BITS as usize;
        let mut occupied = 0u64;
        while group < layout.pieces {
            let end = layout.run_end[group];
            let width = if group == 0 { layout.squares - first - 1 } else { layout.squares - group };
            let mut from = 0;
            if group != 0 {
                rank *= self.bases[group];
            }
            let begin = group.max(1);
            for i in begin..end {
                let at = position[i];
                let relative = if group == 0 {
                    at - first - 1
                } else if fits_mask {
                    let bit = 1u64 << at;
                    if occupied & bit != 0 {
                        return None;
                    }
                    at - (occupied & (bit - 1)).count_ones() as usize
                } else {
                    if position[..group].contains(&at) {
                        return None;
                    }
                    at - position[..group].iter().filter(|&&used| used < at).count()
                };
                rank += self.choose[width - from][end - i] - self.choose[width - relative][end - i];
                from = relative + 1;
            }
            if fits_mask && end < layout.pieces {
                for &square in &position[group..end] {
                    occupied |= 1u64 << square;
                }
            }
            group = end;
        }
        Some(self.blocks[first] + 2 * rank + turn)
    }

    fn choose_slots(&self, remaining: usize, wanted: usize, mut rank: usize, found: &mut [usize]) {
        let mut start = 0;
        for (index, count) in (1..=wanted).rev().enumerate() {
            if count == 1 {
                // A one-element combination has one entry per rank.
                found[index] = start + rank;
                break;
            }
            let mut low = start;
            let mut high = remaining - count;
            let total = self.choose[remaining - start][count];
            while low < high {
                let middle = low + (high - low).div_ceil(2);
                if total - self.choose[remaining - middle][count] <= rank {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            rank -= total - self.choose[remaining - low][count];
            found[index] = low;
            start = low + 1;
        }
    }

    fn placement(
        &self, layout: &CompactEndingIndex, group_start: &[usize; PIECES_AT_MOST], slot: usize,
    ) -> [usize; PIECES_AT_MOST] {
        let first = self.blocks.partition_point(|&at| at <= slot) - 1;
        let mut ordinal = (slot - self.blocks[first]) / 2;
        let mut ranks = [0; PIECES_AT_MOST];
        let mut group = layout.pieces;
        while group > layout.run_end[0] {
            let start = group_start[group - 1];
            ranks[start] = ordinal % self.bases[start];
            ordinal /= self.bases[start];
            group = start;
        }
        let mut position = [0; PIECES_AT_MOST];
        position[0] = first;
        self.choose_slots(layout.squares - first - 1, group - 1, ordinal, &mut position[1..group]);
        for at in &mut position[1..group] {
            *at += first + 1;
        }
        let mut occupied = position;
        while group < layout.pieces {
            let end = layout.run_end[group];
            self.choose_slots(layout.squares - group, end - group, ranks[group], &mut position[group..end]);
            for at in &mut position[group..end] {
                for &used in &occupied[..group] {
                    if used <= *at {
                        *at += 1;
                    }
                }
            }
            occupied[group..end].copy_from_slice(&position[group..end]);
            occupied[..end].sort_unstable();
            group = end;
        }
        position
    }
}

impl CompactEndingIndex {
    fn new(squares: usize, pieces: usize, run_end: [usize; PIECES_AT_MOST], images: &[Image]) -> Self {
        let span = 2 * squares.pow((pieces - 1) as u32);
        let frames: Vec<_> = images.iter().filter(|image| image.sides.is_none()).map(|image| image.to.clone()).collect();
        let mut blocks = 0;
        let prefixes = (0..squares).map(|first| {
            (!frames.iter().any(|frame| frame[first] < first)).then(|| {
                let offset = blocks * span;
                blocks += 1;
                offset
            })
        }).collect();
        Self { squares, pieces, span, prefixes, run_end, frames, distinct: None }
    }

    fn stored_slots(&self) -> usize {
        self.distinct.as_ref().map_or_else(|| self.prefixes.iter().flatten().count() * self.span, |index| index.slots)
    }

    fn at_position(&self, position: &[usize], turn: usize) -> Option<usize> {
        let block = self.prefixes[position[0]]?;
        if let Some(index) = &self.distinct {
            index.locate(self, position, turn)
        } else {
            Some(2 * position[1..].iter().fold(0, |index, &slot| index * self.squares + slot) + block + turn)
        }
    }

    fn locate(&self, address: usize) -> Option<usize> {
        let first = address / self.span;
        if self.distinct.is_none() {
            if let Some(block) = *self.prefixes.get(first)? {
                return Some(block + address % self.span);
            }
        } else if first >= self.squares {
            return None;
        }
        let mut square = [0; PIECES_AT_MOST];
        let mut address_placement = address / 2;
        for at in square[..self.pieces].iter_mut().rev() {
            *at = address_placement % self.squares;
            address_placement /= self.squares;
        }
        let mut piece = 0;
        while piece < self.pieces {
            let end = self.run_end[piece];
            if square[piece..end].windows(2).any(|pair| pair[0] >= pair[1]) {
                return None;
            }
            piece = end;
        }
        if self.prefixes[first].is_some() {
            return self.at_position(&square[..self.pieces], address % 2);
        }
        let mut image = [0; PIECES_AT_MOST];
        for frame in &self.frames {
            for (target, &source) in image[..self.pieces].iter_mut().zip(&square[..self.pieces]) {
                *target = frame[source];
            }
            let mut piece = 0;
            while piece < self.pieces {
                let end = self.run_end[piece];
                image[piece..end].sort_unstable();
                piece = end;
            }
            if self.prefixes[image[0]].is_some() {
                return self.at_position(&image[..self.pieces], address % 2);
            }
        }
        None
    }
}

#[derive(Default)]
struct RetrogradeBatch {
    settled: Vec<(usize, i16)>,
    missing: usize,
    waiting: bool,
    expired: bool,
}

fn next_open_batch(open: &[u64], cursor: &mut usize, limit: usize, slots: &mut Vec<usize>) {
    slots.clear();
    while *cursor < open.len() * 64 && slots.len() < limit {
        let word = *cursor / 64;
        let available = open[word] & (u64::MAX << (*cursor % 64));
        if available == 0 {
            *cursor = (word + 1) * 64;
        } else {
            let slot = word * 64 + available.trailing_zeros() as usize;
            slots.push(slot);
            *cursor = slot + 1;
        }
    }
}

/// Ordered, collision-free placements, with equal pieces in increasing slots.
struct PlacementRows<'a> {
    group_start: &'a [usize],
    first_allowed: &'a [bool],
    occupied: Vec<bool>,
    placed: [usize; PIECES_AT_MOST],
    next_slot: [usize; PIECES_AT_MOST],
    depth: usize,
}

impl Iterator for PlacementRows<'_> {
    type Item = [usize; PIECES_AT_MOST];

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let depth = self.depth;
            let slot = self.next_slot[depth];
            if slot == self.occupied.len() {
                if depth == 0 {
                    return None;
                }
                self.depth -= 1;
                self.occupied[self.placed[self.depth]] = false;
                continue;
            }
            self.next_slot[depth] += 1;
            if self.occupied[slot] || (depth == 0 && !self.first_allowed[slot]) {
                continue;
            }
            self.placed[depth] = slot;
            let following = depth + 1;
            if following == self.group_start.len() {
                return Some(self.placed);
            }
            self.occupied[slot] = true;
            self.depth = following;
            self.next_slot[following] = if self.group_start[following] == following { 0 } else { slot + 1 };
        }
    }
}

/// A way of looking at the board in which an ending's rules are the same: where each of the board's squares goes, and
/// the place each piece takes among them where the two sides change places too (none where they do not).
struct Image {
    to: Vec<usize>,
    sides: Option<Vec<usize>>,
}

/// Every way of looking at the board, but as it stands, in which the rules of an ending of ``kinds`` are the same. What
/// a situation comes to is then what each of its images comes to, so one of them is worked out for all.
///
/// The board is turned over and round, with the sides as they are and changed over, and each such look is kept where
/// every kind in the ending, and every kind it may become, goes there exactly the ways it goes here, and where the row
/// on which a piece becomes another or wins is that row still. Nothing is taken on trust of what a kind is called: a
/// piece that only goes forward leaves a board its left and right, and one with a way of its own to one side, nothing.
fn images_of(g: &Game, kinds: &[(usize, usize)]) -> Vec<Image> {
    type Way = (i32, u8, bool, bool, bool, bool, i32, i32);
    let mut pairs: std::collections::BTreeSet<(usize, usize)> = kinds.iter().copied().collect();
    loop {
        let more: Vec<(usize, usize)> = pairs.iter()
            .flat_map(|&(side, k)| g.kinds[k].becomes.iter().map(move |&b| (side, b as usize)))
            .filter(|p| !pairs.contains(p)).collect();
        if more.is_empty() {
            break;
        }
        pairs.extend(more);
    }
    let ways = |side: usize, k: usize, look: &dyn Fn(i32, i32) -> (i32, i32)| -> std::collections::BTreeSet<Way> {
        g.kinds[k].steps.iter().flat_map(|s| s.deltas[side].iter().map(move |&d| {
            let down = (d + g.stride / 2).div_euclid(g.stride);
            (s, down, d - down * g.stride)
        })).map(|(s, down, across)| {
            let (down, across) = look(down, across);
            (s.rides, s.may, s.only_unmoved, s.leaves_passable, s.takes_in_passing, s.sure, down, across)
        }).collect()
    };
    let changed_over = |pieces: &[(usize, usize)]| -> Vec<(usize, usize)> {
        let mut other: Vec<(usize, usize)> = pieces.iter().map(|&(side, k)| (1 - side, k)).collect();
        other.sort_unstable();
        other
    };
    let in_order = |pieces: &[(usize, usize)]| -> Vec<(usize, usize)> {
        let mut own = pieces.to_vec();
        own.sort_unstable();
        own
    };
    // With the sides changed over, a take leads into an ending of the other side's pieces: both have to be held.
    let sides_alike = in_order(kinds) == changed_over(kinds) && g.endings.as_ref().map_or(true, |held| {
        held.iter().all(|e| held.iter().any(|o| in_order(&o.pieces) == changed_over(&e.pieces)))
    });
    let mut images = Vec::new();
    for look in 1..16usize {
        let (over, round, turned, swaps) = (look & 1 != 0, look & 2 != 0, look & 4 != 0, look & 8 != 0);
        if (turned && g.rows != g.cols) || (swaps && !sides_alike) {
            continue;
        }
        let go = |down: i32, across: i32| {
            let (down, across) = if turned { (across, down) } else { (down, across) };
            (if over { -down } else { down }, if round { -across } else { across })
        };
        let lands = |r: i32, c: i32| {
            let (r, c) = if turned { (c, r) } else { (r, c) };
            (if over { g.rows - 1 - r } else { r }, if round { g.cols - 1 - c } else { c })
        };
        let same = pairs.iter().all(|&(side, k)| {
            let there = if swaps { 1 - side } else { side };
            let kind = &g.kinds[k];
            let by_row = !kind.becomes.is_empty() || kind.wins_arriving;
            let crosses_home = match (unmoved_home_row(g, side, k), unmoved_home_row(g, there, k)) {
                (None, None) => true,
                (Some(row), Some(next)) => (0..g.cols).all(|c| lands(row, c).0 == next),
                _ => false,
            };
            ways(side, k, &go) == ways(there, k, &|down, across| (down, across))
                && crosses_home
                && (!by_row || (0..g.cols).all(|c| lands(g.far_row(side), c).0 == g.far_row(there)))
        });
        if !same {
            continue;
        }
        let to = (0..g.rows * g.cols).map(|sq| {
            let (r, c) = lands(sq / g.cols, sq % g.cols);
            (r * g.cols + c) as usize
        }).collect();
        let sides = swaps.then(|| (0..kinds.len()).map(|i| {
            let before = kinds[..i].iter().filter(|p| **p == kinds[i]).count();
            let other = (1 - kinds[i].0, kinds[i].1);
            (0..kinds.len()).filter(|&j| kinds[j] == other).nth(before).expect("as many of the other side's")
        }).collect());
        images.push(Image { to, sides });
    }
    images
}

fn unmoved_home_row(g: &Game, side: usize, kind: usize) -> Option<i32> {
    g.unmoved_home_rows.iter().find(|&&(owner, letter, _)| owner == side && letter == kind)
        .map(|&(_, _, row)| row)
}

fn warm_ending_dependencies(g: &mut Game, pieces: usize, mut available: usize, stop: impl Fn() -> bool) -> usize {
    let Some(held) = g.endings.as_ref() else { return 0 };
    let budget = available;
    // Simple captures make the closest material classes the usual hot
    // reads. Warm only whole checked files that fit the solver's spare room.
    let mut candidates: Vec<_> = held.iter().enumerate().filter_map(|(index, ending)| {
        if let EndingStorage::Disk(file) = &ending.values {
            let bytes = 2 * file.slots();
            (ending.pieces.len() <= pieces && bytes <= available).then_some((index, ending.pieces.len(), bytes))
        } else { None }
    }).collect();
    candidates.sort_unstable_by_key(|&(index, count, bytes)| (pieces.abs_diff(count + 1), bytes, index));
    let mut warmed = None;
    for (index, _, bytes) in candidates {
        if bytes > available || stop() {
            continue;
        }
        if let EndingStorage::Disk(file) = &held[index].values {
            if let Some(values) = file.verified_values(&stop) {
                warmed.get_or_insert_with(|| held.as_ref().clone())[index].values = EndingStorage::Memory(Arc::new(values));
                available -= bytes;
            }
        }
    }
    if let Some(warmed) = warmed {
        g.endings = Some(Arc::new(warmed));
    }
    budget - available
}

fn worked_back(
    g: &mut Game, kinds: &[(usize, usize)], seconds: f64, workers: usize, compact: bool, distinct: bool,
    working_bytes: Option<usize>, control: &EndingControl,
) -> WorkedBack {
    let started = Instant::now();
    control.state.warmed_dependency_bytes.store(0, Ordering::Relaxed);
    control.report(1, 0, 0);
    let stop = || control.cancelled() || started.elapsed().as_secs_f64() > seconds;
    if stop() {
        return WorkedBack { values: vec![], compact_index: None, listed: 0, passes: 0, complete: false, missing: 0 };
    }
    let n = kinds.len();
    let squares = (g.rows * g.cols) as usize;
    let room = squares.pow(n as u32) * 2;
    if kinds.iter().any(|&(side, kind)| g.kinds[kind].steps.iter().any(|step| step.leaves_passable)
        && kinds.iter().any(|&(other, kind)| side != other
            && g.kinds[kind].steps.iter().any(|step| step.takes_in_passing)))
    {
        // These placements alone cannot address all immediate successors.
        return WorkedBack { values: vec![], compact_index: None, listed: 0, passes: 0, complete: false, missing: 1 };
    }
    // Pieces alike lie next to each other, their squares rising: where each one's run begins and ends.
    let mut run_start = [0usize; PIECES_AT_MOST];
    let mut run_end = [0usize; PIECES_AT_MOST];
    for i in 0..n {
        run_start[i] = if i > 0 && kinds[i] == kinds[i - 1] { run_start[i - 1] } else { i };
    }
    for i in (0..n).rev() {
        run_end[i] = if i + 1 < n && kinds[i] == kinds[i + 1] { run_end[i + 1] } else { i + 1 };
    }
    let decode = |mut p: usize, at: &mut [usize; PIECES_AT_MOST]| {
        for i in (0..n).rev() {
            at[i] = p % squares;
            p /= squares;
        }
    };
    let encode = |at: &[usize; PIECES_AT_MOST]| -> usize { at[..n].iter().fold(0, |p, &s| p * squares + s) };
    // One situation is worked out for all its images, and what it comes to is written to each: from the side to move's
    // view it is the same in every one.
    let images = images_of(g, kinds);
    let mut layout = CompactEndingIndex::new(squares, n, run_end, &images);
    if distinct {
        layout.distinct = Some(DistinctEndingIndex::new(&layout));
    }
    let slots = layout.stored_slots();
    let bitmap_words = slots.div_ceil(64);
    let bytes_needed = slots.saturating_mul(size_of::<i16>()).saturating_add(bitmap_words * size_of::<u64>());
    if let Some(limit) = working_bytes {
        if limit < bytes_needed {
            return WorkedBack { values: vec![], compact_index: None, listed: 0, passes: 0, complete: false, missing: 0 };
        }
        let warmed = warm_ending_dependencies(g, n, limit - bytes_needed, stop);
        control.state.warmed_dependency_bytes.store(warmed, Ordering::Relaxed);
    }
    if stop() {
        return WorkedBack { values: vec![], compact_index: None, listed: 0, passes: 0, complete: false, missing: 0 };
    }
    let g: &Game = g;
    // The first sorted square determines the address block. A transformed
    // position in another block needs no full coordinate transform to order it.
    let image_first_group: Vec<Vec<usize>> = images.iter().map(|look| {
        (0..n).filter(|&slot| look.sides.as_ref().map_or(slot, |map| map[slot]) < run_end[0]).collect()
    }).collect();
    let image = |at: &[usize; PIECES_AT_MOST], turn: usize, look: &Image| -> usize {
        let mut there = [0usize; PIECES_AT_MOST];
        for i in 0..n {
            there[look.sides.as_ref().map_or(i, |sides| sides[i])] = look.to[at[i]];
        }
        for i in 0..n {
            if run_start[i] == i {
                there[i..run_end[i]].sort_unstable();
            }
        }
        encode(&there) * 2 + if look.sides.is_some() { 1 - turn } else { turn }
    };
    let empty = PosD { cells: vec![], turn: 0, unmoved: vec![], passable: None, count: 0, history: vec![], wary: None,
                       expected: vec![] };
    let mut b = Board::from(g, &empty).expect("an empty board of the family");
    // The squares the last placement filled, emptied before the next: none before the first, for a square past the
    // board's edge is never emptied.
    let mut last = [0usize; PIECES_AT_MOST];
    let mut filled = 0usize;
    let homes: Vec<_> = kinds.iter().map(|&(side, kind)| unmoved_home_row(g, side, kind)).collect();
    let has_homes = homes.iter().any(Option::is_some);
    let above_origin = |placement: &[usize]| kinds.iter().zip(&homes).zip(placement)
        .all(|((&(side, _), &home), &slot)| home.map_or(true, |row| {
            let actual = slot as i32 / g.cols;
            if side == 0 { actual >= row } else { actual <= row }
        }));
    let homes = &homes;
    let mut place = move |b: &mut Board, at: &[usize; PIECES_AT_MOST], turn: usize| {
        for &sq in &last[..filled] {
            b.set_cell(g, sq, EMPTY);
            b.unmoved[sq] = false;
        }
        filled = n;
        b.hash = if turn == 1 { g.zob_turn } else { 0 };
        b.royal[0].clear();
        b.royal[1].clear();
        for (i, &(side, k)) in kinds.iter().enumerate() {
            let sq = g.sq(at[i] as i32 / g.cols, at[i] as i32 % g.cols);
            let piece = code(k, side);
            b.set_cell(g, sq, piece);
            b.hash ^= g.zob_piece[piece as usize * g.size + sq];
            b.unmoved[sq] = homes[i] == Some(at[i] as i32 / g.cols);
            if b.unmoved[sq] {
                b.hash ^= g.zob_unmoved[sq];
            }
            if g.is_royal(piece) {
                b.royal[side].push(sq as u16);
            }
            last[i] = sq;
        }
        b.turn = turn;
        b.standing = n;
        b.passable = None;
        b.count = 0;
        b.history.clear();
        last
    };
    let mut at = [0usize; PIECES_AT_MOST];
    let mut legal = Vec::new();
    let mut listed = 0usize;
    let mut frontier_open = 0usize;
    // A geometry that does not exchange sides keeps the first coordinate
    // group. If it takes its first square below this one, the first
    // sorted square of that image is at least as early. Skip the entire
    // address prefix, including every choice of the remaining pieces.
    let first_allowed: Vec<_> = layout.prefixes.iter().map(Option::is_some).collect();
    // Keep the suffix blocks of admitted prefixes during the solve. A lookup
    // outside those blocks uses an equivalent occupied placement.
    let span = layout.span;
    let stored_first: Vec<_> = (0..squares).filter(|&first| first_allowed[first]).collect();
    let geometric_index = |raw: usize| layout.prefixes[raw / span].map(|start| start + raw % span);
    let stored = |raw: usize| {
        let open_index = geometric_index(raw)?;
        if !distinct {
            return Some(open_index);
        }
        let mut placement = [0; PIECES_AT_MOST];
        decode(raw / 2, &mut placement);
        layout.at_position(&placement[..n], raw % 2)
    };
    let placement_at = |slot: usize| {
        if let Some(index) = &layout.distinct {
            index.placement(&layout, &run_start, slot)
        } else {
            let mut at = [0; PIECES_AT_MOST];
            decode((stored_first[slot / span] * span + slot % span) / 2, &mut at);
            at
        }
    };
    let first_frame: Vec<_> = (0..squares).map(|first| images.iter()
        .filter(|look| look.sides.is_none() && first_allowed[look.to[first]])
        .min_by_key(|look| look.to[first])).collect();
    let equivalent = |at: &[usize; PIECES_AT_MOST], turn: usize| {
        (if distinct { layout.at_position(&at[..n], turn) } else { stored(encode(at) * 2 + turn) })
            .or_else(|| first_frame[at[0]].and_then(|look| stored(image(at, turn, look))))
            .or_else(|| images.iter().find_map(|look| stored(image(at, turn, look))))
    };
    // Values are from the side to move's view while working. The magnitude
    // records the proving pass. An open position and a terminal draw both
    // prevent a forced loss, so they can share zero.
    let mut value = vec![NEVER_LISTED; slots];
    let mut open = vec![0u64; bitmap_words];
    let placements = PlacementRows {
        group_start: &run_start[..n],
        first_allowed: &first_allowed,
        occupied: vec![false; squares],
        placed: [0; PIECES_AT_MOST],
        next_slot: [0; PIECES_AT_MOST],
        depth: 0,
    };
    // Listing: each placement that a game can reach, and the ends among them.
    let mut listing_complete = true;
    for (checked, (placement, turn)) in placements.flat_map(|row| [(row, 0), (row, 1)]).enumerate() {
        if checked % 65_536 == 0 {
            control.state.listed.store(listed, Ordering::Relaxed);
        }
        if checked % 1024 == 0 && stop() {
            listing_complete = false;
            break;
        }
        let idx = encode(&placement) * 2 + turn;
        if has_homes && !above_origin(&placement[..n]) {
            continue;
        }
        if images.iter().zip(&image_first_group).any(|(look, sources)| {
            let first = sources.iter().map(|&slot| look.to[placement[slot]]).min().expect("an occupied first group");
            first < placement[0] || (first == placement[0] && image(&placement, turn, look) < idx)
        }) {
            continue;
        }
        let occupied = place(&mut b, &placement, turn);
        // A side whose royal piece stands attacked on the other side's turn: no game reaches it.
        if b.in_check(g, 1 - turn) {
            continue;
        }
        // Whichever side has arrived has won, whoever is to move, as her rules say; that both have, no game reaches.
        let arrived = if g.arrival_wins { (0..2).find(|&side| b.arrived(g, side)) } else { None };
        if arrived == Some(0) && b.arrived(g, 1) {
            continue;
        }
        let worth = if let Some(side) = arrived {
            if side == turn { 1 } else { -1 }
        } else {
            if !b.has_legal_from(g, &occupied[..n], &mut legal) {
                if b.in_check(g, turn) || !g.no_move_draws { -1 } else { 0 }
            } else {
                let active = stored(idx).expect("a listed placement has an admitted address");
                open[active / 64] |= 1u64 << (active % 64);
                frontier_open += 1;
                0
            }
        };
        // Counted one by one: a situation that is its own image in some looks has fewer of them.
        let mut orbit = [0usize; 16];
        for (slot, there) in orbit.iter_mut().zip(std::iter::once(idx)
                .chain(images.iter().map(|look| image(&placement, turn, look)))) {
            *slot = there;
        }
        let orbit = &mut orbit[..images.len() + 1];
        orbit.sort_unstable();
        listed += 1 + orbit.windows(2).filter(|pair| pair[0] != pair[1]).count();
        for &there in orbit.iter() {
            if let Some(index) = stored(there) {
                value[index] = worth;
            }
        }
    }
    let evaluate = |slots: &[usize], values: &[i16], pass: u16| {
        let (mut board, mut place) = (b.clone(), place.clone());
        let mut legal = Vec::new();
        let mut result = RetrogradeBatch::default();
        for (checked, &slot) in slots.iter().enumerate() {
            if checked % 1024 == 0 && stop() {
                result.expired = true;
                break;
            }
            let at = placement_at(slot);
            let turn = slot % 2;
            let occupied = place(&mut board, &at, turn);
            board.legal_from(g, &occupied[..n], &mut legal);
            let (mut best_win, mut all_lost, mut worst) = (i32::MAX, true, 0i32);
            for &m in &legal {
                // What the act leads to, from its own mover's view, where it was settled before this pass.
                let child: Option<i16> = if m.taken_at == NONE && m.becomes == 0 && m.partner_from == NONE
                    && m.n_more == 0
                {
                    let (fr, fc) = g.rc(m.from as usize);
                    let (tr, tc) = g.rc(m.to as usize);
                    let (from, to) = ((fr * g.cols + fc) as usize, (tr * g.cols + tc) as usize);
                    let i = (0..n).find(|&i| at[i] == from && kinds[i].0 == turn).expect("the piece that moved");
                    let mut c = at;
                    c[i] = to;
                    c[run_start[i]..run_end[i]].sort_unstable();
                    let Some(cidx) = equivalent(&c, 1 - turn) else {
                        result.missing += 1;
                        all_lost = false;
                        continue;
                    };
                    let v = values[cidx];
                    if v == NEVER_LISTED {
                        result.missing += 1;
                        all_lost = false;
                        continue;
                    }
                    // A child must have been forced strictly earlier. A value found in
                    // this pass has magnitude pass + 1 and cannot influence the pass.
                    (v.unsigned_abs() <= pass).then_some(v)
                } else {
                    let held = if g.lines.is_some() && m.taken_at == m.to && m.becomes == 0 && m.partner_from == NONE
                        && m.n_more == 0
                    {
                        held_after_simple_capture(g, &board, m)
                    } else {
                        let u = board.make(g, m);
                        let found = held_value(g, &board);
                        board.unmake(g, u);
                        found
                    };
                    match held {
                        None => {
                            result.missing += 1;
                            None
                        }
                        Some(v) => {
                            let cv = if turn == 1 { v } else { -v };
                            let plies = (cv.unsigned_abs() as i32 - 1).max(0);
                            if cv == 0 || plies < pass as i32 {
                                Some(cv)
                            } else {
                                result.waiting = true;
                                None
                            }
                        }
                    }
                };
                match child {
                    Some(cv) if cv < 0 => best_win = best_win.min(cv.unsigned_abs() as i32),
                    Some(cv) if cv > 0 => worst = worst.max(cv as i32),
                    _ => all_lost = false,
                }
                // The first pass checked every successor of every open
                // placement. A shorter win would already have removed
                // this placement from the frontier.
                if pass > 1 && best_win == pass as i32 {
                    break;
                }
            }
            let worth = if best_win != i32::MAX {
                (best_win + 1) as i16
            } else if all_lost {
                -((worst + 1) as i16)
            } else {
                continue;
            };
            result.settled.push((encode(&at) * 2 + turn, worth));
        }
        result
    };
    let mut pass = 0u16;
    let mut complete = listing_complete;
    let mut missing = 0usize;
    let batch_limit = workers * 32_768;
    let mut batch = Vec::with_capacity(batch_limit);
    'passes: while listing_complete {
        if pass >= (i16::MAX - 1) as u16 || stop() {
            complete = false;
            break;
        }
        pass += 1;
        control.state.frontier_checked.store(0, Ordering::Relaxed);
        control.state.frontier_size.store(frontier_open, Ordering::Relaxed);
        control.report(2, listed, pass as usize);
        let mut frontier_checked = 0;
        let mut changed = false;
        let mut waiting = false;
        // Every worker reads the same completed distances. The current
        // pass's answers cannot change any other decision in that pass.
        // Batches bound the amount of unpublished work even on large boards.
        let mut cursor = 0;
        loop {
            next_open_batch(&open, &mut cursor, batch_limit, &mut batch);
            if batch.is_empty() {
                break;
            }
            let results = if workers == 1 || batch.len() < 8192 {
                vec![evaluate(&batch, &value, pass)]
            } else {
                let prior = &value;
                std::thread::scope(|scope| {
                    let evaluate = &evaluate;
                    let handles: Vec<_> = batch.chunks(batch.len().div_ceil(workers))
                        .map(|slots| scope.spawn(move || evaluate(slots, prior, pass))).collect();
                    handles.into_iter().map(|handle| handle.join().expect("retrograde batch")).collect()
                })
            };
            for result in results {
                missing += result.missing;
                if result.expired {
                    complete = false;
                    break 'passes;
                }
                waiting |= result.waiting;
                changed |= !result.settled.is_empty();
                frontier_open -= result.settled.len();
                for (idx, worth) in result.settled {
                    let active = stored(idx).expect("a settled placement has an admitted address");
                    open[active / 64] &= !(1u64 << (active % 64));
                    decode(idx / 2, &mut at);
                    for there in std::iter::once(idx).chain(images.iter().map(|look| image(&at, idx % 2, look))) {
                        if let Some(index) = stored(there) {
                            value[index] = worth;
                        }
                    }
                }
            }
            frontier_checked += batch.len();
            control.state.frontier_checked.store(frontier_checked, Ordering::Relaxed);
        }
        if missing > 0 || (!changed && !waiting) {
            break;
        }
    }
    if !complete || missing != 0 {
        return WorkedBack { values: vec![], compact_index: None, listed, passes: pass as u32, complete: false, missing };
    }
    if compact {
        return WorkedBack { values: value, compact_index: Some(layout), listed, passes: pass as u32,
                            complete, missing };
    }
    // Export the original stable address layout only after all passes settle.
    // A position absent from the proof and a drawn position are both zero in that layout.
    if value.len() == room {
        for (idx, v) in value.iter_mut().enumerate() {
            *v = if *v == NEVER_LISTED { 0 } else if idx % 2 == 1 { -*v } else { *v };
        }
    } else {
        let mut output = vec![0i16; room];
        for (prefix, chunk) in stored_first.into_iter().zip(value.chunks(span)) {
            for (suffix, &v) in chunk.iter().enumerate() {
                if suffix % 65_536 == 0 && stop() {
                    return WorkedBack { values: vec![], compact_index: None, listed, passes: pass as u32,
                                        complete: false, missing };
                }
                if v == NEVER_LISTED || v == 0 {
                    continue;
                }
                let idx = prefix * span + suffix;
                decode(idx / 2, &mut at);
                for there in std::iter::once(idx).chain(images.iter().map(|look| image(&at, idx % 2, look))) {
                    output[there] = if there % 2 == 1 { -v } else { v };
                }
            }
        }
        value = output;
    }
    WorkedBack { values: value, compact_index: None, listed, passes: pass as u32, complete, missing }
}

#[derive(Default)]
struct EndingProgress {
    cancelled: AtomicBool,
    stage: AtomicU8,
    listed: AtomicUsize,
    pass: AtomicUsize,
    frontier_checked: AtomicUsize,
    frontier_size: AtomicUsize,
    warmed_dependency_bytes: AtomicUsize,
}

#[derive(Clone)]
#[pyclass(frozen)]
struct EndingControl {
    state: Arc<EndingProgress>,
}

impl EndingControl {
    fn report(&self, stage: u8, listed: usize, pass: usize) {
        self.state.listed.store(listed, Ordering::Relaxed);
        self.state.pass.store(pass, Ordering::Relaxed);
        self.state.stage.store(stage, Ordering::Release);
    }
}

#[pymethods]
impl EndingControl {
    #[new]
    fn new() -> Self {
        Self { state: Arc::new(EndingProgress::default()) }
    }

    fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Relaxed);
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::Relaxed)
    }

    /// The number of representatives processed in the current or most recent pass.
    fn frontier_progress(&self) -> (usize, usize) {
        let checked = self.state.frontier_checked.load(Ordering::Relaxed);
        let total = self.state.frontier_size.load(Ordering::Relaxed);
        (checked.min(total), total)
    }

    fn warmed_dependency_bytes(&self) -> usize {
        self.state.warmed_dependency_bytes.load(Ordering::Relaxed)
    }

    fn progress(&self) -> (&'static str, usize, usize) {
        let stage = match self.state.stage.load(Ordering::Acquire) {
            1 => "listing",
            2 => "solving",
            3 => "complete",
            4 => "unresolved",
            _ => "ready",
        };
        (stage, self.state.listed.load(Ordering::Relaxed), self.state.pass.load(Ordering::Relaxed))
    }
}

#[pyclass(frozen)]
struct EndingValueBuffer {
    values: Arc<Vec<i16>>,
    compact_index: Option<Arc<CompactEndingIndex>>,
    description: String,
    kinds: Vec<(usize, usize)>,
}

#[pyclass(frozen)]
struct EndingPagedBuffer {
    description: String,
    kinds: Vec<(usize, usize)>,
    values: Arc<ending_pages::EndingPages>,
    compact_index: Option<Arc<CompactEndingIndex>>,
}

#[pymethods]
impl EndingPagedBuffer {
    fn value_at(&self, py: Python<'_>, address: usize) -> Option<i16> {
        py.allow_threads(|| lookup_paged_value(&self.values, self.compact_index.as_deref(), address))
    }

    fn compact_rules(&self) -> Option<&str> {
        self.compact_index.as_ref().map(|_| self.description.as_str())
    }
}

/// Open a retained dense or indexed artifact using an open descriptor and committed page digests.
#[pyfunction]
#[pyo3(signature = (description, pieces, descriptor, hashes, compact_schema=None))]
fn paged_ending(
    py: Python<'_>, description: &str, pieces: Vec<(usize, String)>, descriptor: i32, hashes: Vec<Vec<u8>>,
    compact_schema: Option<&str>,
) -> PyResult<EndingPagedBuffer> {
    let (g, kinds) = ending_scope(description, pieces, true)?;
    let layout = py.allow_threads(|| match compact_schema {
        Some("geometry-blocks-v1") => restored_ending_index(&g, &kinds, false).map(Some),
        Some("distinct-geometry-v2") => restored_ending_index(&g, &kinds, true).map(Some),
        None => Ok(None),
        _ => Err(PyValueError::new_err("unknown retained ending layout")),
    })?;
    let slots = if let Some(index) = &layout {
        index.stored_slots()
    } else {
        (g.rows as usize * g.cols as usize).pow(kinds.len() as u32) * 2
    };
    let length = slots.checked_mul(2)
        .ok_or_else(|| PyValueError::new_err("the artifact exceeds the addressable length"))?;
    let pages = hashes.into_iter().map(|digest| {
        digest.try_into().map_err(|_| PyValueError::new_err("an ending page requires a SHA-256 digest"))
    }).collect::<PyResult<Vec<[u8; 32]>>>()?;
    let values = ending_pages::EndingPages::open(descriptor, length, pages)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(EndingPagedBuffer { description: description.to_owned(), kinds, values: Arc::new(values), compact_index: layout })
}

#[pymethods]
impl EndingValueBuffer {
    #[getter]
    fn compact(&self) -> bool {
        self.compact_index.is_some()
    }

    fn compact_rules(&self) -> Option<&str> {
        self.compact_index.as_ref().map(|_| self.description.as_str())
    }

    fn compact_schema(&self) -> Option<&str> {
        self.compact_index.as_ref().map(|index| {
            if index.distinct.is_some() { "distinct-geometry-v2" } else { "geometry-blocks-v1" }
        })
    }

    fn value_at(&self, address: usize) -> Option<i16> {
        lookup_ending_value(&self.values, self.compact_index.as_deref(), address)
    }

    /// Read a bounded piece of the stable dense projection for an old reference checker.
    fn dense_range(&self, py: Python<'_>, start: usize, stop: usize) -> PyResult<PyObject> {
        let room = self.compact_index.as_ref().map_or(self.values.len(), |layout| layout.squares * layout.span);
        if stop < start || stop > room || stop - start > 524_288 {
            return Err(PyValueError::new_err("a dense range must be inside the ending and contain at most 524288 slots"));
        }
        let result: Vec<u8> = py.allow_threads(|| (start..stop).flat_map(|address| {
            self.value_at(address).unwrap_or(0).to_le_bytes()
        }).collect());
        Ok(PyBytes::new_bound(py, &result).into_any().unbind())
    }

    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: std::os::raw::c_int)
                           -> PyResult<()> {
        let values = &slf.get().values;
        let length = isize::try_from(std::mem::size_of_val(values.as_slice()))
            .map_err(|_| PyValueError::new_err("the ending exceeds Python's buffer size"))?;
        // FillInfo retains the frozen owner for the lifetime of the view.
        // The allocation is stable and exposed only as a read-only byte array.
        let status = ffi::PyBuffer_FillInfo(
            view, slf.as_ptr(), values.as_ptr() as *mut _, length, 1, flags,
        );
        if status < 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

fn ending_scope(description: &str, pieces: Vec<(usize, String)>, wide: bool) -> PyResult<(Game, Vec<(usize, usize)>)> {
    let f: FamilyD = serde_json::from_str(description).map_err(|e| PyValueError::new_err(format!("description: {e}")))?;
    let squares = usize::try_from(f.rows).ok().and_then(|rows| {
        usize::try_from(f.columns).ok().and_then(|cols| rows.checked_mul(cols))
    }).filter(|&size| size > 0).ok_or_else(|| PyValueError::new_err("ending dimensions must be positive"))?;
    if pieces.is_empty() || pieces.len() > PIECES_AT_MOST || squares.checked_pow(pieces.len() as u32)
        .is_none_or(|room| room > if wide { usize::MAX / 2 } else { 1usize << 31 }) {
        return Err(PyValueError::new_err("too many situations to list"));
    }
    let mut kinds = Vec::with_capacity(pieces.len());
    for (side, letter) in pieces {
        if side > 1 {
            return Err(PyValueError::new_err("a piece must belong to a side of the board"));
        }
        let kind = f.kinds.iter().position(|row| row.letter == letter)
            .ok_or_else(|| PyValueError::new_err(format!("unknown kind {letter}")))?;
        kinds.push((side, kind));
    }
    let g = Game::new(&f, &WeightsD::default()).map_err(PyValueError::new_err)?;
    Ok((g, kinds))
}

fn restored_ending_index(g: &Game, kinds: &[(usize, usize)], distinct: bool) -> PyResult<Arc<CompactEndingIndex>> {
    let n = kinds.len();
    let mut run_end = [0; PIECES_AT_MOST];
    for i in (0..n).rev() {
        run_end[i] = if i + 1 < n && kinds[i] == kinds[i + 1] { run_end[i + 1] } else { i + 1 };
    }
    let mut index = CompactEndingIndex::new((g.rows * g.cols) as usize, n, run_end, &images_of(g, kinds));
    if distinct {
        if n > index.squares {
            return Err(PyValueError::new_err("distinct places need at least as many squares as pieces"));
        }
        index.distinct = Some(DistinctEndingIndex::new(&index));
    }
    Ok(Arc::new(index))
}

#[pyfunction]
#[pyo3(signature = (description, pieces, raw, distinct=false))]
fn restore_compact_ending(
    description: &str, pieces: Vec<(usize, String)>, raw: &Bound<'_, PyBytes>, distinct: bool,
) -> PyResult<EndingValueBuffer> {
    let (g, kinds) = ending_scope(description, pieces, distinct)?;
    let index = restored_ending_index(&g, &kinds, distinct)?;
    let data = raw.as_bytes();
    if data.len() != index.stored_slots() * 2 {
        return Err(PyValueError::new_err("the compact ending body has the wrong size"));
    }
    Ok(EndingValueBuffer {
        values: Arc::new(data.chunks_exact(2).map(|pair| i16::from_ne_bytes([pair[0], pair[1]])).collect()),
        compact_index: Some(index),
        description: description.to_owned(),
        kinds,
    })
}

/// Every placement of ``pieces`` (side, kind letter, in the order its situations are named by) on the family's board,
/// with either side to move, worked out back from the ends: as little-endian 16-bit numbers, one a situation numbered
/// placement times two plus the side to move, above nought won for the first side in that many plies less one, below
/// nought lost, nought neither. What a take or a piece that becomes another leads into is read from the endings held
/// under ``endings``. With what was listed, how many passes it took, whether it finished within ``seconds``, and how
/// many acts led into an ending not held. Incomplete results have an empty value array.
/// With copy_values disabled, the immutable value buffer transfers to Python without copying.
/// With compact enabled, that buffer keeps the admitted blocks. Read legacy addresses through
/// value_at or dense_range. Only compact reads distinguish a draw from an unlisted address.
#[pyfunction]
#[pyo3(signature = (description, pieces, endings="", seconds=3600.0, workers=1, copy_values=true, compact=false,
                    distinct=false, working_bytes=None, control=None))]
fn work_out_ending(py: Python<'_>, description: &str, pieces: Vec<(usize, String)>, endings: &str, seconds: f64,
                   workers: usize, copy_values: bool, compact: bool, distinct: bool, working_bytes: Option<usize>,
                   control: Option<PyRef<'_, EndingControl>>)
                   -> PyResult<(PyObject, usize, u32, bool, usize)> {
    let (mut g, kinds) = ending_scope(description, pieces, distinct && working_bytes.is_some())?;
    if !endings.is_empty() {
        g.endings = ENDINGS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().get(endings).cloned();
        g.endings_most = g.endings.as_ref().map_or(0, |e| e.iter().map(|x| x.pieces.len()).max().unwrap_or(0));
    }
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(PyValueError::new_err("the ending needs a finite nonnegative time budget"));
    }
    if !(1..=8).contains(&workers) {
        return Err(PyValueError::new_err("an ending may use between one and eight workers"));
    }
    if compact && copy_values {
        return Err(PyValueError::new_err("compact values need their indexed native buffer"));
    }
    if distinct && (!compact || kinds.len() > (g.rows * g.cols) as usize) {
        return Err(PyValueError::new_err("distinct places need an indexed buffer and enough squares"));
    }
    if seconds == 0.0 {
        return Ok((PyBytes::new_bound(py, &[]).into_any().unbind(), 0, 0, false, 0));
    }
    let control = control.map_or_else(EndingControl::new, |bound| EndingControl::clone(&bound));
    let mut worked = py.allow_threads(|| {
        worked_back(&mut g, &kinds, seconds, workers, compact, distinct, working_bytes, &control)
    });
    control.report(if worked.complete { 3 } else { 4 }, worked.listed, worked.passes as usize);
    let payload = if copy_values {
        PyBytes::new_bound_with(py, 2 * worked.values.len(), |buffer| {
            for (row, value) in buffer.chunks_exact_mut(2).zip(worked.values) {
                row.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        })?.into_any().unbind()
    } else {
        if cfg!(target_endian = "big") {
            for value in &mut worked.values {
                *value = value.to_le();
            }
        }
        Py::new(py, EndingValueBuffer {
            values: Arc::new(worked.values),
            description: if compact { description.to_owned() } else { String::new() },
            kinds: if compact { kinds } else { vec![] },
            compact_index: worked.compact_index.map(Arc::new),
        })?.into_any()
    };
    Ok((payload, worked.listed, worked.passes, worked.complete, worked.missing))
}

#[pymodule]
fn aura_board_search(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(perft, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(prove, m)?)?;
    m.add_class::<Judgement>()?;
    m.add_function(wrap_pyfunction!(exchange, m)?)?;
    m.add_function(wrap_pyfunction!(hold_endings, m)?)?;
    m.add_class::<EndingValueBuffer>()?;
    m.add_class::<EndingControl>()?;
    m.add_function(wrap_pyfunction!(paged_ending, m)?)?;
    m.add("ENDING_PAGE_BYTES", ending_pages::ENDING_PAGE_BYTES)?;
    m.add("BOARD_ENDING_TEACHER", true)?;
    m.add_function(wrap_pyfunction!(release_endings, m)?)?;
    m.add("ENDGAME_HOME_RIGHTS", true)?;
    m.add("ENDGAME_DIRECTIONAL_ORIGINS", true)?;
    m.add("ENDGAME_PARALLEL", true)?;
    m.add("ENDGAME_NATIVE_VALUES", true)?;
    m.add("ENDGAME_WIDE_ADDRESS", true)?;
    m.add_function(wrap_pyfunction!(work_out_ending, m)?)?;
    m.add_function(wrap_pyfunction!(restore_compact_ending, m)?)?;
    m.add_function(wrap_pyfunction!(beyond_counts, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(let_go_of_the_table, m)?)?;
    m.add_function(wrap_pyfunction!(room_of_the_table, m)?)?;
    m.add_function(wrap_pyfunction!(self_play, m)?)?;
    m.add_function(wrap_pyfunction!(habits_as_set, m)?)?;
    m.add_function(wrap_pyfunction!(hold_layer, m)?)?;
    m.add_function(wrap_pyfunction!(seen_as_practice_sees, m)?)?;
    m.add_function(wrap_pyfunction!(a_layer_fitted::a_layer_fitted, m)?)?;
    Ok(())
}


/// What a finished depth shows of whether another would change its answer, as the curve reads it (`Habits`, the flip_
/// ones): how often the answer has changed lately, how many depths it has held, how far the score just fell in margins,
/// the depth, and the share of its positions looked at under the move it chose.
#[derive(Clone, Copy)]
struct Signs {
    changes: f64,
    held: i32,
    fell_by: f64,
    depth: i32,
    share: f64,
}

impl Signs {
    /// The chance that the next depth changes the answer.
    fn chance(&self, h: &Habits) -> f64 {
        let z = h.flip_level + h.flip_changes * self.changes + h.flip_held * self.held.min(6) as f64
            + h.flip_fell * self.fell_by + h.flip_depth * self.depth as f64 + h.flip_share * self.share;
        1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
    }

    /// The chance that any depth still to come changes the answer, each taken to hold it: the next, whether or not it
    /// would end in time, since one broken off partway may have changed it, and those after it that would end within
    /// ``seconds``, up to ``deepest``. They are timed from those gone by (`next_depth_takes`); 1 where that cannot say.
    /// Counting only depths foretold to end took an answer that had just changed for settled once the next would not
    /// fit: of 17 looks so ended, 6 had a chance of 0.05 to 0.35 at the next depth alone, and over 40 games of hers
    /// against herself the side that stopped so scored 0.40.
    fn chance_of_any_to_come(&self, h: &Habits, iterations: &[(i32, i32, bool, u64, f64)], deepest: i32, seconds: f64) -> f64 {
        let n = iterations.len();
        let mut takes = next_depth_takes(iterations);
        if takes <= 0.0 {
            return 1.0;
        }
        let last = iterations[n - 1].3.saturating_sub(iterations[n - 2].3).max(1) as f64 / 1000.0;
        let grows = (takes / last).max(1.05);
        let mut at = iterations[n - 1].3 as f64 / 1000.0;
        let (mut to_come, mut holds) = (*self, 1.0);
        while to_come.depth < deepest {
            at += takes;
            if at > seconds && to_come.depth > self.depth {
                break;
            }
            holds *= 1.0 - to_come.chance(h);
            to_come = Signs { changes: to_come.changes * h.unsteady_kept, held: to_come.held + 1, fell_by: 0.0,
                              depth: to_come.depth + 1, share: to_come.share };
            takes *= grows;
        }
        1.0 - holds
    }
}

/// What the next depth of a look will take, in seconds, foretold from the depths it has finished (each as the
/// milliseconds since the look began at which it finished): the last depth's time, grown by the middle of the last
/// three growths from one depth to the next, and never quicker than the last. Nought where fewer than three depths have
/// finished, which foretells nothing.
fn next_depth_takes(iterations: &[(i32, i32, bool, u64, f64)]) -> f64 {
    let n = iterations.len();
    if n < 3 {
        return 0.0;
    }
    let took = |i: usize| iterations[i].3.saturating_sub(if i > 0 { iterations[i - 1].3 } else { 0 }) as f64;
    let mut growths: Vec<f64> = (n.saturating_sub(3).max(1)..n)
        .filter(|&i| took(i - 1) > 0.0)
        .map(|i| took(i) / took(i - 1))
        .collect();
    if growths.is_empty() {
        return 0.0;
    }
    growths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    took(n - 1) / 1000.0 * growths[growths.len() / 2].max(1.0)
}
