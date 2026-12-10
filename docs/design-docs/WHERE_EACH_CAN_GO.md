# Where each can go

Bryan, 9 December 2026, after marking up a draughts board with arrows: a
player who "got to see the directions each piece could move outlined
simultaneously along with the paths of their pieces, see intersections, see
clean areas of the board, see when their piece sits directly in the path of
others". The same holds in a world that does not wait. A walker goes side to
side; the thing she plays goes three ways and jumps, and "jump is just a word
for an extra dimension of movement".

This is the arithmetic she uses to see that, in any world, before she acts.

## What she computes

For every mover, hers and theirs, a **field of arrival**: how soon it can be at
each place within the moment she looks ahead. Places are whatever the world
has. In a world that does not wait they are cells of the picture, each the size
of her own body. On a board they are squares. They can also be states that
are not places at all, such as a room and whether she holds its key.

| Question | What answers it | Code |
|---|---|---|
| Where can a thing be, and how soon? | How far its kind was seen to get in spans of each length, by which way it was heading | `Ranges`, `TravelSeen`, `reach_of` |
| And where nothing has lasted long enough to say? | The hull of the goings its kind has been seen to have, held by its speed along 16 directions | `Capability`, `capability_of` |
| Where can a shot be before it is fired? | Where its kind comes out of its sender, and how far its kind gets | `TravelSeen.sent_by`, `what_she_sees` |
| Where can she be? | The paths of every plan she imagines: keys held, presses, and their mix | `what_she_sees` |
| Where can a piece be? | The fewest of its own moves to each square | `time_to_reach` |
| Who gets where first, and by how much? | The two sides' fields laid over each other | `overlay`, `Overlay.first`, `Overlay.margin` |
| Is she in something's path? | What could be where she stands now, and how soon | `Overlay.in_its_path`, `if_it_stays` |
| Where is it clean? | The places she reaches before anything that costs her can | `Overlay.clean` |
| Which place keeps her options? | From each place, how many clean places she could still reach | `Overlay.ways_out` |
| What can't she get away from? | A costly thing that can be wherever she can be within the moment | `Overlay.unavoidable` |
| Which readings are thin? | A kind's ways read from fewer than 59 goings | `Capability.known`, `Overlay.unsure` |
| What stands in a line's way? | On a board: the pieces whose leaving opens a line, either side's | `in_the_way`, `held_in_place`, `opened_by_moving` |

The cognition modules know no game. `core/cognition/where_each_can_be.py`
works from a line through higher-dimensional spaces. The default high-dimensional envelope uses axes and pairwise diagonals. `core/cognition/where_forces_can_meet.py`
works on any network of places. `core/cognition/what_each_was_seen_to_cover.py`
learns ranges from any places seen over time: a picture's tracker feeds it
today, and a map of vehicles, a log of positions or a robot's joint angles
could feed it the same way. The world adapter is
`core/agency/the_ways_each_can_go.py` and the board adapter is
`what_she_sees_on_a_board` in `core/agency/where_pieces_can_meet.py`.

## Ranges

Speed says where a thing could be if it went on forever, and few things do. A
walker turns back at the end of its round. A hopper goes a few paces and
stops. A thrown thing falls in an arc, and a shot is gone after a set distance.
None of these is named in the code. For each kind, every span of 0.15 s, 0.3 s
and so on up to the moment she looks ahead is kept with what the thing covered
in it, and the reach at each time is the hull of those. A walker on a round of
100 is never more than 100 from where it was, however long it walks. A shot's
reach at a quarter second has no place behind it, because a shot cannot hover.

Spans are read by which way the thing was heading when they began, so one
going left now gets left first. Where one heading has too little to hold, all
headings together are used. Where no span has been seen at all, the speed hull
stands in.

A thing born touching an older one is kept as sent by that one's kind, along
with where on it the new one came out. Where more than half of a kind's births
came out of one kind, that kind sends it. A shot whose kind costs her is then in
her view before it is fired. Its reach starts from where it comes out of each
sender in sight and runs as far as its kind gets.

On a board none of this has to be learned. A kind's range is in its rules: a
king's one step, a rider's two squares, a rook's whole line, a knight's leap,
draughts' jump again.

## The work it rests on

- **Forward reachable sets** (Mitchell, Bayen and Tomlin, 2005). A field of
  arrival is a reachable set kept with its times.
- **Support functions of convex sets** (Le Guernic and Girard, 2010). A kind
  only ever seen going side to side has no speed upward, so no place above it
  is ever in its reach. That is why a walker cannot swerve up into her jump: its
  swerve allowance applies only along the axes its kind has been seen to move.
- **Configuration space** (Lozano-Pérez, 1983). Each body is grown by the
  other's half size, so whether they touch becomes whether a point is in a
  region.
- **Dominant regions** (Taki and Hasegawa, 2000) and **pitch control**
  (Spearman, 2018). These give who arrives first at each place, and by how
  much.
- **The field of safe travel** (Gibson and Crooks, 1938). This gives the clean
  places and the time she has where she stands.
- **Velocity obstacles** (Fiorini and Shiller, 1998). Her imagining already
  checks every plan against every thing's predicted path and its swept box.
  The overlay adds where a thing *could* be on top of where it is likely to be.
- **Data-driven reachability** (Alanwar, Koch, Berndt and Johansson, 2021).
  This is what was reached in the past, taken as what can be reached. Spans
  are kept half overlapping, as in Welch's method (1967), so one look is not
  counted many times.
- **Reward machines** (Icarte et al., 2018). The order of meetings matters
  when one meeting changes what the next does. Her plans are judged meeting by
  meeting in the order they come (`core/agency/how_a_meeting_comes.py`), and on
  a graph the order shows up as reachability over states.
- **Hybrid automata.** A state that is a place plus what is held makes a
  discrete change part of reachability. The key-and-door test shows this.

## The numbers, and where they come from

- **16 directions.** A convex set held by its support in 16 directions
  overstates its size by at most 1/cos(π/16) − 1, which is under 2%.
- **4.87 px/s.** This is the slowest speed she can tell apart from standing
  still. Her tracker fits a line through five places within 0.15 s, and each
  place is rounded to the nearest working pixel. The figure is two standard
  errors of that line's slope. Goings slower than this count as standing still
  before the hull is taken.
- **0.95.** A kind's speed in each direction is read where 95% of its goings
  stay below it. A tracker misreading seen once does not widen its ways. This
  matches how her physics already reads a kind's top speed.
- **59 goings.** With fewer than 59, the fastest going seen may be slower than
  what the kind does 95% of the time, at 95% confidence (1 − 0.95ⁿ ≥ 0.95).
  Until then the kind's ways are marked unsure.

## What she does with it

- **Swerve allowance by direction.** A thing's possible swerve is allowed only
  along the directions its kind has been seen to move.
- **A safer place to wait.** When she has nothing to make for and something
  costly could be where she stands, she moves to the place with the most time
  before anything costly could get there. It must be a place she has stood
  still on before. Ties go to the place with the most ways out.
- **Her play report.** `where_each_could_be` lists what could be where she
  stood and how soon, what can be nowhere she can, how much of her field was
  hers first, what she could not get out of the reach of, and whose ways were
  still unsure.

`tools/draw_where_each_can_be.py` draws both views. It draws a board for the
side to move, and a moment from her own play in a moving world.

## What is not done

- **A sender is the thing a new one was born touching.** A thing that comes
  out from behind another, where it was hidden, can be taken as sent by it.
  The majority rule keeps one such case from deciding.
- **The board view does not change her move.** Her search already sees what
  one or two moves reach. Adding the overlay to her judgement has to be
  measured against Stockfish first, and that has not been done.
- **Hulls go through walls.** A thing's reach is the hull of its ways, taken
  in open space. Since 9 December 2026 a route round the solid things that
  stop it is also found (`bent_round`, through `round_what_stops_it`), but it
  is only counted in her play report: the overlay still reads the hull. A
  missing route does not prove a place unreachable, so the hull cannot simply
  be swapped for it. Her own field respects walls because it comes from her
  imagined paths.
- **Unseen floors.** Where the floor is the backdrop colour, her imagined falls
  go through it. Cells below the floor then count as places she could be and
  as ways out.
- **Ways out assume she moves the same everywhere.** Her field from where she
  stands is shifted to start at each other place.
- **Nothing carries over between worlds.** A kind's ways are learned again in
  each new world.
- **No backward reachability.** The overlay does not compute the set of
  places from which a threat can always reach her whatever she does, as
  Hamilton–Jacobi reachability for differential games would. `unavoidable` is
  the forward form, over one moment only.
- **No link to the Universal Floor yet.** The floor proves outcomes over
  integer programs (`core/cognition/floor_classes.py`). Proving that a whole
  class of places is safe over a horizon would need the fields written as such
  programs, and nothing does that yet.
