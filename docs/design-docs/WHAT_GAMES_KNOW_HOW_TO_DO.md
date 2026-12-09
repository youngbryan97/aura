# What games know how to do

Bryan, 9 December 2026: take the movement, physics, reaction, position and
geometry that games have worked out, from the simplest to open worlds, build it
clean-room, and make it general, wherever it is better than what she has.

Clean-room here means built from published descriptions: talks, papers, books
and documentation. No engine source and no decompiled game is read or copied.
Each piece is written for any mover in any number of dimensions, or any graph of
places. No game appears in the code. A number a game would tune by hand comes
from the world in front of her or from her own record.

Every row says what she has, what the game technique adds, and the verdict.
"Built" names where it now is. "Build" means it is better than what she has and
is still to be built. "Have" means hers is as good or better. "Later" means it
is worth having but waits on something named.

## Movement of other things

Games move their creatures with a small number of programs. VGDL (Schaul, 2013)
names most of the arcade ones: Missile, RandomNPC, Chaser, Fleeing, Walker,
SpawnPoint, Bomber. Reynolds' steering behaviours (1999) name the rest: seek,
flee, pursue, evade, wander, arrive, path following. Pac-Man's ghosts are
chase and scatter toward target tiles, one of them aiming ahead of the player
(Pittman, *The Pac-Man Dossier*). Learning a game's mechanics as programs in
such a language, from watching it, has reached human learning speed on 90
games (Tsividis et al., 2021).

| Mechanic | She has | Verdict |
|---|---|---|
| Goes on as it is going, under a pull | `HowThingsMoveHere.imagine`: steady velocity, the pull, the picture's edges | Have |
| Slows on its own (friction, drag) | Nothing: a pull only | Built: `PulledAndSlowed`, the pull and a drag fitted together by least squares |
| Turns back at the ends of a round | Nothing in prediction: it is run on through the turn | Built: `TurnsBackAtItsEnds`, at the places its own going changed sign |
| Repeats on a cycle (platforms, hops, pendulums) | Nothing | Built: `Repeats`, the cycle over which its places differ least |
| Comes for her | `what_comes_for_her.py` | Have, and `ComesFor` scores it beside the rest |
| Aims where she will be | Nothing: a chaser is taken to aim at her | Built: `ComesFor` with a lead time |
| Goes away from her | Nothing | Built: `ComesFor(away=True)` |
| Wanders | Its reach (`Ranges`), which spreads as it was seen to | Have |
| Is sent out of another | `TravelSeen.sent_by` | Have since today |
| Rides on what it stands on | Nothing | Later: needs contact first |

Each mechanic is fitted to each kind's tracks
(`core/cognition/how_each_kind_is_made_to_go.py`). Every one foretells where a
mover will be, from where it was each window ago, before the place it foretold
is seen, and so does her physics (Dawid's prequential principle, 1984). A kind
keeps the mechanic nearest on average among those that beat her physics on a
one-sided sign test at 0.05 shared among the mechanics tried. Otherwise her
physics stays. Her look-ahead (`imagining_ahead._its_path`) uses the kept one.

## Physics and contact

The standard reference is Ericson, *Real-Time Collision Detection* (2004):
boxes that overlap, swept boxes and the time of impact, rays against boxes by
slabs, separating axes for convex shapes. Catto's Box2D talks (GDC 2006 to
2019) add how contacts resolve: restitution, friction, and the solver that keeps
stacks standing.

| Technique | She has | Verdict |
|---|---|---|
| Overlap of boxes, swept boxes | `imagining_ahead`, `how_a_meeting_comes.py` | Have |
| Rays through cells | Nothing general | Built: `cells_crossed`, cell by cell (Amanatides and Woo, 1987), in any number of dimensions |
| What a contact does to a thing (bounce, stop, pass, vanish), and how much of its speed it keeps | Only the picture's edges and her own thing (`HowThingsMoveHere.edge`, `after_meeting`) | Built: `MeetingsSeen`, the share of its going along the way they met that a mover of one kind keeps on meeting one of another, read a fitted stretch after; run forward, a thing stops or turns at what its kind does not go through |
| Stacks, joints, rigid bodies turning | Nothing | Later: no world she plays needs them yet |

## Where things can get to, round what is in the way

Grid A* is in most games. Theta* (Nash, Daniel, Koenig and Felner, 2007) finds
any-angle paths shorter than a grid's. Hierarchical A* (Botea, Müller and
Schaeffer, 2004) crosses large maps. Brogue's Dijkstra maps (Walker, *The
Incredible Power of Dijkstra Maps*) put goals and dangers into one field to roll
down. The fast marching method (Sethian, 1996) gives arrival times round
obstacles when speed differs by direction.

| Technique | She has | Verdict |
|---|---|---|
| A path round walls found as she meets them | `a_way_through.py` (freespace A*, replanned) | Have |
| Arrival times round solid things, faster some ways than others | Hulls that pass through walls (`Ranges`, `Capability`) | Built in `round_what_stops_it`. Each segment is checked against current geometry and timed by the mover's directional envelope |
| Goals and dangers in one field | The overlay's margins, a safer place to wait | Later: needs her worths in one unit |
| Any-angle paths | Grid waypoints | The current steering path checks the whole body along each shortcut |
| Paths over large or scrolling worlds | Nothing above the picture | Later: needs the map of places she has passed through |
| Routes across platforms joined by her jumps | Imagining looks 1.2 s ahead; the path search does not know jumps | Build, next after contact |

## Reaction and perception

Stealth games model sight as a cone plus a wider band for the edge of vision.
Suspicion rises while the player is seen and decays after, and a guard searches
from the last place the player was seen (Walsh, GDC 2014, on *Splinter Cell:
Blacklist*). Where a hidden thing could be is held as a probability over places
that spreads as time passes (Isla, 2006).

| Technique | She has | Verdict |
|---|---|---|
| A thing that starts coming for her when she is near or in sight | `what_comes_for_her.py` tells that it comes, not when it starts | Later. Within the 1.2 s she looks ahead, a woken thing's reach is already shorter than how near wakes it in every world here (posts: 84 px against 110), so knowing where it wakes takes nothing out of her field. It pays once she plans further ahead |
| A thing out of sight is still somewhere | Things leave her view and her choosing | Later: no world she plays hides a thing and brings it back, so nothing would measure it |
| A tell before an act | `warning_signs` | Have |
| Allowances in the controls (coyote time, a jump pressed early) | Her presses are learned as they come out | Have: what the world allows is in what she sees it do |

## Positions

Killzone chose where to stand by scoring each place on cover from the threat,
a line of fire to it, the range preferred and how near the place is
(Straatman, Beij and van der Sterren, 2005). Prospect and refuge, seeing
without being seen, is already hers (`core/environment/prospect_refuge.py`),
though nothing calls it.

| Technique | She has | Verdict |
|---|---|---|
| A place scored on several things at once | `a_safer_place`: time before danger, then ways out, in that order, with no weights | Have. A place no other beats on every count is what her ordering picks from already |
| Cover from a threat's line | Nothing | Observed obstacles are used to estimate detour arrivals. An absent detour result leaves the original hazard estimate available |

## Choosing what to do

F.E.A.R. planned its soldiers' actions with A* over preconditions and effects
(Orkin, GDC 2006). Halo 2 used behaviour trees (Isla, GDC 2005). Utility AI
weighs considerations through response curves. She has her own planners and
procedures, so none of these is taken over. Utility AI's hand-set curves are
the arbitrary numbers her rules exclude.

## Sources

- Schaul, T. (2013). A video game description language for model-based or
  interactive learning. IEEE CIG. https://course.ccs.neu.edu/cs5150f13/readings/schaul_vgdl.pdf
- Tsividis, P. A. et al. (2021). Human-level reinforcement learning through
  theory-based modeling, exploration, and planning. https://arxiv.org/abs/2107.12544
- Reynolds, C. W. (1999). Steering behaviors for autonomous characters. GDC.
  https://ics-websites.science.uu.nl/docs/vakken/mcrws/papers_new/Reynolds%20-%201999%20-%20Steering%20behaviors%20for%20autonomous%20characters.pdf
- Pittman, J. *The Pac-Man Dossier*. https://www.gamedeveloper.com/design/the-pac-man-dossier
- Ericson, C. (2004). *Real-Time Collision Detection*. Morgan Kaufmann.
- Nash, A., Daniel, K., Koenig, S. and Felner, A. (2007). Theta*: any-angle path
  planning on grids. AAAI.
- Botea, A., Müller, M. and Schaeffer, J. (2004). Near optimal hierarchical
  path-finding. Journal of Game Development.
- Sethian, J. A. (1996). A fast marching level set method for monotonically
  advancing fronts. PNAS 93(4).
- Walker, B. The incredible power of Dijkstra maps. RogueBasin.
- Walsh, M. (2014). Modeling AI perception and awareness in Splinter Cell:
  Blacklist. GDC. https://www.gdcvault.com/play/1020195/Modeling-AI-Perception-and-Awareness
- Nash, A., Koenig, S. and Tovey, C. (2010). Lazy Theta*: any-angle path
  planning and path length analysis in 3D. AAAI.
- Amanatides, J. and Woo, A. (1987). A fast voxel traversal algorithm for ray
  tracing. Eurographics.
- Dawid, A. P. (1984). Present position and potential developments: some
  personal views. Statistical theory: the prequential approach. Journal of the
  Royal Statistical Society A 147(2).
- Isla, D. (2006). Probabilistic target tracking and search using occupancy
  maps. *AI Game Programming Wisdom 3*.
- Straatman, R., Beij, A. and van der Sterren, W. (2005). Killzone's AI: dynamic
  procedural combat tactics. GDC Europe. https://www.guerrilla-games.com/media/News/Files/gdce05_killzone_ai.pdf
- Orkin, J. (2006). Three states and a plan: the A.I. of F.E.A.R. GDC.
  https://gdcvault.com/play/1013394/Three-States-and-a-Plan
- Thorson, M. (2020). Celeste and forgiveness.
  https://maddymakesgames.com/articles/celeste_and_forgiveness/


## Whole-body movement checks

The navigation loop checks a swept body against the interiors of the
observed boxes. It uses the same calculation for pixel-world waypoints and
short-horizon routes around stationary objects. A blocked diagonal can yield a
checked axis-alignment step from the observed pose. A changed wall set
invalidates saved routes even when the new map has the same number of walls.
The geometry comes from the current observation. A path found on the sampled
grid witnesses a route under that observation's assumptions. The risk estimate
still considers earlier arrivals and other possible trajectories. The
implementation follows the use of sweeps and contact planes described in
[Box2D's character mover documentation](https://box2d.org/documentation/md_character.html)
and [Godot's physics documentation](https://docs.godotengine.org/en/stable/tutorials/physics/physics_introduction.html).

On the existing two-wall navigation fixture, the comparison against the prior
code held the starting pose, goal and movement budget fixed. Continuous control
finished in 13.57 simulated seconds versus 16.20. Independent key control
finished in 27.57 versus 28.20. Independent keys with observed wall geometry
finished in 7.77 versus 8.43. The additional geometry tests cover an obstacle
between two free cells, a constrained mover starting off the cell center, and
a grazing versus penetrating sweep in three dimensions.

Tiled navigation and incremental route repair are applicable when the observer
can establish persistent frames or edge revisions. Coordinated avoidance that
assumes reciprocal action requires evidence of that behavior. The environment
must expose its observations and actuators for the runtime to use these
techniques. [Detour navigation corridors](https://recastnav.com/group__detour.html),
[D* Lite](https://publications.ri.cmu.edu/d-lite),
[Optimal Reciprocal Collision Avoidance](https://gamma-web.iacs.umd.edu/ORCA/).
