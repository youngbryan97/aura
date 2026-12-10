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
| A path round walls found as she meets them | `a_way_through.py` | Built. Goal-rooted incremental search repairs the edges changed by newly discovered geometry |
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

### Engines and games that translate to other work

| Reference | Mechanism | Application in Aura |
|---|---|---|
| [Factorio](https://www.factorio.com/blog/post/fff-317), [D* Lite](https://publications.ri.cmu.edu/d-lite), [Anytime Dynamic A*](https://publications.ri.cmu.edu/anytime-dynamic-a-an-anytime-replanning-algorithm) | Local information survives changes to part of a graph. Anytime search also supplies a bound when stopped early. | Incremental route repair is in use. Bounded planning should preserve the best verified option and measure the remaining gap. |
| [Death Stranding](https://gdcvault.com/play/1027144), [Detour](https://recastnav.com/group__detour.html) | Global routing can use explicit links across otherwise disconnected terrain, with local movement checked along the route. | Connect observed traversal abilities to typed preconditions and effects. A bridge, lift, jump or tool-assisted passage becomes an edge only when its requirements are met. |
| [Guerrilla's tactical position picking](https://www.guerrilla-games.com/media/News/Files/gdce05_killzone_ai.pdf), [Ellie's buddy AI](https://www.gameaipro.com/GameAIPro2/GameAIPro2_Chapter35_Ellie_Buddy_AI_in_The_Last_of_Us.pdf) | Filter spatial options by reachability, visibility and the part of the scene that matters to the current task. | Feed measured visibility and travel times into the existing spatial choices. Each consideration can retain its own units and provenance. |
| [Unreal StateTree](https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-state-tree-in-unreal-engine), [F.E.A.R.](https://gdcvault.com/play/1013459/Three-States-and-a-Plan) | Interruptible execution with explicit transitions. Compose actions from preconditions and effects. | Recheck the affected conditions of an active procedure or tool chain after new observations. Keep admission and effect verification in Aura. |
| [Valve's Left 4 Dead director](https://valvearchive.com/Presentations/AIIDE%202009/ai_systems_of_l4d_mike_booth.pdf), [Shadow of Mordor's Nemesis design](https://www.gamedeveloper.com/design/designing-i-shadow-of-mordor-i-s-nemesis-system) | State derived from witnessed events can affect pacing and which earlier encounters become relevant. | Couple observed workload to pacing and retain past outcomes with the identity of the participant, world and objective. |
| [Stockfish](https://official-stockfish.github.io/docs/stockfish-wiki/Terminology.html), [Berkeley GAMESMAN](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2023/EECS-2023-186.html), [Rolling Stone](https://ai.dmi.unibas.ch/research/reading_group/junghanns-schaeffer-aij2001.pdf) | Iterative deepening, transposition reuse, retrograde exact solution and certified deadlocks. | Preserve completed decisions across budgets. Reuse a result or deadlock only after checking that the state, rules and resource constraints it depends on still apply. Floor is a natural verifier for finite formal cases. |
| [OpenSpiel](https://openspiel.readthedocs.io/en/latest/algorithms.html), [AlphaZero](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/), [KataGo](https://arxiv.org/abs/1902.10565) | Separate solver families for deterministic, chance and hidden-information games. Scoped learned predictions can steer search and be evaluated against outcomes. | Use declared uncertainty and available observations to choose the computational method. Apply search estimates to exploration where appropriate. Exact claims require a check against the rules and understood assumptions. |
| [Cooperative Pathfinding](https://ocs.aaai.org/Papers/AIIDE/2005/AIIDE05-020.pdf), [Rolling-Horizon Collision Resolution](https://arxiv.org/abs/2005.07371) | Reserve space and transitions across a bounded time window, then replan as work moves. | Use the same time-indexed coordination for grid agents and other tasks that compete for exclusive resources. Predictions about uncoordinated actors remain observations. |
| [POMCP](https://papers.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf) | Branch actions on what the agent could actually observe and estimate outcomes from a simulator. | Connect the active sensing and uncertain state mechanisms to action planning. Use bounds or an explicit unresolved outcome where the evidence is too weak to act. |

The route repair is over directed, nonuniform transition graphs. The grid
adapter recomputes affected transitions and uses the same corner rule as the
distance field. A directed workflow test verifies removal and restoration of
prerequisites. In a separate 90 × 40 grid fixture, moving along the unchanged
route needed zero further expansions. Discovering a wall partway along it needed
155 expansions versus 220 for a fresh search. The completed route cost agreed
with fresh Dijkstra searches under 180 revisions.

On the existing two-wall fixture, a steering controller restricted to one key at
a time reached the goal in 17.73 s of simulated time (previously 27.57 s). With
visual wall evidence it still took 7.77 s. Continuous steering reached in 18.60 s
(previously 13.57 s). That controller found the wall cells in a different order
before seeing the opening. The grid's shortest path is conditional on its current
map, and the contact map remains a coarse approximation.


### Adaptation under partial observation

| Reference | Mechanism worth transferring |
|---|---|
| [Hello Neighbor developer interview](https://www.gamedeveloper.com/design/designing-a-domestic-hunter-killer-thriller-the-i-hello-neighbor-i-way), [tinyBuild AI rundown](https://www.youtube.com/watch?v=Hu7Z52RaBGk) | Remember witnessed interactions in context and use them to anticipate what another encounter can bring. The developers describe adaptation from player behavior. |
| [Dark Souls and Sekiro readability analysis](https://www.gamedeveloper.com/game-platforms/designing-for-difficulty-readability-in-arpgs) | Treat an action as a commitment with a distinguishable start and a point where its outcome can be read. This transfers to a desktop drag, a file update or a long-running tool call whose effect may still be pending. |
| [Halo 2 behavior architecture](https://www.gamedeveloper.com/programming/gdc-2005-proceeding-handling-complexity-in-the-i-halo-2-i-ai), [Alien: Isolation AI analysis](https://www.gamedeveloper.com/design/the-perfect-organism-the-ai-of-alien-isolation) | Reuse behaviors in several contexts and separate global direction from local reactions grounded in what the actor can observe. |
| [AlphaStar](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/), [Gran Turismo Sophy](https://www.gran-turismo.com/us/gran-turismo-sophy/technology/) | Evaluate strategy under realistic observation and action limits. Test completion alongside interference with other actors and physical constraints. |
| [Pluribus](https://doi.org/10.1126/science.aay2400) | Resolve the current decision with finite lookahead while retaining uncertainty about hidden state and future responses. |

For desktop work, observed changes now form directed paths between normalized
surface observations. A path can pass through several panels. Each press
still needs a fresh reading. Equal routes with different first controls
stay open, and a press with conflicting observed destinations loses its
deterministic edge. History is retained per application and principal.
The observed surface currently uses visible labels, so visually identical
states with hidden differences can still require more evidence. Older
aggregate observations support the existing exploratory way-back reader.

### Bounded choices over declared rules

Board play and Floor now share alpha-beta search over deterministic
transitions. It narrows work with lower and upper bounds, stores completed
values for equivalent states at the same horizon, and retains the last
completed horizon across a time or work cutoff. Board play checks the position
again after search and binds its move to the latest screen geometry. The
existing compiled engine for piece-defined families remains on its own
normal path. [Knuth and Moore, *An Analysis of Alpha-Beta Pruning*](https://doi.org/10.1016/0004-3702(75)90019-3).

Floor tries its compressed policy solver first. When that representation
runs out of space, the shared search can establish the value and next action
for the observed position with the remaining fuel. Floor first proves integer
definedness over the entire declared continuation domain so pruning cannot hide
an invalid payoff. The receipt limits the claim to the current position. On a
1600-continuation problem with a 1024-entry policy budget, chat's formal path
proved the exact current value after 79 concrete payoff evaluations.

The environment policy uses the same incremental routes for grid movement.
The adapter declares the map's coordinate extent, so a short route cannot go
around an obstruction through space outside the map. Planning and action
candidate generation check the same diagonal footprints. Pending repair
produces no movement candidate. A movement step into space with incomplete
evidence stays identifiable as exploratory. Position records retain the last
self observation independently of later changes to terrain or objects at an
old position. Grid extents and observed positions survive belief persistence.
[NetHack terminal map dimensions](https://www.nethack.org/download/5.0.0/nethack-500-Guidebook.pdf).

### Independent scene measurements

World Forge can corroborate a depth scan with MuJoCo. Both engines get the
same position, bearings, and realized geometry, including objects authored
after creation. The reference reports its version, a scene digest, and the
rays that disagreed. The scan reads a hosted snapshot and leaves the saved
world untouched. The exporter also carries native mass and permitted motion
into blueprint simulations. MuJoCo uses its own contact dynamics, so a matching
scan establishes agreement about the observed geometry at that tick.
[MuJoCo's ray and geometry APIs](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#ray-casting).

### Walking through a realized scene

Embodied navigation checks the realized terrain and the current static
colliders, including authored structures. It tests the whole sphere along
a candidate walking segment, including changes in support at terrain
boundaries, and rechecks the segment before cutting a waypoint. Spheres,
axis-aligned boxes, and rotated boxes use their actual dimensions. The
planner stays inside the generated world's coordinate frame and takes
the requested point as the final vertex. The physics controller still
has to reach that point within its own tick budget.

A test reaches its target by going around an authored rotated wall.
Replacing it with a wall across the full width closes the route before
any movement ticks are spent. Separate checks distinguish room beneath
an overhang from an obstacle that clips the body off the centerline.
These checks cover static walking geometry. Moving obstacles and jumps
need their own transition and observation contracts.

A typed World Forge call can preview a route without moving the body. The
preview carries the exact hosted state and target revision into a later
navigation call. A changed target or scene leaves the old plan stale with
zero movement ticks. An accepted call still computes a fresh route and
records what actually arrived. The capability gate reads the typed
subcommand's own effect. A caller with permission to preview a route or
corroborate a scan still needs mutation authority to move the agent.

### Contact work scales with nearby bodies

The simulator rejects disjoint enclosing bounds before running exact
contact checks. It preserves contact order and dynamic state across
serialization. A mixed sphere and rotated-box fixture matches the
all-pairs solver over 32 ticks, including stored impulses. In a separate
152-body scene, candidate pairs fell from 1,036 to 7. Both solvers found
the same seven contacts. Median contact detection across 24 calls
fell from 5.85 ms to 0.60 ms on the development host.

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
