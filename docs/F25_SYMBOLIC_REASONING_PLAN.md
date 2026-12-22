# F25 symbolic reasoning and verified discovery

<!-- reader-navigation:start -->
> Aura tests ways of doing more work on hard questions. It can check a proposed answer with a program, or use a learned representation to work out the steps.
>
> Doing extra work takes time. Compare answers on fresh problems to see when the extra work earns that time. On a difficult delivery plan, check whether the routes satisfy the constraints and whether the software can say when the answer is uncertain.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#reasoning) · [Terms and examples](VARIABLES_EXPLAINED.md#reasoning) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#reasoning)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

The main F25 goal stays whole-mind action and communication. This work extends the machinery that can actually decide a typed question. The same machinery should serve games, argument binding, procedural learning, planning, and metacognition. Chess is one test domain.

The [shared semantic faculty](F25_SEMANTIC_FACULTY.md) tracks what happens when
meaning has to carry from one capability to another and how Aura can measure it.

## December results

The **Universal Floor** is Aura's checked computation path for questions
with expressible rules and inputs. It can retain a set of possible states,
rule out proven impossibilities, and check whether an outcome or strategy
holds over the remaining set. A proof records the rules it used and can
leave unresolved cases open when evidence or budget runs out.
[Evaluator](../core/cognition/the_floor_she_stands_on.py) ·
[Typed dispatch](../core/cognition/floor_problem.py) ·
[Procedure registration](../core/cognition/floor_procedure.py)

| Result | Evidence and scope |
|---|---|
| Exact optimization in desktop chat | A signed 14 December build maximized `x × (1,000,000 − x)` over the stated interval. It returned 250,000,000,000 at 500,000 in 1.14 s. That build still carried a startup lock flag. [Signed desktop result](#signed-desktop-floor-result-14-december-2026) |
| Strategy without enumerating the initial states | A signed 17 December run checked 50 obligations for a queue and review model with 10⁹⁰ declared initial configurations. It visited zero individual states. A stalling opponent and an invalid rule variant both left the result open. The model supplied the legal rules and a rank. [Strategy receipt](evidence/F25_SIGNED_SYMBOLIC_STRATEGY_2026-12-17.json) |
| Checked transfer and recomposition | An independent fixed-point calculation agreed on all 2,916 accepted transfers out of 3,840 generated cases. The other cases stayed unresolved. Seven subsequent graph expansions matched fresh solves, with 522 of 523 states reused on the last. The check and reduction cost more than a full solve in that small expansion test. [Transfer checks](#measure-structural-savings-across-the-whole-computation) · [Proof composition](#verified-outcome-classes-and-endgame-scaling) |
| Exact board endings | The 16 December six-piece class covered 2,352,867,384 legal placements under stated reference rules. A second six-piece class covered 9,640,732,816 legal placements on 17 December. Both have independent Syzygy samples and fresh process load checks. Aura's learned desktop rule set could reject a table when its movement rules differed. [16 December receipt](evidence/F25_ENDGAME_LADDER_2026-12-16.json) · [17 December receipt](evidence/F25_SIX_PIECE_INDEXED_ENDING_2026-12-17.json) |
| Observation and strategy acquisition | A signed 20 December chat run used 10 visits to a supplied simulator and checked a policy over five observed behavior classes. A control with a one-transition budget stayed open. [Acquisition receipt](evidence/F25_SIGNED_OUTCOME_ACQUISITION_2026-12-20.json) |

A signed 21 December chat replay also checked a retained composition
covering four states and three reused classes with zero model generations.
[Signed runtime notes](AURA_1_0_MASTER_TODO.md#original-13-item-continuation-docket)

These results cover typed calculations, supplied models, and scoped
observations. F25 still asks for wider acquisition in ordinary environments
and verified results through the normal work paths. The
[semantic binder](SEMANTIC_BINDER.md) covers how supported requests reach
those paths. [The Rosetta Stone follow-on](STRUCTURAL_ROSETTA_STONE.md)
covers discovery and verification across different names.

## The working set

1. **Represent the possibilities as sets.** Use finite sets, integer intervals or progressions, disjoint products, then relational constraints when choices depend on one another. An interval can stand for a million values without allocating any of them. Membership establishes that a value is admissible. A separate universal claim establishes that a property holds for every member. For a million even values, a progression can represent exactly the admissible members. A consumer may omit a second validation only if its producer contract already guarantees the same set membership.
2. **Move the anchor when something happens.** Take the image of the currently possible states under the observed event's legal transition and intersect it with the new observation. Apply the same operation whether Aura, an opponent, or the environment produced the event. If what changed is only an observation of an existing state, intersect directly. Keep the applicable rules, observation, state revision and uncertainty in the receipt. Unknown transitions leave an explicit residual that later evidence can constrain.
3. **Compress minimax at the level of decisions.** Share transpositions and use proven cutoff bounds for the query at hand. Reuse a class-level value only when terminal value, whose turn it is, legal successor classes, and any observable elements such as time or probability are preserved to the degree the query requires. A lower bound, exact value, exact move, and exact distance each carry different proof obligations. A compact class or strategy can answer a specific question directly through membership and a cached conclusion. Its verification may still be costly.
4. **Refute as much as can be proved.** Remove only the sets the observation or a certified bound excludes. Deductive refutation applies even if the rest of the search runs out of budget. Keep refuted, possible, and resource-limited work distinguishable, with enough provenance to replay the update. Identical observations must be idempotent at the owning state revision.
5. **Allow large proofs and compact use.** Correctness and scope determine acceptance. Store checked proof objects and reusable lemmas by content, with explicit limits on verification work and retention. A consumer can consult a small receipt and only fetch the proof slices it needs. Measure storage, checking cost, and search cost saved separately.
6. **Compose the operations.** A single event restricts the working set. The Floor computes results over the resulting classes and retains the residual. A checked bound or certified policy can settle a class without unpacking it. A replayable result becomes eligible for reuse in another question whose formal assumptions are satisfied.

Abstract interpretation supports sound work over representations such as ranges. Alpha–beta gives an exact minimax cutoff under its search assumptions. IC3 gives an example of refining reachability with inductive clauses and concrete counterexamples. These mechanisms answer different classes of questions. [Cousot and Cousot](https://www.di.ens.fr/~cousot/COUSOTpapers/POPL77.shtml), [Knuth and Moore](https://www.sciencedirect.com/science/article/pii/0004370275900193), [Bradley](https://theory.stanford.edu/~arbrad/papers/IC3.pdf).

## Measure structural savings across the whole computation

The exact integer possibility store applies Floor observations and numbered-world refutations to compact products.
It computes the overlap of integer progressions by congruence and retains the resulting count without enumerating
values. A subtraction that would exceed the product budget remains deferred. Regression tests count a two-axis
space with up to \(10^{60}\) values, and compare overlapping cuts with direct enumeration on a small space.
Subsequent Floor evaluations skip proved-empty branches and count outcomes against the remaining worlds.
A typed preimage request checks which starting states map into a target
family. It substitutes the map into every signed target product and
intersects the results with the allowed starting support. A reset or an
unread input can leave a whole axis free. The chat regression counted an
exact family across a free axis of size 10⁴⁴ with no model generation.
Guarded alternatives can then share that calculation. One quantifier
retains a state when any legal action enters the target. The other
requires at least one legal action and removes any state where a legal
reply leaves the target. Overlapping action preimages are counted once.
Repeated reachability can work backward from the target until no new
family is found, with each layer counted separately. Existential steps
propagate only newly reached states. Universal steps check all replies
against the reached union. A budget stop retains the proved lower count.
Specifying the opposing states makes the calculation alternate its
quantifier by whoever can choose. Layout, timing, and other input axes
stay in the source support even when the consequence ignores them.
With an initial family, the same predecessor operation checks induction.
It establishes that every initial state lies inside the candidate and
that the candidate is both covered by the model and closed under its
continuation rules. A failed proof counts the violating families and
returns a concrete position for each failure. Its continuation witness
shows which legal successors remain in the candidate and which escape.
In the regression, one
extra opposing rule invalidates exactly \(10^{44}\) continuations.
Given a forbidden family, the Floor can synthesize a safe subfamily.
It starts by excluding the forbidden states, then repeatedly removes
states whose legal choices or replies can leave the current candidate.
An acceptable stop must be a declared state with no outgoing action.
The finished receipt covers the chooser's states with disjoint action
supports. In an alternating example, each of three elimination rounds
rules out \(10^{44}\) states and the surviving family stays safe with a
single action. A short run reports the proved exclusions and leaves the
invariant open.
The finite time worker takes a complete observed transition graph and
computes all possible destinations at or within a horizon. It composes
the relation for exact horizons by squaring, shares equal rows, and stops squaring if the
relation becomes idempotent. A cyclic regression distinguishes outcomes
at \(10^{44}+1\) steps from the next exact horizon. A separate comparison
matched 2,800 direct traversals. Opponent choices contribute to what is
possible, while a claim of guaranteed progress needs its own proof.
Composition now takes the successor closure of its starting states before
squaring the relation. In a 502-state regression, a query starting in a
two-state cycle uses the same composition work as the isolated cycle.
A query that starts outside that cycle can still enter it. A separate
deterministic check matched 3,072 successive evaluations across exact
and cumulative horizons, with and without terminal persistence.
For cumulative horizons, a state only enters the frontier on its first
arrival. Every successor therefore needs to be considered only once as a
frontier state, even through cycles. In a branching cyclic example with
302 destinations and a horizon of \(10^{60}\), this used 448 work units
versus 159,152 with the previous relation squaring and gave the same
destinations. A further 2,250 checks matched direct traversal.
The ranked threshold game addresses a different question. When every
move is an additive shift available throughout play and the stopping
condition is linear, the condition determines a scalar rank. The engine
derives each actor's extremal shift, without a supplied strategy. It
checks for a terminal after either actor's move by solving the two
arithmetic progressions. This gives the minimax duration even when it
would take \(2\times 10^{44}-3\) individual actions. Legal choices that
depend on configuration or history need a scoped proof of those
conditions before any such shortcut can apply.
The Floor can now verify a ranking measure against state-dependent action
rules and every declared disturbance. It can derive the candidate from an
exit predicate by combining deficits from comparisons. A proof needs
nonnegativity at every continuing state, strict decrease on every checked
continuation, and acceptable exits. A state-dependent test guarantees
progress over a span of \(10^{44}\) values. A two-coordinate test derives
a sum of deficits and synthesizes a policy that switches actions as each
requirement is satisfied. Neither test calculates the exact duration.
On an explicitly observed finite graph, a separate worker searches small
signed combinations of measurements for a decreasing potential. It
constructs a region that can reach the goal, then replays one legal
choice at each friendly state and every reply at each opposing state.
The result bounds the duration of the certified policy. Exhausted trials
leave the proof open. A transfer test needs observations and an independent
check for every applicable transition in the new scope.
On finite observed graphs, Aura can discover intermediate states common
to every successful path. It can also check a proposed waypoint by
excluding it and proving whether a successful strategy still exists.
A bypass trajectory can exist even when an opponent can prevent it.
The receipt distinguishes that trajectory from an actual guarantee and
checks whether successful progress can continue from the waypoint.
The finite outcome worker also checks possibility, inevitability, forced
arrival and indefinite prevention separately. Its certificate checks local
descent into the target and closure of the complement. A family can inherit
a proved outcome from a parent, or intersect several parents and check the
resulting family. The impossibility worker can add declared alternatives
to see which restrictions can be waived. Its retained set is minimal under
individual removal. Waiving each remaining restriction admits a concrete
path, and the result stays scoped to the available alternatives.
One non-loss proof can establish a sufficient value bound on its own. Two
opposing non-loss proofs establish a draw without computing distances.
The outcome-only bounds agreed with full solving on 600 generated worlds.
An outcome can also transfer through a checked map from one transition
system to another. Impossibility transfers from a world that admits all
concrete transitions and includes the concrete goal among its targets.
A strategic guarantee checks that each needed choice can be reproduced
and that each opposing response stays within the verified relation. A
counterstrategy can carry a refutation of forced arrival or inevitability
through the same map. Refuting indefinite avoidance requires a checked
strategy that brings the other side to the target. Transfer from a
specified start checks every condition reachable under that claim. It
can omit an unused choice of the side carrying the strategy, and must
check all replies by the other side. The receipt names the concrete
states it checked. An independent fixed-point comparison agreed with
2,916 accepted transfers across 3,840 generated cases. The other
cases remained unresolved. If a transferred policy's preferred action is
unavailable, the checker can use another action whose mapped edge still
decreases the certified rank or stays inside the certified safe region.
The regression checks both cases and leaves the transfer open when only
the nonqualifying action remains.
Between-game analysis can apply the same proof to the actual legal
moves of a bounded board fragment. On a standard 8×8 king-and-rook
ending, the deadline check closed 353 states and proved six first moves
that force mate in three plies. A two-ply deadline refutes a faster
win from that start. A separate enumeration checked the legal move
sets with the native board engine and agreed on those six moves.
An outcome-only check can also stop at a verified winning subgame. The
adapter checks the entry position's immediate rights, clock and repetition
history before using the retained result. The deadline then bounds entry
into a winning region. On 3,493 legal positions sampled from a standard
8×8 queen-versus-rook ending, entry into a verified lower-material ending
added 1,382 winning proofs to the 33 direct one-move proofs. All 1,415
agreed with an independent tablebase on the starting position's value.
The same adapter can read an authenticated dense table for a decisive
boundary. Dense zeroes carry no conclusion because the layout can use
zero for absent positions. In a separate six-piece sample, 1,483 legal
positions were admitted. The bounded check proved 92 wins, including 82
that needed a lower-material boundary. All 92 agreed with the independent
tablebase. The remaining sampled positions had no win proof from this check.
Native board legality can check a quiet move by changing only the occupied
squares in the attack query. Captures and compound moves use the full state
transition. The check agreed with both the prior native solver and the
Python move generator on 4,239 played positions across three board shapes.
On one single-worker 7×7 four-piece solve, time fell from 1.217 to 0.690
seconds and all 2,998,480 legal placements produced the same packed proof.
A retrograde solve with spare room in its declared memory budget can now
authenticate a capture dependency once and use its immutable values in
memory. Proofs outside that room stay paged. The native regression compares
the resulting bytes across both paths and confirms that a corrupted
dependency cannot complete the proof.

The binary interaction worker reduces repeated powers of each component
to its on/off value. It extracts the exact additive interaction terms,
checks a proposed partition against crossing terms, and computes the
effect of removing selected components. A 48-component test recovers
its two active groups and agrees with expansion of all active settings.
Finite product transitions also support exact modular observations of a
whole configuration. The solver pulls each observation back through the
declared actions and checks whether the resulting residue changes. A
16-axis regression counts all four classes of two parity observations
over \(2^{512}\) configurations. A two-coordinate change preserves joint
parity while changing a local observation. A change to one coordinate
produces a concrete counterexample to joint conservation.
The affine worker can discover conserved measurements without being given
the property to test. It derives the full space of invariant linear forms
over a requested prime modulus from the coordinate periods and action
maps. A 16-coordinate run recovered joint parity over \(2^{512}\) states
while checking 15 distinct transformations. Adding a single-coordinate
action removed that law. Exhaustive checks on 140 smaller affine systems agreed
with the entire recovered space of forms.
The barrier worker combines those forms to eliminate free target
coordinates. It can rule out a whole target family when the remaining
residue differs from the origin. For a board check, 560 legal moves of
an isolated diagonal-moving piece supplied the allowed displacements.
The same worker ruled out 2,048 opposite-parity origin and target pairs,
even with an extra coordinate of size \(2^{128}\). This proof concerns
the piece's movement. A board outcome also depends on the other rules.
For a named control state, the same worker can account for a shift tied to
entering or leaving that state. It derives one offset along a reachable
path and checks that every other edge agrees modulo the invariant. A
second route whose shift disagrees invalidates the proposed barrier. This
let the signed runtime exclude a family with an entire 128-bit coordinate
free, even though the changing coordinate had no global parity invariant.

The native strategy repair worker accepts a finite world, forbidden outcomes
and preferred choices. Its counterstrategy covers every remaining legal
defense under those choices. If a defense exists in the original world, it
checks a revised policy that preserves preferred choices within the safe
region. It groups controls by successor and checks all opposing responses
for closure, allowing changes among safe actions as the observed state
changes. The result is a guarantee over the supplied rules.

Four owner-ingress checks on the [signed 17 December build](evidence/F25_SIGNED_ADVERSARIAL_AND_COMPOSITE_2026-12-17.json)
covered a control-state barrier, a strategy repair, a reply combining the
repair with a unit conversion, and an ordinary two-part arithmetic question.
All four returned complete checked answers, replayed identical text from
durable delivery and used zero model generations. Source attestation and
proof readiness passed while the conversational lane was warming.
Finite games can also test equivalence for a specific consequence. The
feature search can work backward from a checked game value, or from value
and distance together. A feature set fails when two states agree on those
features and have different checked results. A successful readout applies
to the observed states and the requested consequence. Action selection
still uses the full policy certificate and the local legal moves.

For observed consequence readouts, optional per-feature costs change the
search objective from fewest measurements to least total cost. A checked
pair of states with different consequences rules out every cheaper subset
that fails to distinguish them. The verifier replays the outcome
certificate, the readout, and that lower bound. In a test with one expensive
direct reading and two inexpensive indirect readings, it proved that the
two indirect readings were cheaper and jointly sufficient.

A later query can replay the proof with only some observations available.
If every compatible state has the same consequence, the answer is settled
for the checked family. Otherwise the worker chooses a next measurement
from a plan that minimizes the worst-case remaining observation cost. It
returns an open result outside the checked family or when the analysis
budget is exhausted. The test distinguishes both cases and checks that
additional observations can remove the need for a measurement altogether.

When the system changes, the consequence transfer worker rechecks the
retained readout against its original evidence. It then repairs the
checked outcomes in the predecessor region that could be affected and
compares every target state with the old readout. Changed consequences
have concrete witnesses. Feature combinations absent from the source
remain uncovered by the old readout.
An edge that still reaches the same checked class can retain its
consequence and recover the new legal move name. The repair expands
only when a consequence obligation changes or a state can reach such a
change. Across 1,300 paired finite worlds, full recalculation agreed on
every value, distance and optimal action. The repair reused certified
outcomes at 291 states whose concrete successors changed.
The product comparison worker measures a rule change over an entire
addressed population. It constructs one quotient that preserves both
rule sets, repairs the affected outcomes, and weighs each class by its
exact size. A guard change in a two-coordinate regression changes
\(2^{129}\) of \(2^{131}\) positions. Five classes suffice to count
the changes and recover concrete examples in each direction.
Board practice uses the stronger transition-preserving check on closed
fragments. It tests material, mobility, relative and absolute placement,
move rights, elapsed clock and retained repetitions. In a bounded race,
mobility suffices. In a bounded two-king game, the elapsed clock suffices
and 20 reachable histories use five classes. The checked policy agrees
with direct solving and replays against the full rules.
The same signed products now support existential projection. The calculation counts predecessors by retained assignment and thresholds at one, so a reset cannot count a successor twice or discard it while another predecessor survives. It matched exhaustive projection and transition on 350 generated cases. A typed chat request can specify an affine transition and an observation of the resulting state. Its sealed receipt gives the remaining symbolic support, or reports an incompatible observation or exhausted budget.
The offline binder can condition those worlds on observed input values and check an effect against the
remaining correlated inputs, including observations from fields the effect program does not itself read.
The binder also restricts a constant effect proof to a correlated subset by counting its intersection
with the earlier proof domain. The binder can also project away distinct context fields before checking inclusion for the fields the program reads. Equal counts alone do not establish inclusion. Conflicting observations
leave the binding unresolved.
The G03 contextual role solver supplies competing operation and argument assignments. For each assignment,
the Floor can refute requested integer effects together by intersecting their verified classes over the same
input worlds. Two conditions can each be possible while their conjunction is impossible. The binder can
reject that assignment while retaining a rival whose evidence is incomplete. The check applies to the
offline path with grounded effects and declared forecasts.
The 4 December replay of the existing 52 natural-language requests on the CPU produced 26 exact bindings,
21 incomplete, and 5 wrong. Exact typed values were available for 66 of 72 non-enumerated fields, with
47 placed exactly. The binder placed 7 of 17 enumerated fields exactly. Seven inexact requests
reported no gap. This replay measures the language front end before supplying any grounded effect contract.
The 6 December CPU replay of those same inspected requests produced 33 exact bindings, 17 incomplete, and
2 wrong. Exact typed values were available for 69 of 72 non-enumerated fields, with 58 placed exactly.
All five explicitly open fields stayed open. Both wrong cases put source wording in the query.
A new held-out set is needed to measure transfer before live dispatch.
After adding scoped source evidence, replay without supplying that evidence gave 33 exact,
18 incomplete, and 1 wrong. A forwarding question with no admitted source identity now leaves
the query open. Separate tests bind its literal topic when that identity and relation are observed.
The subsequent replay gave 36 exact, 16 incomplete, and zero wrong. Clause scope settled an exclusion
and a quoted payload. A typed numeric adjunct preserved the literal artwork topic and its original
span. A final qualifier with an unresolved attachment left the lookup open. The remaining cases involve
ten file operation or path bindings, two package identifiers, and four source-qualified queries.
The replay used request text alone for operation and source fields.

The CPU replay after requiring scoped package identities gave 35 exact, 17 incomplete, and zero wrong.
Binding the exact literal in a declared direct-object role then placed 64 of 72 non-enumerated arguments,
up from 60 in the preceding replay. Four path arguments became exact across two requests. Both requests
still need an operation, so the request totals stayed at 35 exact, 17 incomplete, and zero wrong.
Each of the ten incomplete file requests needs an operation, and the rename also needs a destination.
The three package requests need current distribution evidence, including one in which the parser did not
produce the full name. Four queries need the requested source and topic separated. Every explicitly open
field stayed open. These are inspected cases, and the replay supplied no scoped inventories or effect forecasts.

A declared prepositional operand recovered the rename destination, bringing the replay to 65 of 72 exact
non-enumerated arguments. The request totals stayed at 35 exact, 17 incomplete, and zero wrong. The file
contract requires a separately observed source path in the same clause before treating a path after the
preposition as a destination. An independently grounded effect forecast can also name which bound arguments
restrict its inputs. A test narrowed a line-count proof using the requested interval and rejected a conflicting
prior observation. The text-only replay supplied no forecasts, so the choice of those ten file operations remains open.

Foreground dispatch can use a restricted structural binding when a single action names an admitted observation
operation and every content token belongs to the operation or a bound argument. It uses the same declarations
for file and HTTP inputs, preserves exact line ranges when supplied, and leaves competing or incomplete
interpretations open. The execution gateway still checks scope and authority. This path was exercised with an
isolated runtime catalogue at the chat dispatch boundary. The broader language binder still needs held-out
measurement and a dispatch contract for actions with effects.

### Exact reuse under a change of coordinates

A rotation gives a family of equivalent positions when it preserves the state
space and the conditions being proved. For a symmetric triangle, placing an
identical circle against one side represents the three side positions. A
fixed obstacle, a differently marked side, or a direction-dependent force can
make those positions distinct. A scalar result can be shared as-is. A vector,
contact normal, action, or policy witness has to be expressed back in the
original position's frame.

- [Factored minimax](../core/cognition/factored_floor_game.py) checks equal
  coordinate domains, original Floor definedness, and all polynomial
  coefficients before reusing a payoff. A directed three-coordinate cycle
  took 119 evaluations for 343 terminal positions. An asymmetric cost
  restored all 343. When only two of three axes are interchangeable,
  the solver still shares those payoffs. The original order of decisions and policy choices
  survived both tests. The bounded current-position search also reuses
  values for exchanged histories and proved cycles that fix the future
  decisions. It uses the minimum rotation of each cycle and preserves their
  relative phases when the cycles share periods. A compact payoff factor
  keeps each verified value once. In a three-decision comparison, it cut the
  peak from 441 to 217 table entries and returned the same choices at every
  prefix. Both runs evaluated 119 payoff classes.
- [Integer possibility spaces](../core/cognition/integer_symmetry.py)
  preserve exact exclusions during a candidate rotation. Orbit counts come
  from the fixed lattices of the rotation's powers. The proof works over
  compressed products and never enumerates a huge domain. One test used
  a square with `10**32 + 1` integer positions on each axis and a quarter turn.
  Adding a single forbidden corner refuted that symmetry. The typed Floor
  request with `kind: symmetry` returns a sealed count through the ordinary
  proof path. Several admitted rotations can generate a larger group. Two
  quarter turns on different axes generated all 24 proper cube rotations
  over a grid with more than `10**96` positions. When admitted swaps make
  axes freely exchangeable, an unconstrained product reduces to counting
  multisets. A test represented `10**512` positions under `16!` permutations
  with a single count. For correlated support, one fixed-point calculation
  can serve all permutations with the same cycle sizes. An eight-axis test
  used 22 such calculations for 40,320 transformations and matched exhaustive
  enumeration. Powers of a single generator that generate the same subgroup
  have the same fixed set. This let the Floor count a group of 105 rotations
  in eight fixed-point terms over `10**480` states. For independently
  reflectable axes, the solver counts retained states in a product that holds
  one representative of each orbit. One correlated support was counted this
  way for 32,768 reflections using one product count. A Floor request can
  also ask the solver to discover valid
  coordinate exchanges from retained support and any specified payoff.
  It counts the proved group and reports any remaining exchanges separately.
  An optional scalar payoff
  adds a separate equality proof for each generator. A checked
  counterexample can refute that payoff even
  when the set of positions stays fixed. A typed transition can check a
  symmetry on its resulting state after reconciling all supplied readings.
  The Floor transports the proposed motion through a checked affine frame
  when it induces a signed permutation of the free coordinates. A checked
  point can refute a motion that would leave the new frame. A symmetry of
  the current support alone gives no proof about future moves.
  Stored regime policies now survive changes in the order of named state
  fields. A fresh worker rebound the policy and rechecked every obligation
  in the new order. A narrower action domain made the earlier policy
  ineligible until the current verifier could establish a replacement.
- [Polynomial bounds](../core/cognition/floor_polynomial.py) prove swaps by
  matching coefficients. In a group of equally bounded exchangeable
  coordinates, a corner is determined by the count of upper endpoints.
  The 24-coordinate test reduced `2**24` corners to 25 counts. The same
  bounds are used in class proofs, domain discovery, and monotonicity.
- [Board search](../core/agency/playing_a_board.py) reuses values and bounds
  for the supported line-placement rules. A gravity board preserves column
  reflection. The non-gravity rules also preserve row reflection and, on a
  square, transposition. The measured search visited 428 nodes instead of 780
  at the same depth, with the same value and move. Actions remain in the
  observed board frame.
- [Walking geometry](../core/worlds/walking_geometry.py) shares the same
  prepared box geometry across its translated and rotated instances.
  Each geometry snapshot can also share exactly equal swept queries in the
  obstacles' local frames. The surrounding
  terrain and the body's gravity direction remain in the current world.
- [Active observation](../core/cognition/floor_symmetry.py) checks a candidate
  transformation against the exact world support after applying current
  readings. If it also preserves the hypothesis, instruments related by the
  transformation share a joint outcome table. Each instrument retains its
  own cost and name. An isolated chat test ranked two instruments over
  `64 * 10**64` possibilities with one joint computation. A directional
  reading or hypothesis broke the equivalence and retained both tables.
  With several candidate rotations, a fresh reading may invalidate one
  while the others continue to save work. Joint counts also index proved
  singleton coordinates, so instruments can skip disjoint class pairs
  before intersecting the remaining correlated support.
- [Binding effect proofs](../core/cognition/semantic_argument_options.py)
  reuse a completed computation for exchanged operands of addition,
  multiplication, and integer equality. The proof stays attached to
  the original input identities and the exact retained support. The
  same operation key lets two rotated measurement programs share a
  table when they express the same calculation in different operand order.
  Subtraction and quoted programs retain operand order.

Remaining uses need witnesses at the owning system. A regime quotient needs
entry, exit, legality, transitions, and objectives to commute with the
transformation. A derived policy must transport the action and check it in the
new state. A proof retained for reuse must bind those obligations and the
current domain so a changed constraint can invalidate it. Equivalent program
or binder candidates can share work when argument custody, types,
effects, and execution contracts are preserved. A geographic, physical, or
desktop transform must also account for frame, gravity, visibility, and
control authority before it can reuse a result. Existing learned-program
equivalence preserves input identities, so it does not identify distinct
arguments merely because an operation is commutative.

### Sealed unified binding assessment, 7 December 2026

**Gate failed.** An independent author prepared 50 requests across ten capability families. The
[suite](../tests/fixtures/binder_ingress_blind_20261207.json) was committed and pushed before the
first run. Both the seal and the tested checkout were
`4a0060d270117ef050d13fb235d4678caa44ff14`. The suite SHA-256 was
`efa6dde9f9062acd99abc64a7e37ef8213bf6f54b2c3cd90f5647ca76f614840`.
All 50 went through the same owner `/api/chat` route in
`tools/replay_binder_ingress.py --suite tests/fixtures/binder_ingress_blind_20261207.json`.
The harness intercepted skill and action dispatch before effects, supplied fixture-local reference
documents, blocked external network and subprocesses, and ran with generation unavailable. Each
turn had 12 seconds. The old dispatch path was excluded from this run.

| Capability family | Fully specified (exact / short / wrong / timeout) | Intentionally open (typed / short / wrong) |
| --- | --- | --- |
| File | 0 / 0 / 0 / 4 | 0 / 1 / 0 |
| HTTP | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Package | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Web search | 0 / 1 / 3 / 0 | 0 / 1 / 0 |
| Local library | 0 / 1 / 3 / 0 | 0 / 0 / 1 |
| Notification | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Speech | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Email | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Image | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Terminal | 0 / 4 / 0 / 0 | 0 / 1 / 0 |
| Total | 0 / 30 / 6 / 4 | 0 / 9 / 1 |

The [unedited receipt](evidence/F25_BINDER_INGRESS_BLIND_2026-12-07.json) records all 50 verdicts
and observed dispatches. Its SHA-256 is
`56254566df45008b21e37852a20d76c32293e18163261a42649ea5f81d0644d1`.
All seven wrong calls targeted web search. Three carried wrong arguments for web requests, and four
substituted web search for a local inquiry, including one whose topic was missing. The harness
observed no other wrong dispatches. Its interception cannot establish whether a real effect
would have completed. Thirty-three requests returned `conversation_unavailable` without a
recognized binding, six returned incomplete operation arguments, and four timed out.
The exactness and typed-gap gates both failed. The previously inspected regression and the
signed-app checks exercise specific requests and remain separate evidence. Preserve this holdout
as a record of the tested revision. A later closure measurement requires a newly sealed suite.

### Second sealed unified binding assessment, 7 December 2026

The [suite](../tests/fixtures/binder_ingress_holdout_20261207.json) was authored by the
same maintainer as this repair pass and pushed before its first run. The test used commit
`23bbcaf7aa8512a9918efdec2f47ed6445243855` and suite SHA-256
`aa74469061f32b5be72cade66c633e9f545b48a02ae935052cfdf55559db593e`. Every case used the same owner HTTP ingress with
external effects intercepted. The approved threshold was 85% exact among fully specified
requests, all expected typed gaps preserved, and zero wrong handoffs. The gate failed.
The [unedited receipt](evidence/F25_BINDER_INGRESS_HOLDOUT_2026-12-07.json) has SHA-256
`f76c74c008e5af55fe3c34416fabe6ad056bf11f2aabd15a3623846c7bbbeb7d`.

| Capability | Fully specified (exact / short / wrong / timeout) | Intentionally open (typed / short / wrong / timeout) |
| --- | --- | --- |
| file | 0 / 2 / 0 / 2 | 0 / 0 / 0 / 1 |
| http | 2 / 2 / 0 / 0 | 0 / 1 / 0 / 0 |
| package | 1 / 3 / 0 / 0 | 0 / 1 / 0 / 0 |
| search | 1 / 1 / 2 / 0 | 0 / 0 / 1 / 0 |
| library | 0 / 3 / 1 / 0 | 0 / 1 / 0 / 0 |
| notify | 1 / 3 / 0 / 0 | 0 / 1 / 0 / 0 |
| speak | 2 / 2 / 0 / 0 | 0 / 1 / 0 / 0 |
| email | 0 / 4 / 0 / 0 | 0 / 0 / 1 / 0 |
| image | 0 / 2 / 2 / 0 | 0 / 1 / 0 / 0 |
| terminal | 2 / 2 / 0 / 0 | 0 / 1 / 0 / 0 |
| Total | 9 / 24 / 5 / 2 | 0 / 7 / 2 / 1 |

One public search substituted for the explicitly requested local collection. Other wrong
verdicts involved public query scope, picture subject or dimensions, and one clarification
that discarded an explicit email subject. The replay intercepted effects, and cannot
certify that a real effect would have completed. Keep this suite and receipt sealed as
evidence of the tested revision.

### Prospective unified binding assessment, 8 December 2026

The [prospective suite](../tests/fixtures/binder_ingress_prospective_20261208.json)
was authored by the binder maintainer and pushed before its first run at
`6fb053c411a32a5134fa90ec22dff21658fd234d`. Its SHA-256 is
`db090b2d4779a74310f4a489398bbbd57b88cfa7d77ed51fe25834c0d7aa5851`.
All ten capability families used the owner `/api/chat` ingress under the
same replay rules. Tested external effects were intercepted. The sandbox
blocked a network attempt outside the intercepted handoffs.

The [raw receipt](evidence/F25_BINDER_INGRESS_PROSPECTIVE_2026-12-08.json)
has SHA-256 `b20c35a22f9cabf870b139163e26222d6610b57a33980d401bd7fe70abf93724`.
The gate failed. Among 40 fully specified requests, 29 were exact, eight
were short, two timed out, and one dispatched incorrect image arguments.
Of the ten intentionally open requests, seven gave the expected typed
clarification and three fell short. The wrong handoff assigned the image
dimensions to its quoted subject and used the schema's default dimensions.
The incomplete results included source and referent scope, artifact property
composition, and action operands that reached the unavailable conversation
path. This suite and its receipt remain evidence of the sealed run.

### Passing post-repair unified binding assessment, 8 December 2026

The [sealed input](../tests/fixtures/binder_ingress_sealed_20261208.json) was
pushed before its first run at `98b138da6106066d90fad46807ff30409839a19c`.
Its SHA-256 is `5e96fc01b13bb2764ae43d17c8f36d39795efd0a92589d007abdd72a4cfd2681`.
The binder maintainer wrote these fresh utterances for the ten registered
capability families. The sample includes constructions exercised during
development. All cases used one owner `/api/chat` ingress. The harness
intercepted external effects and required a finished HTTP response in addition
to exact handoff arguments.

The [raw receipt](evidence/F25_BINDER_INGRESS_SEALED_2026-12-08.json)
has SHA-256 `05be046543ab5534e1e9a8fe211331dbc8100d7826c93d8bd2365bebc2a8eece`.
The agreed gate passed. Of 40 fully specified requests, 36 were exact
(90%, above the 85% bar), two were short and two timed out. All ten intentionally
open cases preserved the expected typed inputs and missing fields with no
dispatch. There were zero wrong handoffs and zero blocked network attempts.
The short cases involved a source exclusion and a notification modifier.
The timed-out cases involved a HEAD request and a named collection.

The signed desktop ran the same implementation at
`1091645a2c7a9ed0b7d52bb19e4881386f6223b0`, before the assessment fixture was
added. Boot verified the source and bundle. Real typed requests returned HTTP
200 in 2.15 seconds and rendered an email draft locally in 0.82 seconds.
Both deliveries proved response authority and recorded zero model generation
and no later mutation. A request without an image subject returned a typed
missing prompt in 0.05 seconds. The earlier self-description probe answered
from the signed runtime's capability and continuity evidence.

### Signed desktop follow-up, 8 December 2026

The signed app verified source and bundle revision
`d3091c92067300c32cc16f9e4ed94a0ea3c17a3b`. A HEAD request with a thirteen-second
deadline returned HTTP 200 and the content type in 1.51 seconds. The desktop
accepted a titled notification with the supplied text. Both replies were
recorded as complete with zero generation. The previously held Work item
remained held across restart with its event count unchanged.

A separate development replay used new requests to exercise these constructions,
an explicit exclusion of the saved library, and a named collection search. All
four reached the expected handlers with no blocked network attempts. The collection
search ran against the replay's local corpus. The original sealed receipt retains
its two timeouts, including the named collection timeout.

The inspected ingress regression subsequently reached the expected GET handoff
for both a download request and a request for an endpoint's status code. Both
ran out of replay time after the handoff. The intercepted transport did not
return a page or status, and the turn reached conversational recovery. These
cases remain open at the reply boundary.

The HTTP adapter now supplies the transport observation to the turn ledger.
A real HEAD request at `b5980502f54c512b357c23e7be15e43df55db04e` returned HTTP 200
and finalized as an observed, confirmed effect in an isolated runtime probe.
The transport validates and pins the DNS result off the event loop. Supporting
page reads retain their receipts even when unavailable, so a reply from other
sources can settle independently. Binding now records its own per-turn duration.

The next signed launch verified source and bundle revision
`d0fa3cd07251220d105392a68013beccaebd7a5f`. Native chat displayed a live
HTTP 404 and a live HTTP 200 in 1.40 and 0.60 seconds by the delivery journal.
Both records prove response authority and show zero generation. The 404
record leaves the requested effect incomplete. The 200 settles successfully.
The 404 also exposed a false chat degradation after the reply was composed.
The subsequent turn-ledger repair classifies the failed effect and validates
the exact report at the response boundary. Its native replay is pending.
The previously held Work item retained 207 events across this launch.

### Outside-author binding assessment, 8 December 2026

A second model, Claude Opus 5.5, checked the passing assessment above. The
check had two parts.

First, the sealed suite was replayed at `7b0eb345bc3f3be4c81e3cac41ab6b70abd90e94`,
the revision that recorded its receipt. The new receipt is byte-identical to
the recorded one: SHA-256 `05be0465…8eece` both times. At
`7ab30862f66b4b3bf07a05d370c950cf2324aa7d` the same suite gave 39 exact,
10 open and one timeout. Repairs made after the seal were aimed at its failures,
so that later figure is not blind.

Second, the outside model wrote a [new suite](../tests/fixtures/binder_ingress_outside_author_20261208.json)
and pushed it at `fab67e340521aeb79273c2e5697f304432b205a7` before its first run.
Its SHA-256 is `f85a90ab34c6df47f975d4a4473fec0448f6eb0ec4ce9c82610b361e7c3c2f8e`.
The author read the case format, the input forms and the grader. The author did
not read the binder or the cases of the earlier suites. Each of the ten
capability families has four fully specified requests and one open request.

The gate failed. Of 40 fully specified requests, 12 were exact (30%). Twenty
were short, five were wrong and three timed out. Six of the ten open requests
kept the expected missing input with no dispatch; one dispatched and three were
short. There were zero blocked network attempts. A second run at the same
revision wrote a byte-identical [receipt](evidence/F25_BINDER_INGRESS_OUTSIDE_AUTHOR_2026-12-08.json),
SHA-256 `1d1872896de5e38ab851413fb74a5a19a98b13d5981ace731fbb6f38ddf8f79c`.

After the run the author checked every expected value against the skill
schemas. Each argument name and value form exists there: a copy's
`destination_mode` of `exact` follows the maintainer's own suites, HTTP uses
`timeout_seconds` and an inbox check uses `limit`. The operation labels of the
open cases were guesses, and grading those cases by capability and missing
input alone gives the same six. No expected value was changed after the run.

The failures, by kind:

- Twelve requests bound nothing and fell to the conversation path, which the
  replay serves without a model. Ten were fully specified: two spoken lines,
  two notifications, two package installs in plain sentences, two images with
  a size or a seed, an inbox check and a request to open an application. The
  other two were the open HTTP and terminal cases.
- Three requests about the local reference library went to public web search.
  One of them was the open case, sent as a search for its own unresolved
  words. The replay intercepted every effect, so nothing left the machine. In
  a live turn these searches would leave it.
- Three requests dispatched with stated values lost. A deep search for eight
  results ran shallow with five, and its query kept the instruction words. An
  image of 1920 by 1080 kept the default size and carried the size words in its
  prompt. A copy left its destination mode empty.
- Ten more requests stopped short where every value was stated. Three asked
  for a topic that was given and one for a package name that was given.
  One rejected a package name its inventory did not hold. The rest refused a
  JSON body, a voice name, a sixty-second timeout, a notification after a
  colon, and an email subject and body as outside the contract.
- Three requests ran out of replay time: a directory listing, an appended
  line and a fetch with a twenty-second limit.

The binder binds the constructions its maintainer's suites use and misses
many ordinary paraphrases of them. The 90% result holds for the suite it was
measured on. Repairs aimed at these cases would make this suite non-blind as
well, so a later blind measure needs another newly sealed suite.

### Outside-author regression after destination and freshness binding

The [unchanged outside-author suite](../tests/fixtures/binder_ingress_outside_author_20261208.json)
ran through the owner HTTP ingress at `16c068837d5d083dfcd9a30e34b751e567deb3e7`.
Its SHA-256 is `f85a90ab34c6df47f975d4a4473fec0448f6eb0ec4ce9c82610b361e7c3c2f8e`.
The [regression receipt](evidence/F25_BINDER_INGRESS_OUTSIDE_AUTHOR_REGRESSION_2026-12-08.json)
has SHA-256 `485c33203697c28ce13a1575956e1dfeaf47a1da2be38c383d11762cfc030071`.

The unchanged grader recorded 22 exact, 19 incomplete, two mismatches, and
seven expected open bindings. The gate remains open. The two mismatches are
a copy whose expected arguments require an exact destination upfront and
a web request whose expected arguments specify a refresh preference. The
copy now binds a filesystem endpoint. Its observed kind determines the
exact destination under the effect owner. The web request now binds a
requirement for uncached retrieval. This carries through artifact lookup,
candidate discovery, and provider failure. The original fixture and its
grade remain intact. Separate tests verify actual copies to confirmed file
and directory destinations, refusal of an absent required directory, and
rejection of retained results during a strict web request.

### Outside-author regression after typed delivery binding

The unchanged outside-author suite ran through the isolated owner HTTP ingress
using the runtime source in `005c3962ef50f04bc80dbb20650a5f5c2a72452d`.
Its SHA-256 remains `f85a90ab34c6df47f975d4a4473fec0448f6eb0ec4ce9c82610b361e7c3c2f8e`.
The [regression receipt](evidence/F25_BINDER_INGRESS_DELIVERY_REGRESSION_2026-12-08.json)
has SHA-256 `b69ed29b87dc4f2fb54ffc38289903bcebadfdddec3dd92a06b161ebf52e591a`.
The gate is open. The unchanged grader recorded 30 exact fully specified
requests, seven incomplete, and three mismatches. Seven of ten intentionally underspecified
requests reached the expected typed gap. There were zero blocked network attempts.

Quoted notification properties and audible delivery passed the cases that had
previously reached an unavailable conversation lane or stopped short. A now-bound
directory listing carries a regular-file filter. The fixture predates that input
and records the additional filter as a mismatch. A separate test ran the listing
against a directory containing regular files, a subdirectory, and a symbolic
link. The page contains only regular files and reports incomplete coverage when more match. The two earlier destination and cache-policy mismatches persist.
The unchanged fixture and grader measure these inspected cases in isolation.
Desktop adoption and transfer to a fresh sealed suite require separate evidence.

### Unified ingress regression after named resources and inbox delivery

The owner HTTP ingress ran both unchanged suites with `dba254559` and intercepted
network effects. The [original suite receipt](evidence/F25_BINDER_INGRESS_UNIFIED_DELIVERY_2026-12-08.json)
has SHA-256 `37f2b87edde1147ac7cbdf428347e82b981ce01ba5a306ad49ba403eee9044bb`.
All cases met their expected handoff or open-input contract, including the two
that required follow-up. The resolved receipt contains 41 exact and 11 open. The suite hash is
`49999a37e3ee7da617eb5e17b60139d2ead3d414d89029eea09123d0fb06325f`.

The [outside-author regression receipt](evidence/F25_BINDER_INGRESS_OUTSIDE_DELIVERY_2026-12-08.json)
has SHA-256 `f633892df2e75558dc3ad075a708b72b88dda128ddf8606bbc976db350bdc864`.
The suite hash remains `f85a90ab34c6df47f975d4a4473fec0448f6eb0ec4ce9c82610b361e7c3c2f8e`.
Fully specified requests had 34 exact bindings, two incomplete bindings and four
mismatches. Eight of ten intentionally underspecified requests produced their
typed gap. Neither replay attempted network access outside the interceptor.

Ordered inbox previews now request all eligible messages when the user asks for
the most recent emails. The unchanged grader flags the added selection as a
mismatch because the older inbox check defaulted to unread mail. The separate
IMAP fixture checks a read-only snapshot, descending UID order, both requested
selections and a partial preview set. The earlier regular-file filter, copy
endpoint and strict freshness mismatches remain visible. The outside gate stays
open. The other gaps are package identity without an available distribution,
application launch, an unidentified sensor endpoint and a file revision with
unstated content.

### Outside-author regression after inventory-backed application binding

The unchanged outside-author suite ran through the owner HTTP ingress at
`6eb65494d35b65325c4230e8a0bef86ebdf2cb7d`. The suite SHA-256 is
`f85a90ab34c6df47f975d4a4473fec0448f6eb0ec4ce9c82610b361e7c3c2f8e`.
The [raw receipt](evidence/F25_BINDER_INGRESS_OUTSIDE_INVENTORY_2026-12-09.json)
has SHA-256 `8db80efbcae0883c160f25e01b4c57403092773fcab96008170d1ffef0c22ec7`.
The unchanged grader records 35 exact, four mismatched, and one incomplete
fully specified request. Of ten intended open requests, eight matched the expected
gap, one returned a different typed gap, and one did not produce a typed gap.
The gate remains open. The replay intercepted effects and recorded zero blocked
network attempts.

The Calculator request reached the application capability with the inventory name.
The package is absent from the observed distribution inventory. The sensor
request reaches ordinary conversation with a missing transport and endpoint.
The file revision now asks for both the intended changes and the destination.
The remaining fixture disagreements concern the regular-file filter, copy
endpoint mode, strict uncached search, and selecting the latest inbox messages
regardless of read status. The recorded verdicts use the original expectations.
Live adoption and transfer to a new sealed suite remain unverified.

### Transport clarification on the unchanged outside-author suite

The owner HTTP ingress at `85910550ba97d33171f201b830415982e1298fa5` ran the
same suite with the same SHA-256. The
[raw receipt](evidence/F25_BINDER_INGRESS_OUTSIDE_TRANSPORT_2026-12-09.json)
has SHA-256 `3101c7c3c9035a8ee22bb2251b4753995c59fc7b0ba9df83484d09b64e8e6942`.
The fully specified results are unchanged. Eight of the intentionally open
requests match and two differ from the sealed expectations. The gate remains open.

The sensor request now retains the resource named in the request and asks for
its transport and endpoint. It completed that clarification with no model
generation, capability dispatch, or network attempt. The sealed expectation
assumes HTTP and asks for a URL alone. The grader preserves that mismatch.

### Outside-author regression after mixed capability groups

The unchanged outside-author suite ran at `a7541295a9d4b3f1676e886ffa629084d7557b13`
through the isolated owner HTTP route. The [raw receipt](evidence/F25_BINDER_INGRESS_MIXED_GROUP_REGRESSION_2026-12-09.json)
has SHA-256 `8e28ec291a6295c52f2c72c039573cccff6f337a02bfdf1aff11e612addb7d40`.
The suite hash and verdicts are unchanged. Fully specified requests recorded
35 exact, four mismatched, and one incomplete. Eight of the ten deliberately
open requests matched. The gate remains open. The replay intercepted external
effects and logged zero blocked network attempts. The separate regression for
mixed groups checks a local file, a local reference corpus, and a calculation
in one request and tests completed source bindings across clarification turns.

### Earlier signed desktop verification, 8 December 2026

The signed macOS app verified source revision `28bc03ce5bbd361185f89f32b3e9b4cf4d83705e`
and reached conversation readiness. A typed request with the HTTP address first and a six-second
time limit completed with HTTP 200. A typed local-library request returned two entries and checked
the requested count against actual local results. The delivery journal marked both replies
complete, with verified response authority, zero generation, and no subsequent text mutation.
The library response retained the tail of its second excerpt. A request with the same source
and count and no topic returned a typed missing query. The history bootstrap returned both
completed exchanges and the clarification. These are signed-app probes of the selected paths.
The sealed unified assessment was open at this earlier revision.

### Signed desktop replay of the understanding question, 9 December 2026

On revision `2108e9fa8a16696d60ce37b7662b1214f5ceb6a2`, a desktop turn
asking about Aura's understanding of the user's words and her own words
settled in 148.56 seconds. Its reply gave the result of an unrelated
belief-history check. The final correction had been permitted to select
that answer from a claim in the draft.

The signed desktop verified revision `652128bebc8df3280d9db07ac203982fd30592a8`.
The same question, typed into the desktop composer, settled in 1.47 seconds
with `operational_state_serialization`, verified reply authority, and zero
model generation. The runtime bound the two questions to incoming language
interpretation and verification of its own outgoing claims. The signed chat
also proved a maximum of 15 at x = 3 in 0.60 seconds. The message displayed
both multiplication operators, and the explicit shortcuts button opened a
dialog that Escape closed. The earlier library reply was still visible after
the relaunch.

The procedure composer now checks joint prerequisites of a single observed
value before registering a chain. Two incompatible reads of that value can
only appear in a valid plan when the chain observes or writes it anew between
the reads. The tests cover rejection within a three-step budget and verify
that a second observation makes the four-step plan executable.

### Binding repairs from the next development pass

The foreground reader now keeps a named source's scope while it asks for a missing topic.
Bound result counts come from the source's declared result unit. A recognized local source
or an explicit HTTP method cannot fall through to a public web lookup when its binding is
open. File ranges, method names, structured payloads and separate artifact settings each
carry evidence from their clause. Pending dispatches preserve known inputs and list the
required fields still missing.

The inspected 52-case ingress regression passed with 41 exact handoffs and 11 typed
clarifications. A supplemental development suite found zero wrong handoffs after the
source-ownership repair. It still missed the exactness and typed-gap requirements, so
unified binding remains open. The new replay gate checks the proportion of exact fully
specified requests, validates each expected pending contract, and fails if any wrong
handoff occurs on either turn. It records calls at both the skill and action boundaries.

For a supplied injective coordinate-wise affine transition, the space carries its previous cuts forward
and intersects the resulting possibilities with the next observation. Transitions that merge states need
an image representation that accounts for overlapping predecessors.

For a finite additive objective, read the variable dependencies of each formal term. Eliminate decisions in reverse execution order and retain only the earlier variables each intermediate result needs. This preserves quantifier order across coupled choices. A certified policy can then use the observed prefix of the same problem without solving it again. A change in available actions, transition rules or payoff requires a fresh applicability check. [Dechter's bucket elimination](https://www.sciencedirect.com/science/article/pii/S0004370299000594).

The evaluation has three comparisons. Solve small instances by exhaustive enumeration to check values and witness choices. Grow independent instances so their full number of action sequences is enormous while their measured local work remains small. Grow coupled instances where the exact procedure must spend more or leave a residual. Record discovery, verification, evaluation, and reuse costs on the same runs. Record the maximum size of a retained table and the largest earlier-variable set needed by an elimination. Count eliminated states against the residual at each step to avoid crediting overlapping proofs twice. Hypothetical throughput and compounding factors belong in scenario analysis. Production evidence comes from measured end-to-end work across repeated tasks, including newly discovered bottlenecks.

The solver found 75 local terms in a single Floor payoff. For both adjacent and interleaved offers and replies, it computed an exact value of 150 with 300 local payoff evaluations and 450 reduction rows across \(4^{75}\) possible sequences. Scheduling disjoint components independently and materializing each payoff table at its latest decision reduced peak table entries from 304 to 230. Charged work rose from 5,099 to 5,174. Each reduction needed at most one earlier choice. A separate comparison checked the value and every descendant policy decision against enumeration in 150 generated games. Observed choices are fixed before dependency analysis, which can make formerly coupled payoff terms reducible on a single remaining axis. The mechanism applies to fixed choice domains with additive integer payoffs. Inferring an equivalent decomposition from an opaque simulator or general game rules still requires additional proof machinery.

In a payoff with eight independent decision ranges and one coupled pair, proving each independent wide factor
before attempting coupled analysis cut work from 3,481 to 1,688 steps. The solver returned the same exact value
over \(4 \cdot 10^{176}\) sequences and retained the response policy for both observed choices of the other player.
A whole-payoff affine proof still takes precedence when it settles the problem with one witness.

For a polynomial that is linear in each variable separately, the Floor checks the endpoint combinations
of each independent group of terms. It uses these exact bounds when the terms' separate bounds cannot
establish the sign of a discrete difference. On a coupled problem with more than \(10^{42}\) possible
sequences, the earlier solver exhausted the table representation. The new proof used one payoff
evaluation and 1,273 metered steps. The same computation bounded a coupled successor during regime
discovery. The independent verifier proved preservation across \(10^{20}+1\) integer states.
The argument binder uses the same bound when a whole class of possible inputs rules out an operation's
claimed result. A test excluded a rival over \((10^{20}+1)^2\) assignments when it could never return
the requested count. A count inside the proved envelope remained possible.

The payoff solver recognizes independent sign changes when the legal choices
are closed under negation, every corresponding polynomial exponent is even,
and the original evaluation stays within its integer limits. One coupled test
evaluates 60 representatives of 315 continuations and returns the same action
for every history as exhaustive search. A directional term on one axis raises
the count to 100 representatives. Signs on the other axes still reuse the proof.
Zero has one image on an independently reflected axis.

When an affine remainder repeats, the Floor classifies one residue and uses the
full progression of its copies. Exact counts include incomplete cycles at the
edges and subtract retained exclusions. Joint observation planning uses
congruence to skip pairs of classes that cannot intersect. The unified chat
handler verifies a 127-residue joint distribution over \(127 \cdot 10^{25}+1\)
positions without a model generation.

Line-placement search measures a board once and carries its line counts to each
child, updating only windows that contain the changed square. The same lattice
offset formula accounts for signed and strided directions. Desktop drag
coverage reuses verified segment intervals after coordinate translation,
positive scaling, or axis exchange. Its intervals preserve open and closed
faces. Walking checks interior terrain even when the two endpoints have equal
support heights. These checks exercised isolated runtime and ordinary handler
entry points.

### Reuse positions across translations and tile permutations

The shared lattice evaluator keeps positions as a function of an origin and
one integer step. For a relative path \(p(k)\), a translation by \(d\)
gives \(p(k)+d\) at every admitted step. If the path, its bounds and every
blocker translate together, the original reach proof applies to the entire
family. A shift of the mover alone changes its relations to fixed geometry
and needs a new boundary and blocker check.

The Floor's `lattice_path` request handles signed strides and integer
polynomial axes through degree eight and 32 dimensions. It splits integer
polynomials into monotone pieces using finite differences and searches those
pieces for entries into boxes. The receipt describes the reachable prefix
and the first blocked or out-of-domain step. A path with several phases uses
one polynomial per axis and residue and orders the obstruction times on the
original step counter. This supports sampled spirals with polynomial radius
and a finite cycle of directions. The proof concerns sampled lattice points.
Continuous collision between samples needs a swept-volume check.

The same construction accepts an integer linear coordinate map of full
column rank. It multiplies the polynomial coefficients by the map once and
carries the reachable prefix into the exact image of the original lattice.
The image can have more dimensions than the source. The proof covers
reflections, shears and integer scalings because the boundary and blockers
move under the same map. It does not establish membership in an enclosing
box or claim to preserve physical distances. Exact pairs of corresponding
points can determine the matrix and translation without a fit. The solver
checks rank, integer coefficients, consistency of every point and injectivity.
The transferred reach proof still assumes the target geometry is the image of
the source geometry.

For a fixed environment, the same path can also be read backward. Its exact
coordinate extrema give the full box of origins that keep every sample
within the boundary for the requested horizon. Each blocker is then checked
against all translations of the path from that box. The proof either admits
the whole box or gives an origin and step that collide. A collision witness
leaves the safe subset open. The count of boundary-admissible origins does
not count those as proven safe.

The Floor's `lattice_tiles` request represents a rectangular grid of
equal-shaped tiles by its dimensions and sparse disjoint permutation cycles.
Every local coordinate moves by its tile's translation. The checker visits
the affected seams to establish whether undirected unit adjacency survives.
It supplies a counterexample when it changes. Directional rules, obstacles
fixed in the world, valuations and cross-seam behavior need their own proof.
The board line engine uses the same integer affine interval calculation, and
the exact chat specialist accepts the path contract.

The [14 December signed runtime probe](evidence/F25_SIGNED_LATTICE_TRANSPORT_2026-12-14.json)
on `c402860c8` returned two native Floor receipts through desktop chat.
One recovered an affine frame from four paired points and transported the
reachable positions into three dimensions in 1.98 seconds. The other moved
31.2 sextillion lattice positions by permuting two tiles and gave a changed
seam in 0.84 seconds. Both used zero model generations and kept proof
integrity healthy.

## Discover and certify invariants

- **Accept a typed transition specification.** It declares state fields, legal actions, when environment choices are made, disturbances, entry and exit predicates, bad states and valuation. Each claim names the transition model and its version. An alternating or simultaneous game specifies when the policy can observe the environment. For an intermediate regime, check all entries, including re-entry. A transition that exits can require a separate postcondition or remain outside the claim's scope.
- **Generate conjectures from evidence.** Derive candidates by examining traces, dependency structure, interventions, exact programs, or previously verified lemmas. A typed grammar defines legal expressions. The current discovery path works entirely from executable programs, observed domains, and independently checked prior policies. Computational tests choose which obligations to spend the search budget on. Candidate origin and independent proof status stay available downstream.
- **Check each obligation.** Prove initiation, exclusion of bad states, and preservation until exit. A controlled invariant includes a legal witness policy and checks every legal disturbance after that policy's chosen action. It also checks that the successor relation covers the declared outcomes. Partial transitions and empty disturbance sets require explicit semantics. Separate a safety policy from a reaching or winning policy, which can additionally require a ranking function or value bound. Check non-vacuity, model agreement with held-out outcomes, and usefulness before practical adoption. Statistical fit remains an observation about the data.
- **Use counterexamples to refine.** A concrete replayable counterexample can tighten the predicate, add a missing precondition, require a different witness action, or reject the conjecture. A spurious counterexample refines the abstraction. Retain those two kinds separately. Search a typed grammar with finite budgets and use proof obligations to validate repairs. Verified counterexamples can become learning examples where data provenance and consent already permit it. [Solar-Lezama's counterexample-guided synthesis](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-176.html).
- **Compose and transfer.** Persist the predicate, scope, bound or horizon, transition signature, witness, verification method and obligations. Record exact proof, bounded proof, empirical support, counterexample and unresolved as distinct evidence. Reusing a lemma in a new setting requires demonstrating its assumptions there. Structural generalization may propose a smaller lemma or a shared primitive and then gets its own check.

## Integration and delivery order

| Work | Consumers and proof of adoption |
| --- | --- |
| Compact integer domains and exact Floor class cuts | Existing procedure, binder-option, and numbered-world evaluation APIs. Measure equivalent concrete runs, total domain size, residue, work charged and storage. |
| Event-specific intersection, projection and symbolic refutation | The possibility ledger in `core/cognition/what_could_still_be.py`, its inquiry and prospective planning readers, and runtime state observations. Test revision recovery, late proposals, and retained dependencies under repeated events. |
| Checked invariant obligations and witness policies | Use the Floor for decidable obligation fragments. Add a finite transition verifier, followed by a verifier for compact relational specifications. Gate cheap reuse on verified applicability. Exemplars include scheduling, procedural postconditions, policy safety and exact game search. |
| Candidate synthesis and refinement | Reuse semantic procedures and measured replay, including negative examples. Test blind law discovery, planted false patterns, budget exhaustion, safe proof composition and a genuinely held-out domain. |
| Certified search and learning | Use bounds in world search and observation-backed opponent modeling. Feed checked proof reuse and independently measured savings into procedural learning, intrinsic progress and metacognition. Evaluate total cost including failed synthesis attempts. |
| Binder and live F25 checks | Bind source-backed candidates to declared semantic field types. Constraint propagation can eliminate impossible bindings, but it cannot invent a missing value or resolve two equally supported meanings. Replay the blind suite, then measure actual desktop effects and clarification behavior through normal ingress before enabling new authority. |

The Floor keeps integer progressions compact through class evaluation, registered procedure checks, and the binder's typed effect analysis. An incomplete world search can refute a class where it proves an incompatible forced outcome. Exact optimal distances and upper bounds remain distinct. The optimizer proves extrema for a quadratic using endpoints and the integers beside its vertex on each progression. It can group additive terms on an independent variable and discover independent quadratics when algebraic cancellation removes the couplings from the written payoff. The binder uses the same polynomial evaluator to prove when missing integer inputs cancel from an already identified expression. Agreement between computations keeps their receipts within the exact request span and scope.

The regime checker in `core/cognition/floor_regime.py` evaluates initiation, active entry, exclusion, witness legality, and preservation against a supplied model. Its separate searches refine the policy for a supplied invariant or find a closed region for a fixed policy. The joint search starts from the declared safe states and checks the resulting state-only policy against every declared disturbance. An exhaustive action search can exclude a class when every available action fails. A symbolic witness search can propose a narrower invariant that preserves all entries and must independently prove it. Exhausting that subset leaves the wider search open. Domain discovery bounds successors under their branch guards and projects disjoint action envelopes from conditional legality predicates. For coupled affine constraints, the projection uses the state bounds supplied by the current contract or established by the safety, exit, and branch predicates. An unbounded legality predicate can still support a policy when the verifier proves the candidate's legality and successor closure. The solver records the absence of a finite action envelope. For wide domains, witness discovery inverts affine legality and successor boundaries, substitutes exact extrema of disturbance terms, and composes policies across proved state regions. Tests prove a piecewise policy over \(10^{30}\) actions and an independent policy safe for \(10^{17}+1\) possible disturbances. Affine congruences can derive witnesses directly on a declared action progression. This can cross
an arbitrarily wide gap between progressions under the syntax and integer budgets. A quadratic
congruence outside the supported fragment leaves an unresolved answer. The durable store retrieves policies by exact dynamics and by shared executable structure with matched parameter roles. It keeps duplicate program subexpressions once in a bounded, validated acyclic graph. Large programs may appear in a receipt as `proof_programs` under `aura.floor_policy_programs.v1`. A regression replays a 120-decision policy with repeated branches from this format and rejects a retained recipe that reads an undeclared input. Before reuse, the checker reruns every obligation against the current transition specification, including action membership. The typed chat route exercises the solver in integration tests. Transition discovery from traces, dependent minimax domains, and ordinary live adoption remain open.

This work shares the existing F25 docket with reply availability, source integrity, and real actions from ordinary language. The plan does not mark those tracks done. Worst-case tightly coupled inputs may still require many splits, discovered predicates can be true without being inductive, and a sound proof remains conditional on the specified world.

## Signed-app evidence, 7 December 2026

The signed runtime verified revision `30412e45b8f72fffcf6bdd713c4da074427863d4` and reached
chat readiness. A live device forecast error won the workspace. The pump reported two rechecks
at the time of inspection. The latest was acquired 0.70 seconds after the nominal reading
named in the recheck. Paired tests exercise the same pump with and without the broadcast,
including a win followed immediately by a scheduled acquisition. Only a separate
off-cadence acquisition counts as a recheck.

The native chat window delivered a checked maximum of 49 at `d = 7` for
`max d in [0, 14]: d * (14 - d)`. A specialist outcome from that turn won the workspace.
The controlled comparison tests separately verify a change in the real recurrent substrate
when the checked specialist result is broadcast. That comparison covers the Floor path.
The native calculation exposed game terminology in a single-objective answer. The
renderer now describes the extremum and its witness using the typed decision objectives.

The signed chat handler answered the compound question about ability, software architecture,
and labels in 3.83 seconds with operational-state authority and no model generation.
It replayed an identical proof request and returned HTTP 409 for either a changed attachment
ID list or changed pasted-text ranges under the original idempotency key. The native Work
panel displayed short source labels and separate durations on the reported glacier inquiry.
The earlier Chromium and WebKit tests also covered the narrow layout. These results establish
the tested paths and leave the sealed binding gate and broader specialist coverage open.

### Specialist coverage and delivered results, 9 December 2026

The owner chat route offers bound inquiry observations to the workspace after
validating the requested source and counting usable entries. The observation
carries coverage counts. Source text and the conversation never enter this
signal. An offline response to a public-web request offers no observation.
Replaying the same exchange returns its saved reply without running the inquiry
again. In paired tests, broadcasting different observed counts changes the
recurrent state in different ways. When the broadcast is withheld,
the states remain equal. The subscriber also distinguishes proof and refutation
receipts from the Floor. These are isolated runtime and browser checks. The
resident signed app still runs its earlier build during the overnight evaluation.

The governed file path also offers its verified disposition to the workspace.
Confirmed presence and absence produce distinct recurrent states in the paired
test. With the broadcasts withheld, the states stay equal. The workspace
signal carries the disposition alone.

Bound chat delivery keeps confirmed transport, effect reconciliation, and
complete output coverage distinct. An HTTP body or terminal view that exceeds
its display budget carries an explicit partial result. The completion field is
bound to the response digest and checked at outer delivery. Literal body data
stays inside the code block even when it contains shorter Markdown fences.

### Composition and delegation

The native task engine now uses the same Floor reader and proof worker as
chat. A compound task can use a checked proof as the source for a later
capability. The dependent write receives the result through the task engine's
typed output port, with the exact proof receipt identity. In isolated tests,
a request to maximize an integer expression produced 16, and a second
request proved divisibility for every integer assignment. Both reached a
captured governed file call with their computed answers. With proof admission
deferred, the write stayed pending and the plan retained its resume ID.
These tests used the real proof worker and intercepted the destination write.

The task engine can also obtain the problem itself from a governed file read.
The file reader checks the source while reading and preserves a complete
text observation. After a saved plan is reloaded, the proof step receives
that observation through a typed input and the report step receives the
proof through a separate port. The isolated recovery test calculated a
maximum of 90 and captured the resulting write request without rereading
the file. A file without a complete formal problem produced no write.

Owner chat can also pass a governed HTTP read to the same proof worker
when the request names the source and directs Aura to solve its result.
The proof links the exact request arguments, redirected response URL,
and complete UTF-8 body to the computed result. In an isolated ingress
test, changing the body returned from the same address changed the
checked maximum from 121 to 81. The turn records the complete source
observation before it attempts a proof. A complete body without a formal
problem carries the observation receipt alone. Partial responses and
invalid UTF-8 cannot supply a complete observation. Replaying the turn
reused its recorded reply. The test intercepted transport and used the
actual HTTP adapter and proof worker.

Task recovery uses the effect scope of the admitted invocation. A saved
HTTP GET can return to pending when its registration still matches. A
saved DELETE with an unresolved effect requires reconciliation. The
recovery test captures the actual persisted attempt and changes the
registration before loading it in one run. A separate paired test
replaces an upstream observation during the durable write. The dependent
write stops before dispatch when its saved input receipt has changed.

Recovered Work steps and native task plans recheck their prerequisites
transitively. Task commitments close from verified execution evidence.
Offered drafts, source landings, and completed investigations can establish
progress while the original objective still requires an outcome check.

Task plans now use the same registered operation readers as owner chat.
They keep exact arguments literal and seal them with the actual registration.
A changed argument, registration version, or executor blocks a saved call.
The inspected v15 regression passed all 32 specified stages and 10 open
stages through owner HTTP ingress after the extraction. The replay
intercepted effects, with zero blocked network or process calls and no
missing generation receipts. Its receipt SHA-256 was
`cc1fa9a3c0c7b6aba74c4dfe9de0c80770f38c6be5e4f182a5cc0a460494d37e`.

One owner-chat request can group a distinct file read and registered
computations with an inquiry tied to an identified source. Each member retains its capability contract, exact clause,
and effect scope. The runtime reserves the group before running members and
records each outcome. A group containing a write stays open before any
member runs. The owner-ingress test uses a temporary file, a local corpus,
and a registered calculation. Retrying the exchange replays the result
without rerunning any member. A complete source binding survives another
member's clarification. On resumption, the runtime checks the original clause,
source, registration and values before executing any member.

The shared procedure executor also supports a narrower delegation contract
for dependent chains, now used by Floor. A backend receives only declared
state inputs and context with known non-model evidence. The procedure records
which keys it read and which earlier execution wrote them. An outcome must
carry owned evidence before it can satisfy a goal in this mode. A controlled
file-to-computation chain verifies transitive evidence and blocks an
undeclared input. Automatically composing new provider chains for ordinary
chat still requires further integration.

The autonomous task engine checks a retained result before passing it to a
dependent step. A new receipt binds the producer's attempt, request arguments,
input bindings, and versioned output contract to the captured value. Recovery
tests alter those fields independently and confirm that the consumer never
dispatches. Prior receipts without this evidence need a new observation before
their result can feed a dependent step. A dependent computation also seals the
specific input receipts it used. Before resuming a longer chain, the scheduler
checks those receipts recursively. The test replaces an original observation
with a valid new receipt and confirms that a result derived from the earlier
observation cannot authorize the final step.

The native chain planner can bind a registered offline source through the
same inquiry reader used in chat. It selects a producer with an attributable
text output and passes that output through the same verified result port as
web sources. A local document contributes its retained ID, digest and passage.
The recovery test opens a local corpus, reads a requested entry and restores
the plan before the consumer runs. When a document witness is absent, the
consumer stays closed. An ordinary live request through the task engine
still needs verification.

At execution and recovery, the scheduler checks required arguments and the
dependency graph before any step can start. A prerequisite must have a verified
outcome. The ready frontier and selected execution wave are recorded with the
registered effect scope decision. Parallel work requires a read scope and a
plan that permits concurrency. The previous counterfactual comparison logged a
preference that could not affect execution and has been removed from this path.

## Coverage of the symbolic architecture

| Phase | Exercised capability | Work still open |
| --- | --- | --- |
| I. Eliminate unnecessary computation | Local minimax elimination, charged factor and policy storage, conditioned observations, and signed exclusions. Proof reuse checks containment against both product and correlated inputs. | Measure sustained throughput, latency, and memory together in ordinary runtime traffic. |
| II. Represent possibility implicitly | Compact ranges, disconnected progressions, signed products, and exact affine routing. Signed exclusions follow coordinate swaps. Linear frames retain multiple inputs per output and use measured equalities to prove when a reset preserves all distinct states. An exact count and a symmetry proof survived discarding a coordinate from a measured slice of a `(10**24 + 1)**3` input grid. Disjoint weighted sums also share one retained coordinate per proportional group. This counted `(3*10**25 - 2)**2` distinct outputs from `10**100` inputs, and 360 smaller comparisons matched exhaustive enumeration. A product of integer progressions retains one lattice representative per output when the kernel directions use disjoint input axes. This counts overlapping sums across `10**117` inputs and carries the checked support into later transforms. | Count images where kernel directions share axes and for disconnected inputs beyond the checked fragments. Connect consecutive real observations through the owning state ledger. |
| III. Compress reasoning | Minimax retains decision-local policies, checks actual observed prefixes, and reduces separable regions early. The regime checker refutes failed obligations by state class. | Run ongoing scoped refutation and retain independently checkable certificates beyond the current shared policy programs. |
| IV. Discover invariants and witnesses | The verifier checks entry, safety, action legality, and all admitted disturbances. Synthesis combines affine legality, successor constraints, congruences, and structure from prior checked policies. The native trace worker learns deterministic finite models from observed legal choices and trials. | Acquire the observations and resolve hidden state in unfamiliar environments. Learn reusable primitives from traces and executable components. Measure generalization and verify learned claims independently. |
| V. Ground familiarity in existing structures | Matching compiled transition structure gives policy candidates, then the current verifier decides applicability. Verified policies persist across worker restarts. | Connect prior proof structures to other cognitive representations and measure ordinary-use transfer. |
| VI. Inspect structure and report unresolved work | The solver derives local decision dependencies, action boundaries, and bounded witness proposals. The checker leaves unsupported or exhausted regions open. | Run background structural analysis with budgeted refinement. Test whether additional reachable descriptions resolve each hard case. |
| VII. Keep proofs relative to observations | Receipts bind to the exact problem, including observed history. Transferred policies are checked under the current rules, state space, action space, and disturbances. | Subscribe to authoritative changes and recheck dependent claims as a continuous activity. |
| VIII. Integrate with the runtime | Typed procedures, a separate worker, explicit chat ingress, implicit pursuit of typed goals, proof activity records, and the binder's grounded effect checks use the shared computation. | Extend ordinary language ingress, durable learning and autonomous goal selection under measured resource budgets. Verify the latest integrations in the signed app. |
| IX. Measure generality and limits | Generated games and signed-product intersections have exhaustive small references. Wide policy, binder, and factor tests measure the compact paths. | Run held-out ordinary tasks across domains, compare complete pipelines, and document where each proof fragment stops. |

## Measuring binder transfer

Freeze the runtime revision, installed grammar asset, case input, gold expectations, and
execution fixtures before the first run. Keep three independently reported tracks.

| Track | What the test changes | What counts as evidence |
| --- | --- | --- |
| Familiar capabilities | Fresh speakers, paraphrases, operand order, distractors, conditions, negation, compound requests, and corrections | The same owner chat ingress resolves the same meaning across paraphrases and distinguishes neighboring requests with different effects. |
| New capability contracts | Register unseen service schemas with their own field names, inventories, conditional requirements, nested operands, and units. Leave the binder revision unchanged. | Strict argument validation, attributable source spans, correct capability and action selection, verified outcomes, and an exact typed gap when evidence is missing. |
| Runtime behavior | Complete bounded actions in an isolated state store. Exercise unavailable resources, concurrent turns, retries, and a new session. | Independent state or output observations prove the effect, scoped follow-ups preserve established inputs, and mismatched sessions, ambiguous requests, and denied effects dispatch nothing. |

Retain the scope of every test and report exactness per domain and per construction.
Measure dispatch attempts, validation, completion, model calls, and cold and warm
latency separately. A transfer claim requires correct execution or the specified
safe open state on the declared cases, with zero unauthorized or wrong dispatches.
Each missed case remains in the sealed receipt. A run with changes informed by that
receipt belongs in the regression track.

The Berkeley Function Calling Leaderboard distinguishes argument matching, relevance,
execution, and multi-turn cases. Schema-Guided Dialogue holds back services and domains
to test transfer from a new schema. JSON Schema conditionals give concrete forms of
required, excluded, and dependent properties to exercise. [BFCL](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/31680.html),
[Schema-Guided Dialogue](https://cdn.aaai.org/ojs/6394/6394-13-9619-1-10-20200517.pdf),
[JSON Schema conditional validation](https://json-schema.org/understanding-json-schema/reference/conditionals).

Revision `32d79d2ac` admits exact operation binding through a capability's input
declaration and registered effect scopes. A development test uses an independently
named measurement capability with an operation-dependent physical tolerance. It
measures binding, unit conversion, and a missing tolerance at the chat reader.
The [new-schema suite](../tests/fixtures/binder_transfer_sealed_20261208.json)
and its computation fixtures were pushed in `a262adf29` before the first run.
The [sealed receipt](evidence/F25_BINDER_TRANSFER_SEALED_2026-12-08.json)
records execution of panel geometry, device energy, and nested sample analysis
through the owner chat ingress. The harness validates the dispatch and runs the
registered local computation inside the replay sandbox. It intercepts other
effects. The receipt verifies the fixture computations and their displayed
results. Live desktop authority and durable follow-up still need separate runs.

The first run left the transfer gate open. Each new domain completed local
computations with no generation. Typed gaps retained the named operand. The
misses include different grammatical attachments of the same dimensional
argument, a fronted adjunct, two destination placements around JSON, a property
question without an operation verb, and requests that reached the conversation
fallback instead of completing within the replay budget. No wrong dispatch was
observed. The suite's digest is
`991c93d3d38168d52da9947a5facda33ed0c536ca9d2bf7b16e6bc8d354657c1`.

The [attachment regression](evidence/F25_BINDER_TRANSFER_ATTACHMENT_REGRESSION_2026-12-08.json)
uses the original inputs against `9ce84488d`. Shared grammatical attachment
rules closed the dimensional and JSON placement misses. The property question,
pure prohibition, and compound request still missed the isolated turn deadline.

The owner chat can now answer a typed question for a registered read or pure
computation. An explicit reply references the original delivery record. The
runtime checks the current conversation, capability contract, and unchanged
arguments before handing the completed inputs to the existing authority gateway.
A regression reopens the delivery journal, answers with a quantity, and checks
the computed result. A different conversation, a changed contract, and an extra
action in the reply leave the operation open. Replaying the same answer returns
its recorded output once. Desktop adoption still needs a signed-runtime check.

The [unified ingress regression after the boot repair](evidence/F25_BINDER_INGRESS_BOOT_REGRESSION_2026-12-08.json)
used the inspected 52-request fixture through a single owner chat route, with
the runtime changes in `ceb8c7871`. Every request reached the expected typed
handoff or clarification. The download and endpoint-status requests returned in
0.75 and 0.11 seconds after the intercepted HTTP calls. Their terminal notices
reported the unavailable conversation lane, so success for those rows is
limited to argument binding. The receipt digest is
`43701c6ffc3ef68084caa403e0380a8e4bd4739c2f80164bfffe8d18f0a0c0d9`.

Revision `85cee25d8` restores the answer control with the durable transcript.
An explicit reply through the same authenticated desktop transcript can resume
the read or computation under a new runtime-issued epoch. A separately named
conversation remains a distinct scope. The history regression restores the
link to the sealed question without treating the runtime notice as speech.

### New-schema transfer regression with durable groups

The [regression receipt](evidence/F25_BINDER_TRANSFER_DURABLE_GROUP_REGRESSION_2026-12-08.json)
records revision `6f250f7ecbdecfcebdc26782dfd03f90fa46b7ce` against the original
sealed suite and unchanged capability declarations. It records 17 exact
computations, three expected typed gaps, 11 expected non-dispatches and one
incomplete property question, with zero wrong dispatches. The receipt SHA-256
is `8129068f567200da7c39879ca05395cdc68f11eb87bb0843b3a60249d71a24c7`.
The panel registration in that fixture exposes the measurement command. Its
schema lacks the observation that links a question about width to that command.
A separate cross-domain test checks property questions on schemas that declare
the observed property and its operand.

The owner chat now composes fully bound read and compute clauses across
registrations. Each member retains its own argument and effect scope.
A partial result can carry earlier observations when a later member is held.
The durable clarification checks every saved operation against its current
registration before running any member. The regression reopens the delivery
journal, supplies two missing quantities in separate turns, and observes all
three requested computations in order with zero model generation. The original
suite was written before grouped continuation existed and its compound case
tests only non-dispatch. Signed desktop adoption and independently specified
group effects remain separate checks.

## Resourcefulness during an open goal

An action can change what a system knows before it changes the target. Tetris players sometimes use physical rotation to resolve a question about a shape more efficiently than reasoning about the rotation internally. People also create external reminders without being instructed, and their confidence can guide whether they do so even when confidence differs from measured ability. Aura needs observable resources and measured reliability for the same reason. [Kirsh and Maglio](https://doi.org/10.1207/s15516709cog1804_1), [Boldt and Gilbert](https://pmc.ncbi.nlm.nih.gov/articles/PMC6889107/).

Adaptive expertise adds a second demand. A familiar operation can be efficient while a new problem needs a different representation or a different use for a familiar tool. Comparing distinct successful examples helped people abstract structures that they could apply in new domains. Aura can conserve the executable structure, its preconditions, and independent outcomes from each case, then recheck applicability to the new case. [Schwartz, Bransford, and Sears](https://aaalab.stanford.edu/assets/papers/2005/EffInnovTransfer_SchwartzBransfordSears_2005.pdf), [Gick and Holyoak](https://reasoninglab.psych.ucla.edu/wp-content/uploads/sites/273/2021/04/Gick_Holyoak1983_SchemaInduction.pdf).

The unit of work is an open goal and its evidence. When an approach stalls, retain the missing observation and the procedures it could make applicable. Imagination can propose distinct ways through with explicit predicted outcomes. The experiment chooser can compare supported predictions against measured time, compute, and effects. A resource must supply a new observation, a checked answer, or a recorded limit. Persistence keeps the goal and evidence across interruptions and changes the method when the old one has no remaining work. Curiosity and competence receive observed progress through the action outcome, while thermal, memory, and permission gates protect foreground work. [Lieder and Griffiths](https://doi.org/10.1017/S0140525X1900061X), [Brandstätter and Bernecker](https://doi.org/10.1146/annurev-psych-020821-110710).

Own-time inquiries now retain attempted resources, elapsed time, and attributable passages across restarts. They can move to another resource after success, an empty read, or temporary unavailability. The journal checkpoints a resource attempt before checking
its passages, so an interrupted check can resume from the retained evidence. Resource progress remains
separate from proving the answer. Own-time goals and desktop math use the same Floor worker. The
inquiry journal retains the sealed Floor receipt and checks it against the original question before granting
completion after a restart. The task engine consumes the recorded completion and evidence addresses. A narrow passage checker can resolve a direct assertion when independent publications carry it and retained evidence does not contradict it. The procedure planner exposes missing observations and incompatible inputs of partial plans. During execution a measured goal obligation constrains the next step, including at the exit of a nested procedure. The result retains the measurement if it contradicts the plan. Composition with the experiment chooser, repurposing tools from observed effects, learning higher-level strategies across domains, and iterative consultation through an explicitly authorized resource still need end-to-end evidence. Evaluate the closed loop by removing the easiest resource, changing available tools during pursuit, and comparing the selected actions and eventual goal outcome with a fixed procedure under the same budget.


In action composition, the same simulation now determines the endpoint
and the number of primitive steps. Cached simulations are bound to the
world, instruction and state. A repeated state proves a cycle in a
deterministic world. A depleted work budget leaves the outcome open. The
learner rejects a candidate when any supplied holdout fails and records
benefit only after the primitive comparison finishes. It now generates
candidates as it needs them. Tests cover a 257-step approach to a fixed
point, exact comparisons over structured states, and a partially successful
candidate the older learner would have kept. The retained-world readers
also checked 1,332 saved worlds with zero failures.

### Signed desktop library reconciliation

The signed desktop at `fe03034df` displayed and durably completed the
one-entry local-library glaciers request with status `bound_inquiry_observed`.
It showed one entry from the installed Wikipedia corpus. Delivery took 16.21
seconds during startup recovery. The Work isolation regression exercises
unrelated and ambiguous references across tasks and principals. Project
recovery reopens the same durable experiment when its objective was interrupted
before it could record the handoff.


### Signed desktop bounded decision proof

The signed desktop on `3e2a18d1d` accepted
`max x in [0,39] min y in [0,39]: x*y % 17` from its normal composer. It
displayed the exact minimax value of zero and the first choice `x = 0`.
Turn `0115512ccb4b` recorded `floor_proved` and delivery in 1.52 seconds.
The durable delivery journal recorded the completed response with HTTP 200.
This uses the current-position proof after the full policy exceeds its
table budget. Where interval analysis cannot establish that every payoff
is defined, the same search checks all surviving continuations under its
remaining fuel and carries the coverage mode in its receipt.

### User-visible findings and private reflection

The signed desktop exposed two unsolicited summaries of open inquiries about
traffic and cognitive load. The runtime attributed their delivery to the
own-time scheduler. The reflection step had put the drafts in the same
queue as findings from the underlying work.

Reflection now stays with the action and its observed outcome in Work.
The Work panel can open the recorded account beside the reflection.
Existing verified inquiry findings still compete to be shared. Before
delivery, the runtime rechecks their recorded question and evidence and
uses the checked answer directly. The regression exercises an unfinished
inquiry across persistence and verifies that a checked answer can still
reach chat without asking the voice to decide what happened.

The runtime used to subscribe to the display thoughts feed and construct
capability arguments from prose tagged with an internal source. That
subscriber and its execution service have been removed. The source tag
describes who published the thought. Governed initiative and procedure
paths carry their own requests and evidence for execution.

Making keeps program type in the runtime's authority. A directed creation
can name a type, and revisions carry their existing type. If the kind is
unresolved, Work holds a typed clarification before design starts. The
chosen type constrains the schema handed to the designer.
On signed revision `752a80edf`, an ordinary request naming two types was
admitted durably in 3.574 seconds through `/api/chat`, with zero model
generation in that turn. Work held a `program_type` question and rejected an
answer that supplied no type. No artifact was created.
[Signed receipt](evidence/F25_SIGNED_MAKING_TYPE_2026-12-17.json)

An owner request naming a retained board can now use its checkpoint and
observed window directly. The checking path also covers a game left open
across a restart. It carries the window identity into the input stage and
requires the board player to reconcile the physical position before a move.

Own-time inquiries consult the local library and memory before the web.
The inquiry journal records both the readings awaiting a check and the
result after checking, including when the available sources were
exhausted. The Work view checks whether an earlier answer is still
supported on the current date before showing it as answered.

Revision `5b49f789c` limits autonomous chat follow-ups to newly checked results
for the exact question in the owner's current desktop exchange. Delivery checks
the exchange again after the transcript write. Replaying the same result uses
the same transcript ID. Work retains the inquiries and reflections. The
signed runtime on this revision served a Floor result through chat and returned
the same result on retry. Live autonomous follow-up in the native window
remains unverified.

Revision `54d6ec60c` lets the chat recovery path deliver a complete native answer
when a generation lane fails. The result must belong to the same request and
turn. Partial tool observations and conflicting answers remain evidence for
the turn. The regression checks transcript completion after a lane failure,
preserves the model-use record, and rejects evidence from another request
or a closed turn.

### Live Work after restart and evidence at planning time

The signed app reported revision `a20a88c7b` with verified source and
healthy integrity. The owner chat HTTP route returned three entries from
the installed Wikipedia library in 3.75 seconds (`bound_inquiry_observed`,
turn `9c16710d5a8a4f1f93463a0ae9270865`). The earlier Work ledger records
credited public web links for the library request. The new chat result
identifies its local source explicitly. The same live route proved the
maximum of `d * (14 - d)` on `[0, 14]` to be 49 at `d = 7` in 1.09
seconds (turn `fe3c5befd1f7421296ed939e1cbc57dc`). The Work endpoint
retained the inquiry and reflection lists after restart and read the
registered values, live drive budgets, and preference weights.

An experiment now yields first at its own checkpoint. If that checkpoint
is missed, the work owner cancels the exact generation task and drains
admitted file writes before releasing the work. Verification covers
resumption, cancellation during the initial program checkpoint, and
generation lease ownership. Checked chat follow-ups carry their exchange
delivery receipt into the action outcome. The receipt anchors that outcome
when a later message changes subject or the conversation goes quiet.

Owned native procedure planning now uses the provenance requirement at
search time as well as execution. The regression supplies an unowned value
before planning, verifies that a registered producer can replace it, and
holds execution when the required provenance disappears. The proof for a
new sealed binding suite and live autonomous completion are still open.

### Ten-family sealed owner-ingress assessment, 9 December 2026

The [suite](../tests/fixtures/binder_ingress_ten_families_seal.json) was
committed at `9f41bea002c1785c25d35fda32252de440d5c571` before its first run.
It pinned runtime and harness revision `86429c71f799de20c67559b349351018cb0a1dff`
and the installed parser assets. The suite digest is
`44a59c49d866dc22469cd8da5dfabf34db5c42565d7222ababd20f8fc448199b`.
All cases entered through the same owner chat handler. External effects
were intercepted at dispatch. The [first-run receipt](evidence/F25_BINDER_TEN_FAMILIES_SEALED_2026-12-09.json)
records 18 exact, 3 intended typed gaps, 18 incomplete, and 1 disagreement.
The disagreement is the HTTP timeout gold encoded as integer `13` while
the contract returns floating-point `13.0`. No case attempted network
access. The preregistered gate stays failed. The receipt and its suite
retain the first-run record.

The misses exposed distinct gaps in range and resource attachments,
negative effect alternatives, installed distribution identity, source
qualifiers, multi-sentence delivery arguments, and typed clarification
for partly specified commands. The replay also exercises new registered
property schemas in a separate integration test. That test keeps an
observed operand across a durable clarification and checks the typed
result from the normal chat finalizer. Fresh new-schema generalization
still needs its own sealed cases.

### Signed desktop checks after context and delivery recovery, 9 December 2026

The signed desktop runtime verified source revision `868c215211b205c59418c124b1152e5ff3569a02`.
The owner chat endpoint committed three isolated turns to its durable delivery journal.

- `c903b9b63753475c9b111a81bb4e90a3` proved the minimax value of
  `max x in [-1, 1] min y in [0, 10^26]: (y - (10^24 + 3*x))^2 + x`.
  Aura returned value `1` and action `x = 1` in 1.67 seconds. Its receipt
  recorded native Floor authorship and zero foreground model generations.
- `542b79ca6bf2420692f3831acf0f9836` bound the count, topic, and owned
  offline source in “From your local library, give me 2 entries on saline lakes.”
  Aura returned two Wikipedia records in 2.07 seconds with zero model generations.
- `64c3dc4b272344878ef18d255fc04a53` answered “How would you define yourself
  as software?” in 0.13 seconds from the runtime architecture and capability
  evidence. Its receipt identifies operational state serialization and zero model generations.

These cases verify specific live request paths. The sealed binder assessment above
still governs transfer claims. A compound continuity question on the previous signed
build recorded finalization progress and never sealed a response after a lease renewal
timed out. The fix requires explicit ownership loss before the heartbeat stops retrying.
The journal regression tests exercise recovery and actual fencing separately. On the new
signed build, the same compound question (`60b70e1cf34a47478c1594cade477a37`) completed and
sealed a full cognitive-engine reply after 226.62 seconds. It outlasted the probe client's
56-second HTTP wait while retaining its delivery lease. The runtime receipt reports one
foreground generation and 1,992 generated tokens. End-to-end latency remains open.

### Signed desktop checks after conditional reduction, 9 December 2026

The signed runtime loaded source revision `e7dfbe3b355e7133a5d35fc4410f6a18068036c5`.
Two new owner chat requests completed in isolated sessions and their replies
were present in the durable delivery journal.

- `b560340bffb04b3e91eac943b39b697e` proved value `1` and maximizing action
  `x = 1` for
  `max x in [-1, 1] min y in [0, 499]: y*y - 2*y*(200+8*x) + (200+8*x)*(200+8*x) + x`.
  The native Floor receipt recorded a fresh proof and 1,483 work units.
  The request took 1.84 seconds end to end, with zero model generations.
- `d72f755ecfc34304863f11d155a64011` returned two local entries for
  “From your local library, give me 2 entries on erratic boulders.”
  The bound inquiry supplied the observed library results in 1.89 seconds
  end to end, with zero model generations.

The binder change for parameters in separate sentences was pushed after
these desktop checks. Its application to unseen requests remains open.

### Sealed ten-family owner-ingress assessment, 10 December 2026

The [input suite](../tests/fixtures/binder_ingress_estuary_seal_20261210.json)
was sealed at `0c04cbfe8fc01a846ff3e6e6c5d50f07e5aadf7a` before its first run.
It pinned runtime `0c33fcf7548c872c036ddb44e7a2ddb928d9016f` and the parser assets.
The input SHA-256 is `1a42ddd9e8c2f054aa3209e81af50629ddd1b5056f535dae5e13c0dca589ee8d`.
Every case entered the owner `/api/chat` route with external effects intercepted.

The [first-run receipt](evidence/F25_BINDER_ESTUARY_SEALED_2026-12-10.json)
records 20 exact, 11 incomplete, and one wrong handoff among fully specified
requests. Nine intentionally incomplete requests produced the expected typed
gaps. One draft asked for a subject in addition to the missing body, despite
the draft operation accepting an omitted subject. One question about response
headers fell through to a supporting GET. The run recorded zero blocked network
attempts and zero missing generation receipts. The preregistered gate remains open.

### Workshop owner-ingress assessment, 10 December 2026

The [workshop suite](../tests/fixtures/binder_ingress_workshop_seal_20261210.json)
was committed at `9885806d8ee09ffa312e3e2ba204b9c374f4f729` and pushed before
its first run. It pinned `e6ad1cf9f1ec1446a0380d3bd6f619b7072bacd7` and the
parser assets. The input SHA-256 is
`fbc2816db4c383dc8b76ec9ae7397cd0d6f9ff7597b05a438e0fd6a23c8ec468`.
The implementation session authored the suite after freezing the code and
validated the expected types before running. Every case went through the same
isolated owner route with external effects intercepted.

The [first-run receipt](evidence/F25_BINDER_WORKSHOP_SEALED_2026-12-10.json)
has SHA-256 `673a19f88bb0815823d6bae892c2856b85896e583256abefb900c9fe326215ae`.
Of the fully specified requests, it records 20 exact, 15 incomplete, and one
wrong handoff. Eight of ten intentionally incomplete requests produced their
typed gaps. There were zero blocked network attempts and zero missing
generation receipts. The wrong handoff was a supporting GET after the header
question failed to bind. Unresolved overlaps included package installation,
source ownership, property settings, and fractional durations. The earlier
estuary cases all met their expectations on this revision after repairs.
Those inspected cases measure regression coverage. The workshop gate remains open.

### Archive owner-ingress assessment, 11 December 2026

The [archive suite](../tests/fixtures/binder_ingress_archive_seal_20261211.json)
was committed at `82eb3a600140cfef2aa07ce1099ae72b26b301bd` before its first
run. It pinned `8a53ec35be0dfa5a8deabe302af8f8f5774739ea` and the parser assets.
The input SHA-256 is `ce4f2bde6dda2e956b8fe7ddd021ae4de5b3e4203ddecfdf5d72776324bb2c94`.
The implementation session authored the new requests after freezing the
runtime source. Every request ran through the same isolated owner route
with external effects intercepted.

The [first-run receipt](evidence/F25_BINDER_ARCHIVE_SEALED_2026-12-11.json)
has SHA-256 `e13c6d53a0b52937a61f63882ddcd9c2a19b58166e61d66091bf6f91422b8879`.
It records 28 exact handoffs and four incomplete among fully specified
requests, nine correct typed gaps and one missed gap, zero wrong handoffs,
zero blocked network attempts, and zero missing generation receipts.
The exactness requirement passed. The required typed-gap check did not,
so the sealed gate stays open. The misses involve capability ownership,
scoped command wording, and a duration phrase whose unit was attached to
the role noun instead of the magnitude.

### Register owner-ingress assessment, 11 December 2026

The [register suite](../tests/fixtures/binder_ingress_register_seal_20261211.json)
was pushed at `388ea0298bb914fc0f3f11b890ae54c0930f19fa` before its first run.
It pinned runtime `74e37b8392912317c83c886f1a2e48dca8486a9a` and the parser
assets. The suite SHA-256 is
`643a1cc0ecec695730148e769e597fdbad6196a31b0088362cba1604f47a0980`.
The implementation session wrote the requests after freezing the runtime.
Every case entered the same owner HTTP route with external effects intercepted.

The [first-run receipt](evidence/F25_BINDER_REGISTER_SEALED_2026-12-11.json)
has SHA-256 `573a44da7b5fc282a8a59739dd260b3258a0901e5cec0502f97f0719adf764fe`.
The gate failed. Fully specified requests produced 27 exact handoffs, 10
incomplete and three graded wrong. Seven of ten intentionally open requests
produced the expected typed gaps. The three wrong grades arose from requesting
the same address with two punctuation boundaries, sending a private inbox
query to the web fallback, and returning the installed package name `Jinja2`
where the fixture expected `jinja2`. The receipt retains the literal argument
comparison. It recorded zero blocked network attempts and zero missing
generation receipts.

The signed desktop subsequently verified source revision
`388ea0298bb914fc0f3f11b890ae54c0930f19fa`. In its native chat,
`b6a737b2525443ffa42dbf4355e3a129` reported the exact Floor maximum of 36
at `x = 6`. Turn `d1cc92a27731493f94ab226f2883b5d8` returned two local
library entries for glacial moraines. Both responses displayed in the chat
and the durable delivery journal recorded them as complete with proved
response authority. An incomplete test input for a local-library delivery
went to web search before it was cancelled. The source-ownership regression
covers that path.

### Folio owner-ingress assessment, 11 December 2026

The [folio suite](../tests/fixtures/binder_ingress_folio_seal_20261211.json)
was pushed at `c357ebca7a1e644c505397e7cbbe64750e224d3f` before its first run.
It pinned runtime `9ed61eb0ec0f8ebe58596c63f9bfbe5435ab153e` and the parser
assets. Its SHA-256 is
`89799901831c0031a5219cba20a520cb30d2af37a06eb29a565bf58c6158d6f0`.
The implementation session authored the requests against frozen source.
Every case ran through owner HTTP ingress with external effects intercepted.

The [first-run receipt](evidence/F25_BINDER_FOLIO_SEALED_2026-12-11.json)
has SHA-256 `c116a2f3f35ccb8fdcaf36c48248ef8563486a8b2a37a55d8d00fe03941bc616`.
There were 30 exact handoffs, eight incomplete, and two wrong among fully
specified cases. Eight of ten incomplete requests returned the expected
typed gap. The wrong handoffs were a managed Python installation sent to
the terminal and a web search that used the whole request as its topic.
There were zero blocked network attempts and zero missing generation
receipts. The sealed gate remains open.

On the same revision, the inspected original suite returned 41 exact
handoffs and 11 typed openings after any supplied continuation. The inspected
register suite returned 40 exact handoffs and 10 typed openings. The
inspected archive suite returned 32 exact handoffs and 10 typed openings.
The first-run receipts for those suites remain the prospective records.

### Quayside owner-ingress assessment, 11 December 2026

The [quayside suite](../tests/fixtures/binder_ingress_quayside_seal_20261211.json)
was committed and pushed at `6cdde8698a71c72f9c0f81c222aee6fc28b493d9` before
its first run. It pinned `998e3b79c8febaaa5759bd21ac8458928212f987` and the
parser assets. The suite SHA-256 is
`9c5ecfb103c67cf05c8c68fb4cf6bef8a6c6d2e86ec748b83e7d5ad4e8803448`.
The [first-run receipt](evidence/F25_BINDER_QUAYSIDE_SEALED_2026-12-11.json)
has SHA-256 `4b3ee690bffa87dab218a8bf4fd737ac7f2755cda2218c28d2a9f776f2b78782`.

Of 40 fully specified requests, 38 bound exactly and two stayed open. The
runtime preserved nine of ten expected typed gaps. No request went to the
wrong capability or attempted external I/O. Every exact handoff and typed
opening had a zero-generation receipt. The required typed-gap check failed.

A file interval with `from` did not bind its source. The requested Python
package was absent from the local distribution inventory. The demonstration
that names a specific collection did not bind its missing topic as a typed
gap because the parser treated the demonstrative as a complement marker.

### Fieldbook owner-ingress assessment, 11 December 2026

The [fieldbook suite](../tests/fixtures/binder_ingress_fieldbook_seal_20261211.json)
was pushed at `12afb68fbff9c4261b806ba57fb27475e12afe7c` before the first run.
It pinned runtime `754f6dd77e713ceb083375e8722b2614deda547f` and the parser
assets. The suite SHA-256 is
`07a63da21eea3ad79f8f76b30da109088d17ab84709b0a6d5736c07496d72e24`.
The [first-run receipt](evidence/F25_BINDER_FIELDBOOK_SEALED_2026-12-11.json)
has SHA-256 `fcff3e17dd98b367cdbe6f4553ed3e3053175b1f39146c69c0b44d9129f01ebf`.

Thirty of 32 fully specified requests bound exactly. Seven of ten
intentionally incomplete requests retained the expected typed gap.
There were zero wrong handoffs, zero blocked network attempts, and zero
missing generation receipts. The required typed-gap check failed. The misses
involved a caller-benefit adjunct, a courtesy interjection, and topic and
operation qualifiers whose grammatical attachment varied. A regression replay
after repairing those constructions met every expectation on the same suite.

The signed desktop booted at `12afb68fbff9c4261b806ba57fb27475e12afe7c`.
The previous local-library reply was still visible after startup. Native
turn `621fbaafc40e4658a7ed69fd02f95cb0` returned exactly lines two and three
of a four-line file. The durable response recorded complete, authoritative
delivery without generation. Turn outcome separately marked the read
unconfirmed. Incomplete local inquiry `e763be759ef446bb8125af36a600df57`
asked for its missing topic and preserved local source custody. Its notice
offered no bound reply action, so a subsequent bare topic entered the
ordinary conversation path and the test turn was cancelled.

### Observatory owner-ingress assessment, 11 December 2026

The [observatory suite](../tests/fixtures/binder_ingress_observatory_seal_20261211.json)
was committed and pushed at `3f8daddb03816fe542e918cce001111187461008` before
its first execution. It pinned runtime `ed72640cf740b328642b8f7342928bef48d6784b`
and the parser assets. The suite SHA-256 is
`a5384f64985b4564c1b641bbd7f878401672ded6d123331937f46ff18a8a3ead`.
The [first-run receipt](evidence/F25_BINDER_OBSERVATORY_SEALED_2026-12-11.json)
has SHA-256 `9c12ca19bc5b07b91c5d44c8e16874d38ef2d98f5df9a8142d4ff35a6191167c`.

All 30 fully specified requests bound exactly. All 10 intentionally
incomplete requests preserved the expected typed gap. There were zero wrong
handoffs, attempted network calls, or missing zero-generation receipts.
Every request entered the same owner `/api/chat` handler across ten
capability families. The harness intercepted external effects. The
implementation session authored the fixture before its first execution.
The ten-family gate passed. Earlier assessed suites keep their first-run
verdicts.

The [comparison receipt](evidence/F25_BINDER_OBSERVATORY_BASELINE_2026-12-11.json)
replayed the same suite through the older signed runtime's owner ingress at
`388ea0298bb914fc0f3f11b890ae54c0930f19fa`. It bound 14 of 30 specified requests
exactly, left 14 short, and attempted two wrong handoffs. Six of ten open
requests kept the expected gap. The two wrong handoffs selected the generic
terminal for a managed package operation and web search for a private inbox.
The harness intercepted both. The comparison receipt SHA-256 is
`78ad80a37ff7b4e616164e807b66f2c6e923b40c1cf0e1889f3b3a52ec9f13e4`.

The signed macOS app loaded `ed72640cf740b328642b8f7342928bef48d6784b` and
passed strict code signature verification. Two native chat probes checked its
deployed path on December 11. An incomplete local-library request showed its
missing topic and an **Answer question** control (`fb12dbc3b471`), then carried
the recorded source into the linked reply (`160ec5f10026`, 1.15 s). The reply
displayed five entries from the local corpus. A separate file read showed
exactly the requested two lines (`8ebd88035a33`, 0.39 s). Both completed
receipts prove semantic completion and response authority with zero model
generation. The health endpoint reported ready without integrity blockers
after those probes. These two native probes cover local reading and linked
clarification. The owner-ingress replay supplies the ten-family evidence.

### Outside-author Gemini owner-ingress assessment, 11 December 2026

The [outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_20261211.json)
was committed and pushed at `bd5d97d6b9976caf4b270adec82e090f3c91c999` before
its first execution. It pinned the exact Observatory runtime
`ed72640cf740b328642b8f7342928bef48d6784b` and the installed parser assets.
The suite SHA-256 is
`de934e86f6191f39b9e61ad7da02cfaebfca4e248e70e4b86ba7ea002c4fe724`.
Gemini (Antigravity) authored the 40 requests (30 fully specified and 10
intentionally open across all ten capability families) after reading only the
replay harness, the grader, the ten Pydantic skill input schemas, and the
Observatory metadata header — without reading the binder implementation or
Observatory's request list.

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_2026-12-11.json)
has SHA-256 `cddc65891586d3bc0621d801d50af9a50e534414802a2fc49c57c80fa962bcb7`.
The blind gate failed. Of 30 fully specified requests, 14 bound exactly
(46.7%), 13 stayed short, 1 offered clarification, and 2 were graded wrong.
Of 10 intentionally open requests, 6 returned the expected open gap and 4
stayed short (the suite declared `open` rather than `open_binding`, so the
gate recorded them as untyped expectations). There were zero blocked network
attempts, zero timeouts, and zero missing zero-generation receipts.

The two wrong handoffs exposed two genuine bugs on fresh phrasing:
1. `"Check my unread emails and show the latest 5"` routed a private inbox
   query to `web_search` (`query="Check my unread emails"`, `num_results=5`,
   `force_refresh=True`), which the harness intercepted.
2. `"Copy /tmp/harbor/notes.md into /tmp/harbor/backup/notes.md"` bound
   `destination_mode="directory"` because of `"into"`, despite the explicit
   `.md` file target.

By capability family on specified requests: `http` (3/3) and `notify` (3/3)
transferred cleanly; `terminal` (2/3) and `image` (2/3) mostly transferred;
`file`, `search`, `library`, and `speak` each bound 1/3; `package` (0/3) and
`email` (0/3) bound none. The Observatory gate verdict remains its own
prospective record, while this independent outside-author run keeps
outside-author transfer open.

### Owner chat explanation of its reply procedure (2026-12-11)

On signed app revision `ed72640cf740b328642b8f7342928bef48d6784b`, the
question “When you understand a request, what does your code do before you
answer?” completed as turn `c71fe69937d1438ca837a962ba61ee1a`. It took 73
seconds and described shell commands it was going to run. The delivery record
contained no tool execution.

The owned self-evidence reader now binds the temporal clauses to the roles of
a chat turn. The owner ingress regression sends that exact prompt through
`api_chat` and requires a committed answer with no generation or general
preflight. Distinct speakers, unrelated requests, historical questions, and
conditions remain outside this reading. This proves the owner route in
isolation. Signed-app adoption requires its own verification.

### Receiving owner-ingress seal (2026-12-11)

The [suite](../tests/fixtures/binder_ingress_receiving_seal_20261211.json)
was authored in the implementation session after freezing its input cases,
and committed and pushed at `9fe382b1d` before any replay. It measures
fresh phrasings across the ten registered capability families. The tested
runtime was `08fbc5e3af8b09631e547b803a78bb2bb3ae257c`. The suite SHA-256
is `c533aa7d07b09fe5e480b62b9fa22c038829b50e694cbdf8bde04971670bc720`.

The [first-run receipt](evidence/F25_BINDER_RECEIVING_2026-12-11.json)
has SHA-256 `a27bd1059b9a426e0f89deeadd56773b8de2ada5793fd8c92be026b68d8b3653`.
The sealed gate failed. The fully specified cases yielded 18 exact, 10
short, and 2 wrong. The deliberately open cases yielded 5 expected
clarifications, 4 short, and 1 wrong operation label. The harness
intercepted both wrong handoffs. An owned mailbox request reached the
public search boundary, and a public inquiry handed its full instruction
to search instead of its topic. No network use or generation was observed.

The unchanged Gemini suite was also replayed on this runtime as an
inspected regression. Its [receipt](evidence/F25_BINDER_GEMINI_REGRESSION_2026-12-11.json)
has SHA-256 `d2e53663984620ef1152883f52fac0c84270dbe96ee6943919697f9dd0e2dc38`.
The original wrong dispatches are corrected. A protocol-only HTTP request
now asks which read method and URL to use. The original gold expects only
the URL. The private inbox request preserves the search term and month and
asks for the year. The original gold expects the entire phrase as undated
search text. These differences are preserved in the receipt. The inspected
unified regression gate passed through the same owner route.

### Owner chat acknowledgement and Work launch recovery (2026-12-11)

Work tied to an owner chat records the delivery identity, turn generation,
and a digest of the request and its bound steps before acknowledging that
it queued. The acknowledgement reports admission. The Work result still
comes from the carrier and its checks. The terminal chat journal seals the
acknowledgement before releasing the launch, so a lost response socket
cannot strand accepted work. If the process ends in that gap, startup
matches the saved admission to the journal before starting the request.

The owner `/api/chat` regression uses the real delivery journal and Work
ledger with a controlled carrier. It starts one task without a browser
delivery callback or language generation and replays the same turn without
starting another. The restart regression reopens both stores and recovers
the sealed admission. Missing seals, another request's marker, stale
generations, changed inputs, and a user hold leave work unstarted.

### Work evidence and transcript continuity (2026-12-11)

Owner chat now reads an addressed project record before the model's request
reader. The response retains the Work identifier in the delivered exchange.
The owner-ingress test blocks model entry and recovers the saved design
description without resuming the project.

Chromium and WebKit kept both messages of each of 100 exchanges visible
while background remarks arrived. When a new exchange crossed that limit,
the oldest pair left together. The bootstrap regression also verifies that
a pending older in-memory turn does not displace a newer saved exchange
when both stores contribute to the visible window.

### Work outcomes after a held step (2026-12-11)

Work records the exact confirmation card on the step that asked for it.
A checked effect releases that step's ready dependents. A result requiring
manual reconciliation stays unresolved and does not unlock any dependent.
The carrier uses the original saved steps for the continuation. A checked
step's output reaches the matching owner Work exchange as literal text.
Open steps and a conversation about different work receive no such content.
Cancellation during preparation also records an interruption before a
carrier runs, so the ledger does not retain a phantom running attempt.

The chat renderer no longer registers commitments from reply prose. The
native owner acknowledgement and checked Work ledger are the records of
what was accepted and what happened. This removes a source of obligations
that could expire in the commitment ledger even though no carrier ever
owned them.

### Delayed Work results in their original exchange (2026-12-11)

The accepted owner turn now retains its exact transcript exchange on the
Work record. Publication still requires that exchange to be the current
subject. A result can be saved under the original acknowledgement after
the chat moves on or after a restart. The transcript checks the owner,
session, exchange, and Work identity before appending it. The same saved
attempt restores the same notice once, with no effect on subsequent dialogue.

The shared-activity handler uses the conversation that opened the activity
when it reads or updates the shared screen. Two conversations with the same
person keep their readings separate. When the desk moves to another
conversation, a remark for the old activity cannot read the new one.
Tests exercise the screen handoff, speech history, and the return to the
conversation that opened the activity.

### Loom owner-ingress assessment, 11 December 2026

The [fixture](../tests/fixtures/binder_ingress_loom_seal_20261211.json) was
sealed and pushed at `393ad4cf016a6cecab0d5f24e435b05e040ee998` before replay.
Its SHA-256 is `1b5d0d25091688f2bf944074bd1397c598f558466e5029537d956dbb2f5852e5`.
It pins runtime `9717323c1492c4a4cce235a4f8e5e9f8457e2996` and the parser
assets. The implementation session authored the requests.

The [first-run receipt](evidence/F25_BINDER_LOOM_SEALED_2026-12-11.json) has
SHA-256 `1ae50bbe4807ce31ced39f761ebb8164b94de252422d9c8c7d3d13d19bfcccce`.
The gate failed. Of 33 specified stages, 25 bound exactly, seven stayed
short, and one linked answer could not be reached. Nine of ten incomplete
requests opened as expected. There were no wrong handoffs, attempted network
calls, or missing zero-generation receipts on credited turns.

Linked HTTP and local collection answers resumed the recorded operation
through owner chat. The file operation asked for its missing path, but the
reply had no linked action. The file, package, inquiry and delivery misses
remain in the receipt. The original 52-case unified regression completed on
the binder repair. The earlier Receiving fixture still grades an observed
copy endpoint and the canonical image operation against different expected
values. Those grades are retained.

### Functional self-access

The [research and acceptance criteria](F25_FUNCTIONAL_SELF_ACCESS.md) cover
pre-verbal access to current self-state, its verified effect on native
decisions and learning, and evidence of recurrence and restoration. They
also describe the separate, theory-dependent evidence needed to address
subjective experience.


### Greenhouse owner-ingress assessment, 11 December 2026

The [fixture](../tests/fixtures/binder_ingress_greenhouse_seal_20261211.json)
was pushed at `c99370aa9ef09be132087f5eaeb3f0987fa94238` before the first replay.
Its SHA-256 is `4d2cc6955eddfcb8af6708c380c2842bbbd42cfbfd870fbd36028445b3d77b64`. It pins
`3e70de545892cdc4f18663cc48c3e8f3ef114401` and the installed parser assets.
The implementation session authored the requests. The run used the same
owner chat ingress for every case and intercepted external effects.

The [first-run receipt](evidence/F25_BINDER_GREENHOUSE_SEALED_2026-12-11.json)
has SHA-256 `2024d45d7e90888bf287eb986280408ad76cc0296ae12ef26ee6e8466c14c25d`.
The gate failed. The receipt preserves every stage, including the image
clarification graded wrong because the fixture expected `create` and the
runtime recorded its canonical operation `draw`. It asked for the missing
prompt and dispatched nothing. The file deletion clarification accepted its
linked path. Several fresh formulations remained open or fell through
without binding, including ordered file constraints, terminal settings,
source qualifiers, and notification fields.

### Tidelab owner-ingress assessment, 11 December 2026

The implementation session sealed the [fixture](../tests/fixtures/binder_ingress_tidelab_seal_20261211.json)
at `9f5b4eb226e3c005662cf82e51c788582192c8b2` before running it against `9867e44cd0f90135104548f2b8ae8949ce546c90`.
The suite SHA-256 is `51cffb97ffa3e5c04186433755a212a48cc6ba017292f276999538f96cb9a8ec`. Every stage used the same isolated owner chat ingress.

The [first-run receipt](evidence/F25_BINDER_TIDELAB_SEALED_2026-12-11.json)
has SHA-256 `aa1148432324d29d58a0d5647be71b7e028df0bc214e0fa73e5e81bdb938f4a5`.
The run had 28 exact and 4 short specified stages.
It preserved 9 typed gaps and missed 1 typed gap.
It made 0 wrong handoffs, 0 network attempts, and reached every linked stage.
The gate failed because the modal request to look something up on the web identified its source
without returning the missing query as a typed gap.

### Vellum owner-ingress assessment, 11 December 2026

The implementation session pushed the [fixture](../tests/fixtures/binder_ingress_vellum_seal_20261211.json)
at `bf13e55e0e45f44dc17dc8eed6b9a6866d4ea2fb` before its first run. Its SHA-256 is
`b2a72950ef9036c58c4d2a1acf2166bd4b65d585630a80fda350f585ecbb94de`. Every case
used isolated owner chat ingress at `c72f3d07b06b703309652e6309cbbd610658293f`.

The unedited [first-run receipt](evidence/F25_BINDER_VELLUM_SEALED_2026-12-11.json)
has SHA-256 `038d5d2d3cf3051b947a77a64092653c9df12d06599fa3d997e11ef5410a2550`.
Of 43 specified stages, 39 were exact, three were short, and one was graded
wrong. All ten intentionally incomplete stages retained the expected typed
gaps. All linked stages ran. The gate failed because the fixture expected
`oil painting` and the runtime emitted the declared identifier `oil_painting`.
The three short stages exposed an explicit source-retention exclusion,
a command operand parsed as a verb, and an allocated duration in words.
The replay recorded zero blocked network attempts and zero missing
generation receipts.

### Breakwater owner-ingress assessment, 11 December 2026

The implementation session sealed the [fixture](../tests/fixtures/binder_ingress_breakwater_seal_20261211.json)
at `ce5e0304df67a630b6d542321b4813dbe3b65816` before its first run. The
suite SHA-256 is `5dcf5f14bdb2b5e2f24e9d58b2a3659a5aa21b2dc5aabb64298cd85cca01ed7d`.
Every request used isolated owner chat ingress at
`790d2b9477ec6609d04dd1527d3b9456c523977d`.

The [first-run receipt](evidence/F25_BINDER_BREAKWATER_SEALED_2026-12-11.json)
has SHA-256 `dd8ddee0d248ba355132f528a4d687d90e80b73158a437c5bec10d96b07fbf6e`.
Of 32 specified stages, 28 bound exactly, two were short, and two linked
answers were not reached. Eight of ten typed gaps were preserved. No wrong
handoff, blocked network attempt, or missing generation receipt was recorded.
The complete threshold was met and the overall gate failed. The four misses
were a file deletion lacking its path, a nominal HTTP action with an
explicit exclusion, a named local collection lacking its query, and an inbox
request phrased without identifying the message channel.

### Lichen owner-ingress assessment, 11 December 2026

The implementation session sealed the [fixture](../tests/fixtures/binder_ingress_lichen_seal_20261211.json)
at `46892ab268deac270857dc038a4f0b247151165b` before running it against
`50f70bb1145c485af643a75731262258e0286ae2`. The suite SHA-256 is
`41badc00a7c05d83385ed901d174247eb6b716951a0108a5ae3767600347b4fb`.

The [first-run receipt](evidence/F25_BINDER_LICHEN_SEALED_2026-12-11.json)
has SHA-256 `1f34ff89420edf1020d369fd90d10cb900c2b9e7346646b478a23e19c41a4043`.
Of 32 fully specified stages, 29 bound exactly and three stayed short.
Nine of ten intentionally incomplete requests retained their typed gap.
Both linked answers reached the executor. No wrong handoff, blocked
network attempt, or missing generation receipt was recorded. The gate
failed on the missing audience gap for reading a quote aloud. The other
misses involved a named record in an append request and two HTTP clauses.

### Passing Quartz owner-ingress assessment, 11 December 2026

The implementation session pushed the [fixture](../tests/fixtures/binder_ingress_quartz_seal_20261211.json)
at `7250ceaa314a815f1ddda606712f8b2e66430311` before executing any
case. The suite SHA-256 is `67086866b4176f97e9348f9d217df26d04efdada0d98a0ffb9f5294b204ac8de`.
The pinned runtime was `0a53575c040ffb5cea4af5eeb31255e6d3a7a479`.
Sealed ingress replay used the same owner chat route for all 40 requests
and both linked answers. The [first-run receipt](evidence/F25_BINDER_QUARTZ_SEALED_2026-12-11.json)
has SHA-256 `77f32bd5ad2c124a5f3c5be46a66cf7f90321947e9f36c7a331a96f4d340c193`.

The gate passed. Of 32 specified stages, 31 were exact and one stayed
short (96.875%). All ten incomplete requests held their expected typed
gap and both linked answers settled. There were zero wrong handoffs,
blocked network attempts, and missing generation receipts. An HTTP HEAD
request with an explicit POST exclusion inside a courtesy question
stayed short. The fixture was independently sealed from execution and
authored in the implementation session.

The [signed desktop receipt](evidence/F25_BINDER_SIGNED_INGRESS_2026-12-11.json)
from the installed `50f70bb1145c485af643a75731262258e0286ae2` bundle
records a typed web-query clarification, an exact two-line local file
read and an idempotent replay of that read. Both distinct turns
completed with one attempt and recorded zero generation. Full
conversation readiness later cleared after the foreground dependency
warmup completed. The sealed assessment and signed checks exercised
different revisions, with the live check covering the native file and
inquiry ingress shared by both.

The repaired ingress at `8d22da0d0a90355bf8c66d03f815bd259a7883b8`
bound all 32 specified stages and preserved all ten typed gaps on the
unchanged Quartz fixture. The
[regression receipt](evidence/F25_BINDER_QUARTZ_REGRESSION_2026-12-11.json)
has SHA-256 `5cddc34f85c0e27e8a122b486a56db563837325f2de073ca24d99950cb94aac2`.
It records zero wrong dispatches, zero blocked network attempts, and
both linked answers. The first-run receipt remains the basis for the
prospective result.

The signed desktop also answered “When you understand a request, what
does your code do before you answer?” from its operational record.
Turn `0fee6ec2426246cc98e7e2d0dd5c5195` returned
`operational_identity_observed` and recorded zero generation. The reply
described input binding, permission checks, conversation scope, and
execution receipts. The installed process reached healthy conversation
and proof readiness after startup.

The [original 52-case unified regression](evidence/F25_BINDER_ORIGINAL_UNIFIED_REGRESSION_2026-12-11.json)
also passed at `4ea741e99`. It returned exact handoffs for 41 specified
cases and preserved 11 intentionally open cases. Every case went through
the same owner HTTP ingress. The receipt SHA-256 is
`deecb5d5c1e3331c86a66273797d1e5408dcd658c34074e0ab69e3a1a5b6418b`.

### Complete Meridian owner-ingress assessment, 11 December 2026

The implementation session sealed the
[Meridian fixture](../tests/fixtures/binder_ingress_meridian_seal_20261211.json)
at `616f0fa1485b2c5bfb23a89ed218631c7576786c` before any execution.
The suite SHA-256 is
`6278f28422f649b863480ec867bdd8866f4aaf025014921aa37cf984863f46b7`.
The pinned runtime was `6fc6822600dcf9dad816bb6be166d24500eb815e`.
The strict gate required 100% exact handoffs, every typed clarification
and zero wrong dispatches through one isolated owner chat ingress.

The [first-run receipt](evidence/F25_BINDER_MERIDIAN_SEALED_2026-12-11.json)
has SHA-256 `1b710be1c2c055bfa4db1027ac9aa76a3bd83eedf79d7e717f9d6617f868578b`.
All 32 specified stages bound exactly, including both linked answers.
All ten intentionally incomplete requests opened with the declared typed
gaps. There were zero wrong handoffs, blocked network attempts, and
missing zero-generation receipts. The test intercepted real effects.
The suite includes new instances across ten capability families and some
previously tested clarification forms. This run closes that gate on
Meridian. The independent outside-author result remains separately recorded.

### Second outside-author Gemini owner-ingress assessment (v2), 11 December 2026

The [second outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v2_20261211.json)
was committed and pushed at `c580d4af61d8b0788beae05aeb0d888175af823d` before
its first execution, pinning runtime `2d7ad6c83987629452c89979a670a43a95565780`
(identical binder code to Meridian's `6fc682260`) and the installed parser
assets. The suite SHA-256 is
`eee5ff83c2dce93911ef29564db15a4b9cfd1ffdac9cbcc1ba4ee551cf757bf5`.
Gemini (Antigravity) authored 40 fresh requests across all ten capability
families matching Meridian's structure: 30 specified requests, 10 intentionally
open requests with typed `open_binding` contracts, and 2 linked clarification
continuations (32 specified stages, 10 open stages), without reading the binder
implementation or Meridian's prompts.

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V2_2026-12-11.json)
has SHA-256 `c94029d87d8837c1a787a78690514f2cf18b87219f4c6504c677a957cc5cd7bd`.
The strict 100% blind gate failed. Of 32 specified stages, 21 bound exactly
(65.625%), 9 stayed short, 1 linked continuation was not reached (because its
open file-deletion prompt fell through), and 1 was graded wrong. Of 10
intentionally open stages, 8 returned the declared typed gap and 2 stayed
short. There were zero blocked network attempts, zero timeouts, and zero
missing zero-generation receipts.

The single graded `wrong` case (`"Search my inbox for timber quotes"`)
dispatched the correct capability and arguments
(`email_adapter(mode="search", query="timber quotes", search_field="TEXT")`)
with no web-search leak; it failed only because the suite did not declare the
optional `search_field="TEXT"` output. Effectively, the run had zero real
misroutes (22/32 semantically exact, 8/10 typed open gaps preserved) — a sharp
jump from the morning outside-author run (14/30 exact, 2 real wrong), while
exposing 11 real phrasing-transfer gaps across `image` (0/3 specified),
`search` (1/3), `library` (1/3 specified, 1/1 linked continuation), `package`
(2/3), `terminal` (2/3), and open `file`/`http` gaps. Earlier inspected
regression on the morning Gemini v1 suite also jumped to 28/30 exact and 9/10
open with zero web-search leaks. Outside-author blind transfer remains open.

### Outside-author regression after structural binding repairs, 11 December 2026

Revision `c0200337cf3c3de64f231674904da1ba60b5ad56` reread the inspected
Gemini v2 fixture through the same owner ingress. The fixture and its first-run
receipt retain their original grades. The
[regression receipt](evidence/F25_BINDER_GEMINI_V2_GRAMMAR_REGRESSION_2026-12-11.json)
has SHA-256 `7d69a0f6cd090b941145a828f6811d9fb2bd51276204118c2d5023d8541663b2`.

The regression returned 29 exact specified stages, one source-scope
clarification, one short depiction request and one grading disagreement on
the explicit inbox search field. All ten typed gaps stayed open as specified,
and both linked replies completed. There were zero blocked network calls
and zero missing zero-generation receipts. Meridian still passed its exact
gate on this revision. A fresh independent seal and signed-desktop adoption
remain open.

### Inspected confirmation replay

The derived [fixture](../tests/fixtures/binder_ingress_gemini_v2_followups_20261211.json)
records the two user choices and the inbox's declared whole-text search field.
SHA-256 `b44ef8f5d355b770800e756aca94c901778aad045aed4bf2abd1b2654e3c929f`.
The final replay was pinned to `d8a3b71150bcb7dfbf43d36094b625765a52d9f6`
and sealed at `1857db80dcad80f761381c54be0c78876cac1999`.
All 32 specified stages reached exact arguments, including two reading
choices that the fixture supplied after clarification. All ten typed gaps
stayed open as specified. The
[receipt](evidence/F25_BINDER_GEMINI_V2_CONFIRMED_REGRESSION_2026-12-11.json)
records zero wrong handoffs, network attempts and missing zero-generation
receipts. SHA-256 `8ae733a87a4df8bc7ced19034d5d3c18de9c1ca89438415d14a940469389bcea`.
This fixture was inspected during implementation. The independent
first-run result retains its original verdict.

### Third outside-author Gemini owner-ingress assessment (v3), 11 December 2026

The [third outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v3_20261211.json)
was committed and pushed at `fe36e59e501da4850001d062f6f74db517e8a59c` before
its first execution, pinning runtime `5a1e403c6a24b591384dac57123b1c834c4ba06d`
and the installed parser assets. The suite SHA-256 is
`7bb4b0a0c891e7b1c661ef182a8e0febcc85817cf55610dc7c539ee361cb3f94`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families matching Meridian's structure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages and 10 open stages), without reading the
new binder implementation diffs (`c0200337c`, `d8a3b7115`).

The [first-run receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V3_2026-12-11.json)
has SHA-256 `8151343d84d4689a2818947e9accbe6d1b024f414d24b73884e83026c6774627`.
The strict 100% blind gate failed. Of 32 specified stages, 26 bound exactly
(81.25%), 4 stayed short, 1 offered a safe source/topic clarification (`#15`),
and 1 was graded wrong on an undeclared optional field (`#03`: `"What files are
inside /tmp/atelier/exports?"` bound `entry_kind="file"` alongside the exact
`list` action and path). Both linked clarification continuations passed (2/2).
Of 10 intentionally open stages, 7 matched the declared typed gap, 2 stayed
short (`#08` HTTP HEAD with infinitival purpose clause and `#28` `"Announce ...
out loud to everyone"`), and 1 was graded wrong on operation naming (`#24`:
`"Send me a desktop notification"` opened `notify_user` with `missing=["message"]`
under `operation="send"` where the fixture expected `"show"`). There were zero
real misroutes, zero blocked network attempts, zero timeouts, and zero missing
zero-generation receipts.

Semantically, outside-author transfer climbed sharply again: 27/32 specified
stages exact (84.4%), 8/10 open gaps preserved, 2/2 linked continuations
completed, 1 safe clarification, and clean 100% sweeps on `package` (4/4),
`library` (5/5 stages), `terminal` (4/4), and `notify` (4/4 semantically). The
six remaining real misses (`#01` fronted `From <path>`, `#07` `"Check <url>
using a HEAD request..."`, `#08` HEAD with `"to verify ..."`, `#28` `"Announce"`,
`#29` bare verb `"Email <addr> with the subject ... saying ..."`, `#35` two-word
`"oil painting style"`) trace predominantly to feeding unmasked paths, URLs,
emails, and quoted clauses directly into `en_core_web_lg` before parsing.
Outside-author 100% blind transfer remains open.

The ingress already masks protected literals before dependency analysis. An
inspected replay traced three misses to the structure around those literals.
The binder now retains a fronted source for an interval, reads a direct
recipient and two quoted properties of the same envelope, and binds a
registered multiword option from the modifier constituent of its artifact.
The original sealed receipt remains the first-run record. HTTP instruments,
unresolved endpoints, the speech audience, and the disputed file and
notification expectations still need resolution.

### Native answers across language-lane failure

Each lane failure now looks up complete results using the original request
and its conversation identity. The lane reads partial observations using
the isolated question, while keeping the original message in the transcript.
This lets a checked computation survive a language-lane failure when the
request also introduced its speaker. Partial observations remain in the
runtime notice. Turn and delivery tests exercise both paths with generation
unavailable.

### Objective steps retain their measured disposition

An interrupted pass preserves the previous evidence of stalled work. A
checked step writes its attempt, result and completion together. If the
milestone or its completed inputs change while a pass runs, that result
cannot complete the changed milestone. Restart tests verify the saved
attempt and completion and the rejection of a result for a revised step.
The action carrier now saves its Work record before acting, under an
identity derived from the milestone and its planned inputs. A restart
between the action and the objective write reopens that Work record.
Ordinary chat history turnover preserves its identity and completed result.

### Signed file binding and declared transport instruments

The signed desktop running `ed1039cac` returned lines 8–10 of its README
after a chat request placed the source before the read verb. The displayed
runtime reading included the blank line at its original position. The
governed file operation completed and conversation health returned ready.

An explicit observation instrument can now bind directly to an addressed
operand. Coordinated settings use the declared property's typed reader.
The method, address, and measured allowance keep their own source spans.
Denial, competing acts, alternatives, and unobserved write methods leave
this reading unresolved.
For a named observation that still needs an address, the clarification keeps
the request's stated purpose alongside the missing address. A quoted
announcement addressed to an indefinite audience retains its text and asks
who should hear it.

### Reviewed Gemini v3 follow-up through the same ingress

The [follow-up receipt](evidence/F25_BINDER_GEMINI_V3_INSPECTED_2026-12-11.json)
records runtime `98f82aff2` on the original v3 suite. Its SHA-256 is
`4c6a8506330c3a550faf2648b2f42533a65b3fcac505b4ff7a70afadfb72413e`.
The added readings reached unified owner ingress with generation receipts
present and no blocked network attempts. The strict gate remains open. The
source/topic ambiguity still asks for clarification. The fixture also
disagrees with the keyword-independent typed reading of “files” as a file-only
listing and with the lexical operation name on a pending desktop notification.
This run follows inspection of the fixture. Its sealed first-run receipt is
unchanged.

The [outside audit procedure](F25_BINDER_OUTSIDE_AUDIT.md) pins the runtime
and parser, checks each capability family's coverage, and verifies the
first receipt from a clean checkout. A choice notice receives credit only
when the turn records the same owner, request and choices that the suite
expects. The strict grader checks effect selectors and counts blocked
process attempts as failures.

### Fourth outside-author Gemini strict audit (v4), 11 December 2026

The [fourth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v4_20261211.json)
was committed and pushed at `d51b58713e00e397d04e032685bf3054887119e5` before
its first execution, pinning `e41e71154226978a18ad111ea0d0bdb13fa3e419` (same
audit-ready runtime as `01490a8d3`) and the installed parser assets. The suite
SHA-256 is
`b5082fe1227c0ea42e7a72c92a2771688e7472edb03227ecf37f8bf1ca30b0e4`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), including inverted
competing operands, inline contrastive exclusions, multi-word pre-nominal
styles, and fronted paths, without reading binder diffs `f58a38393` or
`98f82aff2`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V4_2026-12-11.json)
has SHA-256 `75bf005770a82c8390996084efaabd0146097d801e19e1cb2868fc2ee162e9a8`
(exit status `1`). The strict `--audit` gate failed. Of 32 specified stages,
28 bound exactly (87.5%), 3 stayed short, and 1 was graded wrong. All 10
intentionally open stages matched their declared typed gaps (10/10), and both
linked clarification continuations passed (2/2). Seven of ten capability
families (`file`, `package`, `notify`, `speak`, `email`, `terminal`, plus all
10 open gaps) swept 100%. There were zero blocked network attempts, zero
blocked process attempts, zero timeouts, and zero missing zero-generation
receipts.

The 4 misses exposed 3 distinct structural gaps:
1. `#35` (`wrong` — silent parameter swallowing): `"Generate an image of a
   glass greenhouse in winter fog, 512 pixels wide and 768 pixels high"`
   swallowed `, 512 pixels wide and 768 pixels high` into `prompt` and
   dispatched default `1024x1024`, because `en_core_web_md` attached the
   comma to `fog` and `artifact_property_clauses.py:trailing_named_sequence`
   skips any comma whose head is not `root` or `artifact`.
2. `#14` (`short`): `"Find 5 web results on why autumn leaves turn red"` fell
   through solely because spaCy attached `on` to `Find` rather than `results`.
3. `#05` and `#17` (`short`): inline contrastive exclusions (`"Send a GET
   request, not POST, to ..."`, `"Check your local library, not the web, for
   ..."`) attached `not` as a `neg` child of the chosen head and triggered
   blanket denial rejection instead of confirming exclusion of a competing
   option.

Outside-author 100% strict `--audit` pass remains open.


### Post-repair Gemini v4 regression, 11 December 2026

A confirmed artifact setting cannot be absorbed into unquoted content when
its delimiter attaches to the scene noun. Incomplete or incompatible
coordinate clauses block dispatch. The counted-inquiry reader proves the
entire embedded question and its declared result count. A detached denial
can be removed from the affirmative parse only after its alternative has
been resolved against the declared operation domain or a disjoint registered
source. The remaining clause must independently bind the same operation or
source. Argument evidence retains its original offsets.

The [strict post-repair receipt](evidence/F25_BINDER_GEMINI_V4_REVIEWED_2026-12-11.json)
records a complete pass on the unchanged reviewed v4 requests and expectations.
The [audit handoff](F25_BINDER_OUTSIDE_AUDIT.md) pins the repair and the new seal.
The original sealed outside receipt remains the independent first run.

### Foreground action and memory evidence

An explicit foreground capability now keeps its execution status when the
turn also carries a source reading. An unavailable definition or an effect
outside the turn's authority produces a runtime-owned receipt. Discovery
without a proved action can still leave the conversation open.

Vault recall applies exact metadata constraints and the caller's admitted
transcript scope before constructing the ranking pool. An excluded record
neither competes for a result slot nor gains recall credit. The repair
ledger likewise credits a repeated fault only after a measured improvement
for the same observed fault and the same registered repair provider.

### Fifth outside-author Gemini strict audit (v5), 11 December 2026

The [fifth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v5_20261211.json)
was committed and pushed at `d88ce2c33d6afdceee77a6ab3e445976e6b65a50` before
its first execution, pinning `e2d44b07e01c74e8a3272428c4c245e4575d7c99`
(runtime `43265f0e0` / `fa4e87574`) and the installed parser assets. The suite
SHA-256 is
`2ee911f2d53dabbbf68a1905223bc5ab2d3de9b93b6c45b04c58d629d96a6aae`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), testing inline
contrastive exclusions, detached comma dimensions, inverted competing operands,
fronted paths, and multi-word styles without reading binder diff `43265f0e0`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V5_2026-12-11.json)
has SHA-256 `487c097df856acdfb75a12c2264117132767ae5379e9270049a1a74701e31de6`
(exit status `1`). The strict `--audit` gate failed. Of 32 specified stages,
28 bound exactly (87.5%), 3 stayed short, and 1 was graded wrong. All 10
intentionally open stages matched their declared typed gaps (10/10), and both
linked clarification continuations passed (2/2). Six capability families
(`http`, `library`, `notify`, `speak`, `email`, `image`) swept 100%, including
every previously failing v4 class (inline contrastive exclusions `#05` and
`#17`, and detached comma dimensions `#35`). There were zero blocked network
attempts, zero blocked process attempts, zero timeouts, and zero missing
zero-generation receipts.

Of the 4 misses, 2 were fixture/contract mismatches rather than binder bugs:
`#38` (``Execute `wc -l *.csv` ...``) was an intentional security refusal by
`sovereign_terminal.py:111` rejecting shell globbing (`*.csv`), and `#02`
(`"Into /tmp/conservatory/snapshots, copy /tmp/conservatory/plan.md"`) emitted
`destination_mode="endpoint"`, which is the intentional `file_operation.py:302`
contract for `copy` with `into` and no trailing `/` (deferring file-vs-folder
resolution to filesystem observation at execution time). Effectively, there
were **zero real wrong dispatches** and **only 2 real binder transfer bugs**
out of 42 stages (40/42 = 95.2% semantically right):
1. `#11` (`short`): `"Please install the sympy Python package"` missed `sympy`
   (even though `sympy 1.14.0` is installed) because `en_core_web_md` chained
   `sympy -> compound(Python) -> compound(package)` instead of attaching
   `sympy` directly to `package`.
2. `#14` (`short`): `"Find 6 web results on why bioluminescent plankton glow
   at night"` fell through because `en_core_web_md` attached `on` to `Find`
   and tagged `glow` as `NOUN (pcomp of on)`.

Outside-author 100% strict `--audit` pass remains open.

### Signed desktop check after the v5 repairs, 11 December 2026

The native Aura app loaded verified source revision
`4dff13bceb2a0b9542095a474802c6f44d19bd2e`. It returned two web entries for the
counted plankton question through `bound_inquiry_observed` in 10.261 seconds,
including 0.21 seconds for binding and 9.66 seconds for source acquisition.
The delivered turn receipt `cba186edbce146219a08425cd0385e78` recorded zero
model generation. Both entries came from one publisher. This verifies the
bound count and result delivery for an ordinary search.

On the previous signed build, a typed library-only request with a web
exclusion completed through `bound_inquiry_observed` in 0.574 seconds.
An earlier attempt entered Work. The exact arithmetic probe returned 4074
in 2.730 seconds. The delivered receipts
`18e8e97162fd4cb897be98790e9fd2e5` and `00dd538ea959416b99590378b78c7dfe`
recorded zero model generation.

The first boot recorded an AtomSpace lock hold from belief replay, which
tainted the runtime. On the repaired signed boot, the belief system came
online, chat reached ready, and the integrity check stayed healthy through
the search. No startup AtomSpace lock violation recurred during that
observation window. Separately, a source index removed the full graph scan
from first-time observation revision. With 20,000 unrelated attributed
atoms and 600 replacements, the matched local check took 0.291 seconds
before and 0.004 seconds after, with identical retracted and replacement
truth values. That index was tested offline.

### Sixth outside-author Gemini strict audit (v6), 11 December 2026

The [sixth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v6_20261211.json)
was committed and pushed at `94f5ad9a31772069e510e75475365589362472c8` before
its first execution, pinning `9217ae6dc7ca5f424151eda541e56979823fa393`
(runtime `54294fba3` / `e587fe677`) and the installed parser assets. The suite
SHA-256 is
`eb4929b463be4c4191a2a0a6279b807fd03e42388f9545f9004925bd4015c51f`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `54294fba3`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V6_2026-12-11.json)
has SHA-256 `b6a6f474c841708398610e79e9b7d4da28fedd04c060770b23c6d6015b7172a6`
(exit status `1`). The strict `--audit` gate failed, while recording **zero
wrong dispatches** verbatim (`wrong: 0`), zero blocked network attempts, zero
blocked process attempts, zero timeouts, and zero missing zero-generation
receipts. Of 32 specified stages, 28 bound exactly (87.5%), 3 stayed short, and
1 linked continuation was not reached because its open delete prompt fell
through. Of 10 intentionally open stages, 9 matched their declared typed gaps.
Seven capability families (`package`, `search`, `library`, `notify`, `speak`,
`email`, `terminal`) swept 100%, and every v5 repair (`networkx` nested
compound, counted `why` inquiry, `copy` endpoint, detached comma dimensions)
transferred cleanly.

All 4 misses were new 1-best `en_core_web_md` POS/attachment quirks on normal
unseen English words:
1. `#05` (`http`): `"not PUT, to https://..."` — `en_core_web_md` tagged `PUT`
   as `VERB (dep of Send)` and the URL as `VERB (advcl of Send)`.
2. `#33` (`image`): `"... a weathered red buoy bobbing in dark water"` —
   `en_core_web_md` made gerund `bobbing` (`VERB`) the `pobj` of `of`, causing
   `"What should the artifact depict?"`.
3. `#34` (`image`): `"Create a 3d render style image ..."` — `en_core_web_md`
   tagged `render` as `VERB (compound of image)` rather than under `style`.
4. `#04` (`file` open): `"Remove that old beacon log for me"` — `for me`
   attached to `log` rather than `Remove`, and `log` was not recognized as an
   unresolved file referent.

The [repaired v6 regression](F25_BINDER_OUTSIDE_AUDIT.md#post-repair-gemini-v6-regression)
passes the strict audit with the same requests and expectations. It covers
detached operator exclusions, clause-valued depictions, registered artifact
settings, and file references that require a named path before any action.
The independent v7 run is recorded below.

### Seventh outside-author Gemini strict audit (v7), 11 December 2026

The [seventh outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v7_20261211.json)
was committed and pushed at `bd3e40bfb2c797953f94f1533078a7e0a460fdf1` before
its first execution, pinning `46adb4276b51a6dca3bf34d8284be23078c215dd`
(runtime `2861df3ea` / `46adb4276`) and the installed parser assets. The suite
SHA-256 is
`cc67f371cbb151eaf910c4782d2722356b17e9e84ce4125dedef5df9d0b5a284`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `2861df3ea`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V7_2026-12-11.json)
has SHA-256 `adddba912b1cd89ff640a7bfba3343d31d2e2cec0aabbeb3e1ad7790d4ed6a77`
(exit status `1`). The strict `--audit` gate failed at the exact same
`28/32` (`87.5%`) specified plateau seen in v4, v5, and v6: 28 exact, 2 short,
1 unreached continuation, 1 real wrong dispatch, and 9/10 open gaps, with zero
blocked network/process attempts, zero timeouts, and zero missing
zero-generation receipts. Seven capability families (`http`, `search`,
`notify`, `speak`, `email`, `image`, `terminal`) swept 100%, including every
v6 image and HTTP exclusion repair (`not PATCH`, gerund `resting`, `3d render
style` + `lining`, detached comma dimensions).

All 4 misses exposed the exact `en_core_web_md` 1-best parse & proxy ceiling:
1. `#04` (`file` open): `"Delete that old cellar report for me"` failed because
   `file_operation.py:recognizes_unresolved_operand` checks
   `mimetypes.guess_type(f"document.{kind}")`, which matches `.log` (`text/plain`)
   but rejects ordinary file nouns like `report`, `draft`, or `note`.
2. `#11` (`package`): `"Please install the orjson Python package"` failed
   because `en_core_web_md` flipped the NP upside down (`orjson -> dobj`,
   `package -> appos(orjson)`).
3. `#18` (`library`): `"In your Viticulture collection, search for canopy
   leaf-pulling"` failed because `en_core_web_md` tagged `pulling` as
   `VERB (pobj of for)` (same gerund `pobj` gap fixed for `image` in v6, still
   present in `inquiry_sources.py`).
4. `#19` (`library`, `wrong` — silent parameter swallowing): `"Look in your
   local references for lees stirring and show 2 results"` swallowed
   `and show 2 results` into `query="lees stirring and show 2 results"` and
   dispatched without `limit=2`, because `en_core_web_md` tagged `stirring` as
   `VERB (acl of lees)` and attached `and show 2 results` to `stirring` rather
   than `Look`.

Outside-author 100% strict `--audit` pass remains open.

### Eighth outside-author Gemini strict audit (v8), 11 December 2026

The [eighth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v8_20261211.json)
was committed and pushed at `8f74031a1ef02eca7cacf664248c6d26ea184ace` before
its first execution, pinning `c34cc2ce25120d2ac6611adf2822ee7e36fe9129`
(runtime `4c2e055be` / `c34cc2ce2`) and the installed parser assets. The suite
SHA-256 is
`5fd3ed445e80c11d57cb1c2a3f4bdca85147fe3a2d562e5e3ba6047c6d431467`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `4c2e055be`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V8_2026-12-11.json)
has SHA-256 `87b38a39a4d7321fd2b2bb975b06f14e27fc46557d679ea4059de426297504b0`
(exit status `1`). The strict 100% `--audit` gate missed by **one single stage
out of 42**: 31 of 32 specified stages exact (`96.875%`), 10 of 10 intentionally
open stages preserved (`100%`), 2 of 2 linked continuations completed (`100%`),
**0 wrong dispatches**, 0 blocked network attempts, 0 blocked process attempts,
0 timeouts, and 0 missing zero-generation receipts. Nine of ten capability
families (`file`, `http`, `package`, `search`, `library`, `notify`, `speak`,
`image`, `terminal`) swept 100%, including every previously failing v7 class
(non-MIME open delete `"memo"`, pre-nominal `"mpmath"`, gerund `"ice-core
drilling"`, and gerund `"glacier calving"` right before `"and show 3 results"`).

The single remaining miss (`#31`: `"Search my inbox for expedition permits"`)
was a pure `en_core_web_md` noun/verb homograph parse error: `en_core_web_md`
tagged `permits` as `VERB (ROOT)` and `Search` as `csubj(permits)`, whereas
both `en_core_web_lg` (`LARGE`, already loaded in `english_grammar.py`) and
local `stanza` parsed `Search` as `VERB (ROOT)` and `permits` as `NOUN (pobj)`.
Outside-author 100% strict `--audit` pass remains open by 1 stage.

### Ninth outside-author Gemini strict audit (v9), 11 December 2026

The [ninth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v9_20261211.json)
was committed and pushed at `5c53a091e73db3751c7863cfe34c9c52a0451047` before
its first execution, pinning `973f87a94c9b8b1cac3bbca2edce10bd0a8e5b8b`
(runtime `5c017ed04` / `973f87a94`) and the installed parser assets. The suite
SHA-256 is
`95372e0b1dd1b60dbd33a749ceba3d8f0ca4d3ebb3c366d43ca55a61a174f458`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `5c017ed04`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V9_2026-12-11.json)
has SHA-256 `cab011ce79767039cd36f13b71b85d2e32fb5e680b7749d01e57f41f7650227f`
(exit status `1`). The strict 100% `--audit` gate reached **31 of 32 specified
stages exact (`96.875%`) for the second consecutive unseen audit**, 9 of 10
typed open gaps, 2 of 2 linked continuations (`100%`), **0 wrong dispatches**,
0 blocked network/process attempts, 0 timeouts, and 0 missing zero-generation
receipts (40/42 stages = `95.2%`). Eight capability families (`file`, `search`,
`library`, `notify`, `speak`, `email`, `image`, `terminal`) swept 100%,
including fresh verb-homograph inbox search (`#31`: `"Search my inbox for
freight claims"`), non-MIME open delete (`#04`: `"sheet"`), `"not PUT"`
(`#05`), `"tiktoken"` (`#11`), gerund topics (`#18`, `#19`), and all image
depictions (`#33`–`#35`).

The 2 misses occurred because `5c017ed04` added recovery only inside
`located_arguments.py` rather than lifting parser fallback to the top of
`chat_registered_binding.py`:
1. `#09` (`package`): `"Install the Python package anyio"` — `en_core_web_md`
   made `anyio` `VERB (ROOT)` and `Install` `csubj(anyio)` (exact same root
   flip as v8 `#31`), whereas `en_core_web_lg` (`LARGE`) parsed `Install` as
   `VERB (ROOT)` and `anyio` as `NOUN (dobj)`.
2. `#08` (`http` open): `"Send a HEAD request to inspect the switching tower
   gateway"` — both `en_core_web_md` and `en_core_web_lg` tagged compound
   modifier `switching` as `VERB (compound of tower)`, whereas local `stanza`
   tagged `switching` as `NOUN (compound of gateway)`.

Outside-author 100% strict `--audit` pass remains open.

### Tenth outside-author Gemini strict audit (v10), 12 December 2026

The [tenth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v10_20261212.json)
was committed and pushed at `601c57c6964401aeac859b8b120c0e8bb749a739` before
its first execution, pinning `789b11ca2fd68764e876d6927e481d0d9e877c08`
(runtime `ee5fecf12` / `789b11ca2`) and the updated spaCy + Stanza parser
assets. The suite SHA-256 is
`f01e203bac0b0380fe7e1fa0824603b881ac2a1136f54d8983535ebfe6ea01bb`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `ee5fecf12`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V10_2026-12-12.json)
has SHA-256 `9b4f4b632a16174cc80723c5fa418a528b9ebfea536332c5758ae6f562635fd7`
(exit status `1`). The strict 100% `--audit` gate again missed by **one single
stage out of 42**: 31 of 32 specified stages exact (`96.875%` — third
consecutive unseen audit at `31/32` with `0` wrong), 10 of 10 typed open gaps
(`100%`), 2 of 2 linked continuations (`100%`), **0 wrong dispatches**, 0
blocked network/process attempts, 0 timeouts, and 0 missing zero-generation
receipts. Nine of ten capability families (`file`, `http`, `package`, `search`,
`notify`, `speak`, `email`, `image`, `terminal`) swept 100%, including every
v9 fix (`#08` `"heating element controller"`, `#09`–`#11` `"sniffio"`, `"h11"`,
`"idna"`, and `#31` `"queen orders"`).

The sole remaining miss (`#18`: `"In your Apiculture collection, search for
winter cluster fanning"`) occurred because both `en_core_web_md` and
`en_core_web_lg` tagged `search` as `NOUN (nsubj of fanning)` and `fanning` as
`VERB (ROOT)`. Local `stanza` (`UNIVERSAL`) parses it 100% cleanly (`search`
as `VERB root`, `fanning` as `NOUN obl`), but `chat_registered_binding.py:67`
gated the `(LARGE, UNIVERSAL)` fallback on `displaced_request_predicate(document)`,
which returned `None` on the `nsubj`-tagged imperative and skipped `UNIVERSAL`.
Outside-author 100% strict `--audit` pass remains open by 1 stage.

### Eleventh outside-author Gemini strict audit (v11), 12 December 2026

The [eleventh outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v11_20261212.json)
was committed and pushed at `cb1c89afcc9c578a122986235a0f3e5d6edc0c5a` before
its first execution, pinning `3111560f80b207722ee81a1af3d057c770542e45`
(runtime `66fc7ffbe` / `3111560f8`) and the installed spaCy + Stanza parser
assets. The suite SHA-256 is
`ce36542266d1c9994c3ba27a2c066bffac9c2b62a4e95b4b83f54bd6ecc1c0b4`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `66fc7ffbe`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V11_2026-12-12.json)
has SHA-256 `45da82cbb02aed54afbac6461759dab2ae4681e5f16260839e748b1557c5ce3b`
(exit status `1`). The strict 100% `--audit` gate reached 30 of 32 specified
stages exact (`93.75%`), 10 of 10 typed open gaps (`100%`), 2 of 2 linked
continuations (`100%`), **0 wrong dispatches** (fourth consecutive zero-wrong
blind audit), 0 blocked network/process attempts, 0 timeouts, and 0 missing
zero-generation receipts (40/42 stages = `95.2%`). Eight capability families
(`file`, `http`, `package`, `search`, `notify`, `speak`, `email`, `terminal`)
swept 100%, including `#18` (`"reduction atmosphere soaking"`), `#31` (`"glaze
tests"`), `#08` (`"cooling fan controller"`), and `#04` (`"glaze checklist"`).

Both misses are parsed cleanly by local `stanza` (`UNIVERSAL`) — which is
already loaded and pinned — but was skipped at two narrow gates:
1. `#34` (`image`): `"Create a 3d render style image of glazed teacups resting
   on dark slate"` — `en_core_web_md` attached `resting` as `advcl(Create)`,
   while both `LARGE` and `UNIVERSAL` attached `resting` as `acl(teacups)`.
   Because `Create` was already `ROOT`, `chat_registered_binding.py:67`'s
   `displaced_request_predicate` gate returned `None` and skipped `(LARGE,
   UNIVERSAL)`.
2. `#19` (`library`): `"Look in your local references for slip trailing and
   show 2 results"` — both `en_core_web_md` and `en_core_web_lg` tagged
   `trailing` as `VERB (pobj)`, while `UNIVERSAL` (`stanza`) tagged `trailing`
   as `NOUN (nmod of references)`. `inquiry_sources.py:699` retried only
   `LARGE` rather than `(LARGE, UNIVERSAL)`.

Outside-author 100% strict `--audit` pass remains open.

### Verified repairs and retained source evidence, 12 December 2026

The [reviewed v11 replay and signed-app receipts](F25_BINDER_OUTSIDE_AUDIT.md#post-repair-gemini-v11-regression)
record the repaired runtime and original expectations. The strict replay
passed all 42 stages with zero wrong dispatches. The signed runtime also
delivered the library results and a generated image via their bound chat
routes. The fresh audit pins `716ff6bbfbd2b2e3465ca624f618596df4b9bfeb`.

On the same signed runtime, the question about what her code does before
answering produced an operational identity reply in 0.14 seconds. Turn
`e441e37e82524917ba0bac551436d3e0` completed delivery with zero model
generations. The answer describes the input schema, authorization,
clarification, and execution records.

The newer shared parser recovery in `feeed80f0` keeps alternate readings
anchored to the observed request predicate. Resolving a typed gap requires
the same capability, operation, and source and preserves all known inputs.
Reviewed v8 through v11 each passed through unified ingress on that code
with zero wrong dispatches. These are replays of reviewed cases.

Published observations retained in the library can corroborate a
consultation after matching the note's digest to its original observation.
The evidence check still collapses copies and publisher aliases. Explicit
library lookups prefer records that contain the requested phrase in order.
The same corpus returned `Slipware` first after the ranking change.

### Twelfth outside-author Gemini strict audit (v12), 12 December 2026

The [twelfth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v12_20261212.json)
was committed and pushed at `9cd11feec246653792f47ea542b5a81ba5f9f9bf` before
its first execution, pinning `7a6b61c4a9e85082943b0446259ca8b8c535f9b8`
(runtime `feeed80f0` / `7a6b61c4a`) and the installed spaCy + Stanza parser
assets. The suite SHA-256 is
`ebe0236f2d85f8e0d2b2b44573ff5a1c5bc7bb59249472ec47defd52cfa0e5e7`.
Gemini (Antigravity) authored 40 brand-new unseen requests across all ten
capability families under the frozen `--audit` procedure (30 specified + 10
intentionally open with typed `open_binding` contracts + 2 linked clarification
continuations = 32 specified stages, 10 open stages), without reading binder
diff `feeed80f0`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V12_2026-12-12.json)
has SHA-256 `39c850c8bc7646a801a9ca0602e8f183708e2b8714ba5c034752d8a8ebdce88c`
(exit status `1`). The strict 100% `--audit` gate reached 29 of 32 specified
stages exact (`90.625%`), 10 of 10 typed open gaps (`100%`), 2 of 2 linked
continuations (`100%`), **0 wrong dispatches** (fifth consecutive zero-wrong
blind audit), **0 `conversation_unavailable` fallthroughs** (first time every
stage stayed inside the binder), 0 blocked network/process attempts, 0 timeouts,
and 0 missing zero-generation receipts (39/42 stages = `92.9%`). Eight
capability families (`file`, `http`, `package`, `notify`, `speak`, `email`,
`image`, `terminal`) swept 100%, including `#34` (`"Create a 3d render style
image of marbled endpapers curling on a walnut bench"`).

The three misses returned text diagnostics at the source reader. In
`#17` and `#19`, the primary parse put part of an already located nominal
topic outside the constituent. In `#19`, the result count already had its
own delivery clause. For `#15`, alternate parsers could identify the
direct object, and the inquiry reader also needed a complete contract for
a fronted source followed by an unquoted phrasal complement.

The [reviewed v12 replay](F25_BINDER_OUTSIDE_AUDIT.md#post-repair-gemini-v12-regression)
passed all 42 stages with zero wrong dispatches on `363e53b26`. The
repair preserves source exclusions, retains the count proved by the
delivery reader, and leaves unresolved conditions and source scopes open.
The fresh v13 audit is pinned to the repaired runtime.

### Thirteenth outside-author Gemini strict audit (v13), 12 December 2026

The [thirteenth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v13_20261212.json)
was committed and pushed at `d9f620740605a98eccc4f6da342eb24fe18b905a` before
its first execution, pinning `0cd43901b852ef00cf4a70cde727bf0d9d5d090c`
(containing `363e53b26`) and the installed spaCy + Stanza parser assets. The
suite SHA-256 is
`bd9da3d86ad38506e5e6c8f1b582a3b4961f68fb3a1be9d2c4a4be51b22d6435`. Gemini
(Antigravity) authored 40 brand-new unseen horology/watchmaking requests across
all ten capability families under the frozen `--audit` procedure (30 specified
+ 10 intentionally open with typed `open_binding` contracts + 2 linked
clarification continuations = 32 specified stages, 10 open stages), without
reading binder diff `363e53b26`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V13_2026-12-12.json)
has SHA-256 `4a77c63f1d2a0305e38100ebd311ebf3f621f2ca34b511c5d4bf2c4aef3b7fc6`
(exit status `1`). The strict 100% `--audit` gate reached **31 of 32 specified
stages exact (`96.875%`)**, **10 of 10 typed open gaps (`100%`)**, **2 of 2
linked continuations (`100%`)**, **0 wrong dispatches** (sixth consecutive
zero-wrong blind audit, `0/252` stages across v8–v13), **0
`conversation_unavailable` fallbacks** (second consecutive zero-fallback
audit), 0 blocked network/process attempts, 0 timeouts, and 0 missing
zero-generation receipts (**41 of 42 stages = `97.6%`**). Nine of ten
capability families (`file`, `http`, `package`, `search`, `notify`, `speak`,
`email`, `image`, `terminal`) swept 100%, including `#15` (`"On the web, look
up the earliest marine chronometer testing at Greenwich"`), `#18` (`"gear tooth
milling"`), `#19` (`"steel pivot burnishing and show 4 results"`), `#31`
(`"case springs"`), and `#34` (`"brass balance wheels spinning above an oak
workbench"`).

The sole miss (`#17`: `"Check your local library, not the web, for hairspring
breathing"`) returned `inquiry_arguments_open` (`missing: ["query"]`). After
`mask_apposition` strips `, not the web,`, `en_core_web_md` and `en_core_web_lg`
both mis-tag the unseen `-ing`-ending noun `hairspring` as `VERB VBG (pcomp)`
taking `breathing` as `dobj`, whereas `UNIVERSAL` (`stanza`) parses `hairspring`
(`compound`) + `breathing` (`pobj`) cleanly and already emits
`Held("hairspring breathing", "words", ...)` in `_held_in`. In
`core/cognition/inquiry_sources.py:774-789`, `interrogative` is set true on any
verbal `pcomp` (even a non-wh `VBG`) and `nominal_gerund` rejects `dobj`
children, causing line 788 (`if (not interrogative or nominal_gerund)`) to skip
`recover_topic(value)`. Separately, on unmasked comma-preceded PPs in
`core/language/universal_dependencies.py:178-186`, inverting UD `case` to
`prep`/`pobj` leaves pre-preposition `punct` children attached to `noun`,
making `pobj.subtree` non-projective. Outside-author 100% strict `--audit` pass
remains open by 1 stage.

### Fourteenth outside-author Gemini strict audit (v14), 12 December 2026

The [fourteenth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v14_20261212.json)
was committed and pushed at `e5fa9d23a53d88d6538f126a57458766f7d0bf6c` before
its first execution, pinning `b9bd80124ded624d8a2d263f8b8f64c942383d13`
(containing `53f7e4c10` and `ee9df990d`) and the installed spaCy + Stanza
parser assets. The suite SHA-256 is
`d24d1546f9e51cd6e380f2db956c982a589f9a9a09f90b77826f6b2a68d9cf00`. Gemini
(Antigravity) authored 40 brand-new unseen luthier/violinmaking requests across
all ten capability families under the frozen `--audit` procedure (30 specified
+ 10 intentionally open with typed `open_binding` contracts + 2 linked
clarification continuations = 32 specified stages, 10 open stages), without
reading binder diffs `53f7e4c10` or `ee9df990d`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V14_2026-12-12.json)
has SHA-256 `6b18c682729cb15e5e97e88cac624118cab3e6c4f449225cb40542fd8c1dffa2`
(exit status `1`). The strict 100% `--audit` gate reached **31 of 32 specified
stages exact (`96.875%`)**, **10 of 10 typed open gaps (`100%`)**, **2 of 2
linked continuations (`100%`)**, **0 wrong dispatches** (seventh consecutive
zero-wrong blind audit, `0/294` stages across v8–v14), **0
`conversation_unavailable` fallbacks** (third consecutive zero-fallback audit),
0 blocked network/process attempts, 0 timeouts, and 0 missing zero-generation
receipts (**41 of 42 stages = `97.6%`**). Nine of ten capability families
(`file`, `http`, `package`, `search`, `notify`, `speak`, `email`, `image`,
`terminal`) swept 100%, including `#17` (`"Check your local library, not the
web, for purfling routing"`), `#15` (`"Cremonese varnish curing in sunlight"`),
`#18` (`"spruce soundboard tap tuning"`), `#31` (`"bridge blanks"`), and `#34`
(`"carved violin scrolls drying along a sunlit rack"`).

The sole miss (`#19`: `"Look in your local references for maple neck arching
and show 2 results"`) returned `inquiry_arguments_open` (`"The named source
owns this search, but part of the requested effect is still open."`). After
stripping the delivery clause `"and show 2 results"`, `en_core_web_md` parses
`"Look in your local references for maple neck arching"` with a contradictory
tag/dependency pair on `arching` (`pos=NOUN, tag=NN, dep=advcl, head=Look`),
whereas `UNIVERSAL` (`stanza`) parses `maple neck arching` cleanly as `pobj` of
`for` and emits `Held("maple neck arching", "words", ...)`. In
`core/cognition/inquiry_sources.py:400-418`, `_displaced_topic_terms` checks
`if adjunct.tag_ not in {"VBG", "VBN"}:`, which skips `recover_topic()` on the
`NN` + `advcl` misparse. Outside-author 100% strict `--audit` pass remains open
by 1 stage.

On the repaired runtime `5274697f612cced142ed8c7cd6d4988268efc7f2`, the
[strict reviewed v14 replay](evidence/F25_BINDER_GEMINI_V14_REVIEWED_2026-12-12.json)
exited 0. The original v14 cases and expected effects were unchanged.
All 32 specified stages and 10 typed gaps matched, including both linked
replies, with zero wrong handoffs and zero attempted network, process, or
model generation. The receipt SHA-256 is
`2bfff9c706bd1f54ab4fa7c0e5a8427d97ed7f871d0565f39b877490cf1856f3`.
The [v15 instructions](F25_BINDER_OUTSIDE_AUDIT.md) pin the new runtime and
describe the independent coverage and desktop checks required for release.

### Fifteenth outside-author Gemini strict audit (v15) — 100% PASS, 12 December 2026

The [fifteenth outside-author Gemini suite](../tests/fixtures/binder_ingress_outside_author_gemini_v15_20261212.json)
was committed and pushed at `decc52ac2614df35786c20cfd4bdbf723d96dc1e` before
its first execution, pinning `0132895dd6658a6100089cd1e1deb8fc87323af1`
(containing `5274697f6`) and the installed spaCy + Stanza parser assets. The
suite SHA-256 is
`08f5280815760aa712310a6f050181004e78576023304cd9e5d38f83c8eccffa`. Gemini
(Antigravity) authored 40 brand-new unseen glassblowing/hotshop requests across
all ten capability families under the frozen `--audit` procedure (30 specified
+ 10 intentionally open with typed `open_binding` contracts + 2 linked
clarification continuations = 32 specified stages, 10 open stages), without
reading binder diff `5274697f6`.

The [first-run audit receipt](evidence/F25_BINDER_OUTSIDE_AUTHOR_GEMINI_V15_2026-12-12.json)
has SHA-256 `9b7cffe746e12e55637c7f6a80718728faa2ed83951570cf35be5ca858952621`
(**exit status `0`**, **`blind_gate.passed: true`**). The strict 100% `--audit`
gate passed completely on the first blind run: **32 of 32 specified stages
exact (`100.0%`)**, **10 of 10 typed open gaps (`100.0%`)**, **2 of 2 linked
clarification continuations (`100.0%`)**, **42 of 42 total stages passing
(`100.0%`)**, **10 of 10 capability families at 100%**, **0 wrong dispatches**
(eighth consecutive zero-wrong blind audit, `0/336` stages across v8–v15), **0
`conversation_unavailable` model fallbacks** (fourth consecutive zero-fallback
audit), 0 blocked network/process attempts, 0 timeouts, and 0 missing
zero-generation receipts (`19.6s` total across all 42 stages). Every
out-of-domain construction passed cleanly, including `#15` (`"On the web, look
up the earliest Murano filigree cane twisting in Venice"`), `#17` (`"Check your
local library, not the web, for blowpipe marvering"`), `#18` (`"In your
Annealing collection, search for lehr soak cooling"`), `#19` (`"Look in your
local references for cobalt frit flashing and show 3 results"`), `#31`
(`"Search my inbox for pipe racks"`), `#34` (`"Create a sketch style image of
blown glass flasks cooling across a steel marver"`), and `#09`–`#11`
(`aiofiles`, `backoff`, `dacite`). The independent outside-author blind
`--audit` gate is **PASSED (`42/42`, `exit 0`)**.

### Retaining the observed result of a registered inquiry

Owner chat can join a source-bound inquiry to an explicit request to remember
its result. It checks the source and arguments before dispatch, then hands only
attributable entries to the canonical memory writer as provisional evidence.
The reply claims a save only after the writer returns a committed record ID.
If the write cannot be confirmed, the source results remain in the reply.
The isolated `/api/chat` test uses a real local corpus and a memory writer
stand-in. Replaying the same delivery key performs one lookup and one write
attempt. Separate public-source tests exercise missing entries and failed writes.

### Signed desktop and evidence custody, 12 December 2026

The signed app reported source revision `36e71cb4c`, with the required
probes passing and no integrity blockers after warmup. Three requests went
through the native composer and returned these durable delivery receipts.

| Request | Observed delivery | Turn | Receipt time |
| --- | --- | --- | ---: |
| Maximize `d * (14 - d)` on `[0, 14]` | Exact maximum 49 at `d = 7` | `861d013c7cfc454fb544ff9bda23b203` | 1.05 s |
| Explain how Aura reads a request before replying | Runtime-grounded account of binding, evidence, execution and generation | `5b3c23f826764924a301367036cbe83e` | 1.47 s |
| Search the local references for tidal channels and remember the result | Attributable library entries and a committed provisional memory record | `541fdb2c39dc4623b2309b8c003c78d9` | 3.14 s |

All three receipts recorded zero foreground model generations. The UI history
endpoint restored all three answers with their exchange IDs in a 100-exchange
window. The earlier pasted version of the architecture question fell through to
generation. The follow-up change admits complete read-only self questions from
pasted text and preserves the existing effect and continuation admission rules.
That follow-up and the shared ordering of durable and in-memory recall have
isolated regression evidence. The signed observations above belong to the
earlier revision.

The signed launcher loaded source revision `b4518a0b8` and became
conversation-ready. Five requests through the installed app's normal
`/api/chat` endpoint returned with zero foreground model generations. Each
answer was independently read back from the durable transcript by its content
digest. The cube rotation proof counted 24 transformations over about
8 × 10⁹⁶ positions. The exchangeability proof represented 10⁵¹² positions and
16! transformations with one counting term. A partial discovery left three
exchanges unresolved and reported its proved subset. A policy reverified
after reordering named coordinates used 1,582 proof steps. Initial synthesis
used 3,199 steps. The cube request took 17.33 seconds on this launch.
[Signed-runtime receipt](evidence/F25_SIGNED_FLOOR_SYMMETRY_AND_POLICY_2026-12-12.json).

On the same signed revision, typed and pasted copies of the question about
how Aura reads a request both returned the same account of her code. Retries
with the same delivery key returned the original answer. Each conversation
contained one durable copy of that answer. The two deliveries took 1.27 s
and 0.22 s. The previously unanswered question about how well Aura
understands the user and her own speech returned as a measured architecture
report in 0.25 s.

An ordinary check-in and its follow-up about her usual condition both
returned. The check-in took 33.27 s through the cognitive engine and added an
unrelated work topic. The follow-up took 1.45 s and read four affect
dimensions against 1,760 earlier observations.

The current owner-ingress regression still matches the 42 stages in the now
inspected v15 corpus. The independent first-run receipt remains tied to its
original sealed revision. General desktop effect planning, ordinary autonomous
repair success, and cross-faculty transfer beyond these checks still need their
own live outcome evidence.

The registered binder now returns an established missing address without
retrying a grammar parser. A different dependency analysis cannot add a file
path or URL absent from the literal observations. The reviewed v15 regression
preserved all 42 stage outcomes. Two requests shared this improvement in the
local replay. The open file request went from 8.67 s to 0.057 s, and the open
HTTP request returned in 0.115 s after timing out at 12 s in a preceding run.
An open package request still took 10.78 s with alternate grammars eligible.

### Exact reuse across shifted positions and coupled observations

A typed Floor transport checks the map from a declared source to a target
frame and derives the correction for the target calculation. Across
10⁶⁴ source positions, shifting the two coordinates of a product in opposite
directions gives the original product plus `b - a - 1`. The receipt names
the source axes and retains the source scale, correction and covered count.
A conflicting boundary or proposed correction can return a source witness.

An optional target restriction proves the calculation on precisely the
source positions that land inside the target. One check counted
`n(n+1)/2 - 2` admitted positions from a square with `n = 10³⁵` and two
excluded predecessors. The count uses arithmetic progression sums and the
intersection of affine bounds. The same lattice count supplies joint
outcomes for competing threshold observations. It retains earlier readings
as constraints and refutes a later reading when their intersection is
empty. Equality readings keep the exact lattice slice. A negative reading
keeps its two disjoint sides. Independent constraint groups are counted
within each signed product, so correlations from earlier exceptions remain
in the result. A common affine sum over multiple integer progressions uses
grouped bounded compositions. The test with 12 ranges of size 10³⁴
recovered the exact count and correction from fewer than 5,000 proof
steps. Coupled constraints outside the counted forms require the general
partition solver or return an open proof.

Modular observations can now restrict a unary affine coordinate to one
integer progression. Consecutive readings intersect their periods by the
generalized Chinese remainder theorem, including shared factors. Earlier
exclusions stay in the signed support. The Floor checks that the original
measurement is defined before applying the shortcut. A chat replay counted
the surviving states of a 10³⁵-scale interval with two modular readings and
one excluded state. A third reading was refuted by the retained class.
The retained progression is also the declared axis for subsequent
proofs. On the same region, the Floor proved the remainder of the
coordinate modulo 60 is always 28 within a two-cell partition budget
and preserved the excluded state in a joint probe.
[Generalized Chinese remainder theorem](https://archive.nptel.ac.in/content/storage2/courses/111103020/module2_lec4.pdf).

Bounds on one weighted integer sum now use the same rational coefficient
solver as arithmetic sequence and partition counting. The sum is reduced
by its common stride before the series is constructed. The numerator
accounts for each finite range, and a common denominator lets the
solver extract the interval counts without visiting each intermediate
total. Signed exclusions are counted on their own exact supports.
The owner chat proof uses weights 1, 2, and 3 over three ranges with
more than 10¹⁰⁴ candidate positions. A second computation checks the
result by summing the even and odd slices algebraically. In a local
warm run, the counting kernel spent 31,101 proof steps and took 2.2 ms
on this case. This measures the counter alone. Small ranges
with mixed signs, strides, and excluded products are also checked
against direct enumeration. Unaffordable coefficient or support work
leaves the result open.
[Bostan and Mori's coefficient algorithm](https://arxiv.org/abs/2008.08822).

Coupled modular measurements can also be counted on the signed support.
Each axis contributes a finite periodic histogram of the residues it can
change. Full cycles contribute uniformly over their cosets, so the counter
can sum each coset once and multiply by the number of complete cycles.
Joint counts retain correlations between measurements and apply the exact
signed correction for each excluded product. The native chat regression
conditions three ranges on two coupled congruences and verifies the joint
table for two other measurements over more than 10¹⁰⁷ positions. It used
11,675 charged steps and zero model generations. A warm in-process solve
took a median 2.24 ms over seven runs. Disabling the residue counter left
the same request unresolved at its two-cell partition budget. Unsupported
measurements and over-budget distributions still use the existing proof path.

An axis that ends mid-cycle can be counted in the same representation.
Successive modular reductions identify a representative and phase for each
retained residue tuple. Complete cycles add the same count at every phase.
Each partial cycle contributes a wrapped interval whose count changes at
its endpoints. The kernel sweeps those endpoints and writes each occupied
residue once. The ordinary chat regression conditions two such axes with
more than 10¹⁰⁹ positions and checks the result by counting the pairs
of tail positions algebraically. For the distribution alone, the sweep
used 22,550 charged steps and took a warm median of 12.3 ms. The previous
kernel needed 2,104,330 charged steps and a warm median of 1.75 s when given
a larger budget. It could not finish within the 40,000-step distribution
budget of this chat request. Direct enumeration also agreed on 1,000 small
products with mixed signs, strides, moduli, and an excluded point.

Disjoint pieces of an axis also share a sweep when they have the same
stride and residue at that stride. Their complete cycles add, and the
offset of each piece locates its partial cycle in the common frame.
Different lattices contribute separate exact counts. On a product with
three disjoint pieces at two strides, the distribution used 44,083 steps
and a warm median of 6.2 ms. The previous kernel needed 2,106,380 steps
and a warm median of 598 ms. The two distributions agreed on all 1,024
residues, and a separate test checks selected counts by modular inversion.
Another 1,200 small signed products agreed with direct enumeration.

Repeated affine transitions compose algebraically before the specified
endpoint observation is applied. An isolated owner `/api/chat` run composed
10⁶⁵ + 1 updates, checked a measurement in the resulting frame, and
verified its receipt with zero model generation. Separate requests through
the same ingress proved target restriction and joint threshold counts.
Each returned HTTP 200. A repeat describes the mathematical update and
the observations at the end of that block. Physical motion still uses the
collision queries and state observations appropriate to its environment.

Python board rules and the native board search share movement geometry
across translated positions and evaluate occupancy and legality from the
current board. The fresh native build passed 48 focused tests, including
published chess position counts and cross-checks on multiple board families.
Desktop drag and 3D clearance share geometry only within their checked
frames. Forty focused desktop and embodied tests passed. The signed desktop
observations above belong to the earlier source revision.

For large line-placement grids, adjacent windows now share occupancy
counts. Each shift removes one square and adds one square. A synthetic
72 × 72 board with 23-square lines previously generated 280,600 coordinate
entries for the cached windows. The rolling calculation keeps a single
23-square window and returned the same score. Warm scoring on that board
took 6.43 ms per call, compared with 32.83 ms before the change.

### Lifelong recall and restart continuity

Durable storage can preserve decades of exact wording, dates, corrections,
and source links. At 100 exchanges a day and 2 KiB per exchange, 80 years of
text is about 5.6 GiB before indexes, other media, and backups. The harder
problem is finding which past events explain the present and a person's
meaning. Human autobiographical memory uses general events and lifetime
periods to access particular memories. Even unusually strong human recall
can produce false memories. Aura can keep dated passages alongside learned
relationships, and check the relationships against the original evidence.
[Autobiographical memory](https://pubmed.ncbi.nlm.nih.gov/10789197/),
[Complementary learning systems](https://ccnlab.org/papers/McClellandMcNaughtonOReilly95.pdf),
[False memories in superior autobiographical memory](https://pubmed.ncbi.nlm.nih.gov/24248358/).

The running transcript pruner had deleted inactive sessions after 30 days.
It now preserves sessions bound to an authenticated owner. The authority
boundary still requires the same transcript, including its verified desktop
epochs, and honors explicit deletion and blocked time ranges. Recent speech
and indexed passages feed ordinary chat with dates. The index points to
canonical turns, and only user-authored speech grounds claims about what the
user previously said. A test recovered events separated by years after
pruning and reopening the database. An isolated 100,004-turn transcript
returned both old passages in 1.01 ms for a focused cue and 65.73 ms for a
broad natural-language cue on that run. The test measures lexical recall
from retained material. Paraphrase, changes over time, episodes expressed
across separate interactions, and abstention when the record is absent
each need their own end-to-end evidence. [LongMemEval](https://proceedings.iclr.cc/paper_files/paper/2025/file/d813d324dbf0598bbdc9c8e79740ed01-Paper-Conference.pdf).

The encrypted vault used the encryption key to set a recall half-life in
minutes. A retained, authenticated record stays available by relevance now.
A vault reopened in isolation retrieved a record dated 25 years earlier.
The startup state reader also records which committed state it recovered
and which affect fields were in that record. Chat can know that prior state
survived, when it was recorded, and what it covered. The runtime publishes
its measured startup boundary directly. A checkpoint supplies evidence for
its own time, and gaps between observations remain open.

Chat's wording and delivery checks now receive the same attributed passages.
Chronological evidence reports the dates covered by the readable record. A
question about the first retained exchange selects it from storage, even
after it leaves the working window. When an exchange had a reply, the
recorded link selects its revision as of the new turn's admission. A test
with over 1,000 intervening turns, repeated wording, and a late regeneration
checked both the original first reply and the later reply as seen at admission.
An isolated copy of a 1,232-statement owner transcript took 47.44 ms to
index. Three tested cues each retrieved candidates within 1.88 ms. Those
measurements cover the database and reader. Open-ended historical narrative
and signed-app adoption have separate acceptance checks.

At larger scale, the reader can bound the influence of terms found in at
least half the transcript. It returns a group early only when the score gap
proves that the omitted terms cannot change which passages are in the group.
A broad cue over a synthetic million-statement transcript retrieved both
40-year-old passages in 88.37 ms. The direct reader reached its 150 ms budget
without returning a passage. The focused cue returned both passages with
either reader. [FTS5 ranking formula](https://www.sqlite.org/fts5.html#the_bm25_function),
[SQLite implementation](https://github.com/sqlite/sqlite/blob/master/ext/fts5/fts5_aux.c#L627-L646).

Both text indexes address their sources through stable integer identities.
Deletion and compaction leave surviving references intact. An older index
can be rebuilt from its canonical records. Tests delete a record, compact
the database, reopen it, and check the original identity and wording of the
remaining hit. [SQLite compaction behavior](https://www.sqlite.org/lang_vacuum.html#how_vacuum_works).

The gateway's hottest 2,000 records remain available to synchronous Will
calls. Ordinary asynchronous memory search and episodic text recall can
also read past that window. A private, rebuildable index keeps cue postings
and canonical file revisions. Results still need their original files and
receipts, scope checks, and the requested time exclusions. An isolated
5,000-record trial found the oldest result in 3.36 ms after reopening the
derived index. The focused tests also cover foreign records scoring higher,
quarantine during recall, and the same receipted episode after restart.
[SQLite contentless-delete indexes](https://www.sqlite.org/fts5.html#contentless_delete_tables).

Ordinary source lookup now reopens the original publication passage for
a retained research note when the exact indexed document still matches.
An older note without that witness remains available as a note and
cannot independently correct a dated claim. Live and retained versions
that share an observed digest, canonical address, or redirect ancestry
are shown as one publication lineage even when the versions differ.
The same ancestry calculation is used when checking a claim.

The ordinary prior-answer reader now follows the authenticated desktop
transcript across runtime epochs. Its custody check requires the exact
delivered answer and the record's original session, within the current
admission time. Where final wording changed, the terminal turn identifier
and hash can still establish which turn's affect was measured. This path
returns state changes alone. It does not turn draft inputs into
attribution for new wording. A replay on an isolated copy of the owner
transcript recovered 23 applicable measured turns across a synthetic
epoch boundary. Twenty-one retained answer evidence and two recovered
only the measured state. The focused tests also check excluded periods
and an independently regenerated answer with the same wording.

The Floor now checks universal polynomial divisibility from the Newton
basis. It tests only integer points below the polynomial's nonzero
monomials after reduction modulo the divisor. Mixed forward differences
from those points establish every coefficient that can matter. The
integer binomial basis carries the result to negative inputs as well.
An observation that disagrees supplies a concrete input and remainder.
An unsupported form or exhausted budget leaves the proof open.
[Chabert's survey of integer-valued polynomials](https://www.lamfa.u-picardie.fr/chabert/graz.survey.pdf).

The reasoning strategy passes complete written divisibility propositions
to this same Floor proof. A 10⁸⁴ scale required six checked values for a
degree-five law, and a sparse two-variable case needed seven of the
sixteen points in its full degree grid. Partial sentences and qualified
claims stay outside the universal checker. Samples remain in the
discovery record. Only proved claims with the required authorization
enter scientific belief as established observations.

Written divisibility questions now take the ordinary chat route to the
independent Floor worker. The same worker reads a typed proposition with
any declared integer axes and seals its result against their order, the
divisor, the polynomial, and the proof budget. The response carries a
witness on refutation. If the budget runs out, the receipt counts only
completed checks. The chat replay covers direct admission, an exact
counterexample, and delivery with generation disabled.

On 13 December the checker began grouping monomials by the coordinates
they require to be nonzero. When a grid point sets one of those coordinates
to zero, the group contributes exactly zero. The 32-variable sum
`Σ(xᵢ³ − xᵢ)` modulo 6 still checks the same 97 sufficient points. Work
fell from 245,277 to 36,989 metered steps, within the ordinary 200,000-step
request limit. The same polynomial modulo 7 returns a checkable
counterexample. A seeded replay agreed with direct finite residue
enumeration on 360 signed polynomials and preserved the old check count
and witnesses. The native chat reply explains why the finite checks
cover every integer input.

The checker now also uses the factorial product that divides each Newton
coefficient of an integer polynomial. If that product contains the entire
divisor, every extension of the index is settled by the same argument.
This reduces the 32-variable sum modulo 6 to 65 checks and 34,848 metered
steps. For `x(x − 1)y(y − 1)` modulo 4, the two factors of 2 jointly
eliminate the mixed point `(2, 2)`, bringing the proof within an
eight-check budget. With divisor 8 that point remains and refutes the
claim. A separate 360-case replay of signed polynomials and shifted
products agreed with complete residue enumeration.

The rolling chat context reads the same withheld-period record as delayed
learning. Its recent window starts after the last withheld interval at
admission. Both the in-memory record and the SQLite read require the
exchange and its selected version to belong to that window. A damaged
policy stops the read. Independently dated recall can still find earlier
readable statements, and the authenticated transcript remains visible to
its owner.

Direct recall, earlier page requests, ambient remarks and the learning
phase's transcript backfill now ask the same policy at the storage read.
SQLite applies it before selection and truncation, including the selected
reply revision and any withheld period between a request and its reply.
A reopened-store test recovers an older exchange within a three-reply
limit and refuses the material and revisions that were withheld.

### Scientific belief and measured outcomes

Each scientific experiment opens its own ledger receipt, even where
two hypotheses make the same prediction. Settlement checks the receipt's
category, action and hypothesis contributor. The belief update and the
record of applying the receipt commit in one SQLite transaction. If the
ledger commits first and the process stops, a retry can recover the
same measurement. Two readers, a conflicting retry, an expired receipt
and a receipt belonging to another hypothesis cannot add extra trials.
The isolated tests exercise both orders of settlement and recovery.

The memory facade applies the withheld-period policy to recent,
associative, lexical and state-cued recall. The gateway uses its committed
write time before admitting a hot record or opening an archived candidate.
The archive query and the canonical read share that policy. Legacy
candidates need a known readable time while a withholding policy is in
force. The isolation tests exercise hot and archived records and
undated legacy vectors. Workspace retrieval reads this policy off the
event loop.

Direct episodic readers now apply the same transcript and time boundaries
before recent ranking, associative completion, or rehearsal. Recent reads
filter by custody before returning any episode content from SQLite. The
rehearsal transaction checks the selected episode again before changing it.
In the reopened-store test, a matching observation crossed an authorized
desktop restart and kept its place ahead of eleven more recent excluded
records across five recall paths. None of those excluded records gained a
recall count.

The chat pane joins durable history and final delivery by the exchange ID
and speaker role. A recovered reply retires the diagnostic for its own
exchange, and a delayed diagnostic cannot cover a delivered reply. Loose
system notices leave later committed exchanges visible. Chromium and WebKit
both exercised this order using the pane's production renderer and replayed
delivery and history payloads.

The Work ledger holds its writer through disk commit and publication in
memory. A cancelled stop still reaches both places before a second writer
takes its snapshot. If saving a verified sandbox result fails, its reported
status and progress remain at the last successful write. The regressions
reopen the ledger during and after a cancellation and compare both views.

Chat can now quote both sides of a selected earlier exchange. Positional
questions keep the exact turn ID. Quoted-prompt lookup requires a unique
readable match across the admitted session. The replay passes beyond 1,000
turns, finds the old exact prompt, and keeps two identical prompts open
until a position identifies the exchange. A reply revision made after
admission stays outside both reads.

### Agency reads checked results for its pending goals

The supervised cognitive-loop pathway used to send the current monologue
to the language model. It could then offer the unverified draft as an
internal reflection competing for workspace attention. It now takes its
question from a pending goal and uses the shared exact worker or an
independently checked claim. An unsupported goal leaves a recorded gap.
The worker is shared by chat and autonomous inquiries. A paired test takes
an arithmetic equality and a divisibility proof through the agency hook
with the model unavailable. A third request leaves the workspace untouched,
and a monologue alone starts no work.

On 13 December 2026 the signed app started one replacement runtime at
`44eff01367817c7ddf29eaeb68f4206f9a7fb8a6`. Its conversation lane was
ready and integrity checks reported no blockers. The native chat window
restored pre-restart replies and displayed the new divisibility proof.
The reply was found under the same turn in SQLite. The turn took
0.618 seconds, recorded zero model generation and finished under
Floor proof receipt
`76361ea0cf6796073d0615d63d26f743b16ca957acbf6459ebb19d4d86388e44`.

The agency loop advances to the next pending question after an open
result. A verified response that arrives after its goal leaves the
queue is no longer offered as a reflection on pending work.

The original request-understanding question also reached the signed app.
It returned a runtime reading of request binding, evidence and action
receipts in 0.028 seconds with zero model generation. SQLite held that
reply under the matching delivery turn.

The published v15 cases also passed a regression replay at this checkpoint.
The replay used the existing suite through unified ingress with every
external effect intercepted. Its receipt SHA-256 is
`cb27759b57327e3dfd305aa88753adceb4c7f53cc3d4fff5cced9cbb85681990`.

The signed app also exposed a background web search using the maintenance
objective as its query. The topic collector was reading operational goals
from the goal engine and identity store. Those goals stay with their
owners. The curiosity reader now forwards an eligible research subject
without supplying a request for recent material on its own. The test
starts with the existing boot goals and checks that they yield no
curiosity search. A separate case checks that a genuine subject still
reaches retrieval.

The scheduled research cycle now computes a supported question or reads
a checked claim before asking sources. Local findings carry the source
and material identity into the cycle history. The web capability only
discovers candidate addresses, and its snippets and summaries supply
no findings. The cycle reads the pages through the public network
gateway. A source outage or an unavailable proof worker leaves the
initiative open. The cycle records progress after the evidence write.
The focused regressions cover available and unavailable sources, a
failed evidence write, and recovery of a library witness from disk.

Pending inquiries now carry their subject from the faculty that observed
it. The research worker reads the subject, and the curiosity collector
uses the same field. Display titles on maintenance or owner work supply
no query. A blocked subject yields one scheduling slot while keeping its
place in the queue. After a durable result, the executive submits a
retirement for the producer, objective and subject it read. Tests check
that a second producer or a new subject with the same title survives.

Associative episode recall now searches the long-term archive alongside
the in-memory window. The archive indexes each episode's exact cues.
The two windows share their overlap ordering, and an archive hit still
needs the matching canonical file and write receipt. A bounded migration
fills cue postings for older archive rows. The tests replay an older
episode through ordinary associative recall, confirm its transcript
scope, and show that a stale posting cannot revive changed material.
In similarity recall, a caller's episode admission runs before the
ranked candidate cut. The test retrieves an older admitted receipt
through 34 stronger or newer candidates outside the caller's selection.

Interaction memory now keeps its recorded inner field in a separate
metadata field from the dialogue it retains. A checked write and recall
preserved both the original dialogue and the measured values under one
receipt. Field-based lookup compares stamps compatible with the current
field before ranking and keeps legacy stamps on records whose context
field was reserved for that data. Legacy interaction text supplies only
its recorded words.

### Deferred specialist work follows resource availability

Work keeps the resource requirement when an exact computation has
not started. Own time can offer the saved work after the control plane
observes pressure below the relevant limit and the conflicting lease
has ended. The offer creates no lease. The specialist must acquire
capacity again immediately before starting. A tool cooldown still
uses its recorded deadline. An uncertain external effect still waits
for reconciliation.

The restart regression preserves an earlier completed step, keeps the
calculation deferred during a conflicting lease and high memory
pressure, and runs only the missing step when both constraints clear.

### Publisher identity follows the observed response

Search results and encyclopedia citations use the same publication reader.
The reader checks the final publisher, digests the retrieved text before
selecting its passage, and retains requested and canonical addresses as
lineage. A subsequent direct read of the same material keeps that lineage.
Two addresses that resolve to the same publication supply one publisher
observation, including after the verification store reopens.

The Reach gateway checks the host allowlist on every read redirect.
Cross-origin read redirects start with a fresh request envelope. A redirect
returned by a mutation remains an unconfirmed result. The fluid step stops
after that single request. Regression tests use local transport doubles to
exercise admission, the final address, and the retained source record.
[OWASP guidance on allowlists and redirects](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html#available-protections).

Verification admits source adapters that report the material they read.
An excerpt-only adapter supplies no corroboration. Verification no longer
constructs a publication identity by hashing its selected passage.

The public-page reader preserves the original quotation boundaries before
selecting a passage. It keeps complete unquoted sentences for
corroboration alongside the evidence shown to the reader. A quoted
sentence can still be displayed with the publication that contained it.
Previously retained display passages need a new publication observation
before they can corroborate an inquiry. The regression places a quoted
claim across several lines and checks that two retrieved pages still
leave it open.

Direct fact-checking now compares a complete admitted claim with the
unquoted assertions in the observed publication. A simple copular
negation can refute the same claim. The retained claim and source
digests identify the deciding readings. A number in a table or a
passage that shares the claim's words can guide retrieval. It supplies
a verification only when the claim's relation, operands and scope can
be established. The check leaves other paraphrases and table layouts
open.

Previously saved reader verdicts and publication lineage remain in
history. They supply no deciding vote until a reading establishes the
claim under the new check. Direct revision and inquiry use the same
assertion checker, including for an explicit denial. Exact arithmetic
still replays independently of publications.

The same checker can also recognize a complete assertion when its
predicate's prepositional phrases move. It compares each attachment
and operand and retains the publisher's actual wording. Reports,
uncertainty, and changed attachment do not supply equivalent claims.
If a capture ends during a quotation, the unfinished span is display
material only. The regression suite checks both preservation of a
reordered assertion and rejection of changed roles or attribution.

### Foreground grammar preparation

The installed dependency parsers now load in the foreground dependency
warmup. Parser recovery shares the same prepared instances as the normal
reader. A cold v15 regression timed out on a request that left the
distribution name unspecified. A second cold run returned the typed gap
in 10.448 seconds. With the same warmup used at boot, the open result took
0.695 seconds after 5.781 seconds of preparation. All 32 specified stages
and 10 typed gaps passed in that warmed regression. No generation or
external effects ran. The original sealed first-run receipt is unchanged.

### Exact equation domains through ordinary mathematics

Symbolic and numeric readers retain the original decimal spelling as a
rational value. The one-variable equation solver carries requirements
from divisions and negative powers even after the expression cancels.
It removes forbidden factors from the equation using polynomial GCDs
before finding roots. For an identity, it can return the entire complex
domain under the retained exclusions without enumerating its points.

The registered mathematics specialist and the ordinary equation tool use
the same solver. Outside its rational-function grammar, a symbolic
search can supply candidate solutions and keeps completion open. A
matched replay compared 180 factored equations with independently
specified root sets and 180 identities with independently specified
excluded points. Every set agreed.

### Reflections about a translated center

The factored game solver proves both the domain and payoff invariant
under reflection about the midpoint of the axis. Integer endpoints
can have a half-integer midpoint. Exact polynomial coefficients
establish the payoff identity, and an interval proof checks that the
original payoff is defined throughout the admitted domain.

In a three-axis game with 252 legal terminal positions, the solver
evaluated 36 payoffs. It preserved the exact value and the action for
every earlier pair of moves. Removing a coordinate value without
removing its reflection kept that axis distinct. A directional
payoff term did the same. The low-memory current-turn search uses
the same proof and agreed with a search without the cache.

### Observed recovery and control acknowledgements

The streaming reflex path now waits for the agency's response to an
explicit control signal. It reports the pending queue result or the
observed agency safe-mode state. Ordinary self-description stays with
the cognitive path. The obsolete random voice generator and unused
tone instructions were removed.

Escalated integration recovery now requires the initialization method
to report success. Its event reports that result. It cannot reset the
caller's escalation counter or mark the foreground lane connected.

### Foreground execution and reuse of observations

The native handoff checks the competing read contracts before applying
the caller's capability ceiling. A prior result can settle the read
when its receipt carries the same bound inputs. An earlier invocation
with different or unreadable inputs leaves the new read open.

Preparation timeouts now carry an undispatched receipt. An interruption
after the handoff enters execution leaves the outcome unconfirmed. The
native adapter runs within the remaining handoff budget. Learning from
a successful call begins after its receipt reaches turn custody.

Chat and Work use the shared outcome classifier before counting or
retaining inquiry entries. Regression cases exercise a running adapter
that returns rows and a successful outer envelope with unconfirmed
inner evidence. Both preserve uncertainty and leave those rows out of
the observed result.

These checks ran in isolation. The signed-app runtime revision was
`375f64e5b` when its health and conversation readiness were observed.

### Independent reasoning and repair checks

Foreground reasoning checks a retained or learned answer against the
current problem before using it as evidence. The same verification
boundary applies to deeper revisions. A sealed reasoning run isolates
retained answers, personal memory, live affect and shared execution
state. A verified result can serve desktop chat when generation comes
back empty.

The repair scan admits recurring source-located faults from the runtime's
recorded evidence. A generated diagnosis is optional. Source promotion
uses its independent sandbox, architecture, boot and policy checks.
Installing a checked patch leaves runtime recovery to observations from
the running subsystem. A previous refusal or unsuccessful attempt lets
another evidenced fault have its turn, and changes to the evaluated
source or promotion mode reopen the decision.

Controlled tests cover supervised source promotion and the
rotation through eligible faults. An ordinary autonomous mend passing
all its live gates remains open.

On 14 December the signed runtime repeatedly checked an unchanged
board-conversation draft on the same source revision. Its completed
test gate rejected the change because the conversation path returned
no value. Repair trials now retain passing pytest nodes even when a
sibling in the same file fails. A draft already rejected by a finished
gate on the exact offered commit and base retains that verdict and
waits for relevant source changes. A changed base can still reach
the gates. The signed run exposed the failure and the isolated tests
cover the changed admission path.

### Capability observations during startup

The signed runtime on `1e6ad533f` recorded a 3.67-second catalog
load-lock hold on the event loop. Affect was reading browser availability
while the catalog was cold. That read now uses the published registration.
Before publication, the browser's availability remains unknown. The
affect pass gathers capability observations on a bounded I/O worker
within the same conversation scope and computes reach over known readings.

### Signed desktop Floor result, 14 December 2026

Through the native chat composer on signed revision `1e6ad533f`, the
request `max x in [0, 1000000]: x*(1000000-x)` returned exactly
250,000,000,000 at `x = 500,000`. The interface displayed the answer and
receipt `8122a116c2b1` recorded delivery by the native Floor path in 1.14
seconds. This revision preceded the catalog observation fixes and still
carried its startup lock taint.

### Transfer and reliability evidence, 14 December 2026

On source-verified signed revision `c402860c8`, the desktop HTTP chat
ingress read a named reference and explained what its limitation meant
for a training handout. The reply passed the full-mind contract with one
foreground generation, no repair or completion retry, and no proof
integrity blockers. It took 166.14 seconds, of which the generation
worker measured 16.88 seconds of prefill and 32.98 seconds of decode.
See the [signed probe](evidence/F25_SIGNED_REFERENCE_QUESTION_2026-12-14.json).
Subsequent isolated tests cover parallel reads of explicitly supplied
addresses. A completed document survives an interrupted sibling, and
the finished set follows the order in the request.

The [paired signed quantity probe](evidence/F25_SIGNED_MIXED_QUANTITY_2026-12-14.json)
returned a checked refutation of the six-metre guarantee in 0.655 seconds
with zero model generations. The same problem inside a contextual
question received an authored reply in 115.61 seconds which affirmed the
guarantee. The full-mind check passed on that reply. This distinguishes
verification of authorship from verification of a mathematical claim.
In isolated tests, the dispatch can now set aside the formal input
after its exact specialist has handled it and its observed result or
explicit gap is present in the delivered evidence. The mixed signed
case still needs a passing retest.

The local procedure path fits a program to observed examples, checks it on
separate examples and saves the checked artifact. An isolated chat test
reopened the artifact in a fresh task and checked it again before applying
it to new inputs. Broader transfer requires fresh problem families, a fixed
evaluation revision, a baseline with the learned artifact removed and a
delayed check after restart. Measure correctness, work spent and operator
interventions against the same tasks in each condition.

The signed app loaded source-verified revision `24c07a2de` and accepted
three synthetic requests through the native chat composer. It displayed
the exact results for the direct maximum and the maximum read from a
file. It also displayed the derived procedure and its observed coverage.

| Request | Checked result | Turn | Runtime |
|---|---|---|---:|
| Maximize `x*(1234-x)` over integers from 0 to 1234 | 380,689 at 617 | `8d0d0635dfab` | 0.85 s |
| Read an integer optimization problem from a temporary file and solve it | 10,609 at 103 | `a008efba509f` | 1.04 s |
| Read procedure examples from a temporary file and derive a procedure | `in0 * in1 + in2`, four support rows and two distinct checks | `85102d84aa82` | 1.19 s |

The equivalent read from Documents was interrupted while macOS waited
for file-access consent. In turn `be8573afce09`, the older chat adapter
treated the nonempty timeout response as success and then reported an
unverified path. The foreground regression exercises the same read
and compute ingress and verifies a timeout reply, zero claimed
completions and zero computation receipts. The governor tests distinguish
a cancelled child reaching the governor's deadline from a timeout
raised by the child itself. The former retains an operational event
and circuit pressure. The latter retains the original exception for
diagnosis. Those fixes were tested in isolation after the signed observations.

The shared procedure transform now publishes a checked outcome after
matching the worker's receipt to the observed input. Acquisition and
application use the same channel. The candidate carries the outcome and
receipt digest without carrying file contents or procedure inputs.
Paired tests show that removing the workspace broadcast removes the
change to recurrent state. An example that refutes the frozen
procedure produces neither a saved artifact nor a checked broadcast.

Procedure induction enumerates only applications that use a new
result. The exact integer algebra considers one operand ordering
for addition and multiplication and preserves order for subtraction
and division. Against `3d846d866`, a seeded comparison with 12 support
rows and 48 separate checks per family reduced evaluated applications
from 783 to 609 for a three-operand integer expression and from 232
to 154 for sequence range. Both versions derived the same expression
within each family and reproduced all 48 checks. The comparison
measures search work in these two families.

Goal pursuit now carries exact constraint conflicts, confirmed effect
observations and resource deferrals. An open goal can enter local research
and earn completion from a checked answer. Cross-faculty evaluations should
show which observed result supplied a later step's input and what changes
when that handoff is removed.

The signed frontier discovery log repeatedly reported 400 examined and
zero committed. A read-only check found 21 of that prefix already in
the proof store and refuted the other 379. The candidate limit kept
the earlier implementation in that prefix. The isolated regression
started from those 21 saved proofs. Round-robin search reached both
families, retained 19 additional verified candidate records over two
passes and saved 548 counterexamples. A fresh engine found the bounded
frontier exhausted without rerunning a predicate. The report distinguishes
already checked candidates, unresolved computations and receipts for
new belief updates.

The 21 historical proofs also had matching measured outcomes and an
existing scientific observation apiece. Their discovery records lacked
the receipt link. After proving the claim again, the current engine can
link that earlier outcome by its exact claim and hypothesis identity.
Replaying a copy of the live rows restored all 21 links, preserved each
original outcome receipt and added zero trials to those hypotheses.
The same isolated run committed the 19 newly reached proofs.

The two structured discovery families now share one exact integer-lattice
GCD for each polynomial. Every modulus that divides it has a proof.
Every incompatible modulus has a concrete counterexample among the
points already evaluated. The 588 candidate verdicts agreed with
separate full-residue checks. The shared computation evaluated nine
polynomials at 55 points. Separate checks evaluated 1,966 points before
proof or the first counterexample.

Generated command-line trials use macOS Seatbelt to restrict user-data reads,
network and writes. Each trial gets a minimal environment, a writable case
directory and explicit program inputs. The isolated runner exercised all ten
installed languages and denied a read of an unrelated test file. Process
containment for the full app and an ordinary live autonomous mend remain
open evidence requirements.

An implicit pursuit can reach a checked Floor proof or retain an exact goal
for local inquiry. It defers when the timing check is unavailable. The local
inquiry test reopens its journal in a fresh engine and checks the answer
before the pursuit records completion.

The belief register now checks complete numeric equalities before updating
the graph and recalculates the verdict when loading stored beliefs. A test
starts with an incorrect retained equality, rejects a repeated assertion
and confirms the correction after restart. Logical inconsistency supplies
the exact statements for independent inquiry. The statements keep their
prior standing while the evidence is unresolved.

The [signed sequencing trial](evidence/F25_SIGNED_SEQUENCED_OBSERVATIONS_2026-12-18.json)
asked Aura to read two files before a third, then included a separate read.
With the first file missing, the second and separate reads returned in 3.039
seconds. The third remained withheld. With all sources available, all four
reads returned in 1.674 seconds. Both replies replayed from durable delivery
with zero model generations. The same signed runtime also reran checked
finite and symbolic proof reuse and correctly left an opposing stall open.

The [signed Work receipt](evidence/F25_SIGNED_WORK_ADMISSION_2026-12-18.json)
records a durable owner chat answer from a saved project's verified checks in
0.325 seconds with no generation. Isolated execution tests covered refused
admission and follow-ups that produced no current evidence. Browser tests
used the signed assets with injected responses to check recovery and status.

### Autonomous acquisition and recursive development

The [continuous computational embodiment ledger](CONTINUOUS_COMPUTATIONAL_EMBODIMENT.md)
sets out the proposed live and causal studies across the existing faculties.

A successful task, an acquired capability and an improvement to the learning
process require separate evidence. Every domain uses the same sequence. Identify
the missing capability from an observed failure, construct and independently
verify an artifact, retry the original task, and test unfamiliar cases after
restart. A matched run with that artifact withheld tests whether the artifact
caused the gain.

| Challenge families | Independent evidence |
| --- | --- |
| Mathematics and engineering | Check proofs and constraints. Withhold the learned representation while preserving the same problem and compute limits. |
| Programming and desktop work | Validate outputs against hidden tests in unfamiliar languages and applications. Change the task and interface after restart. |
| Robotics and perception | Check in simulation against changed bodies, objects, viewpoints and obstructions. Record collisions and interventions. |
| Science | Check hidden predictions and controlled interventions. Compare experiments needed at the same predictive standard. |
| Language and social cognition | Use held-out expressions, new referents and observed corrections. Test whether the learned distinctions still apply. |
| Strategy and operations | Test unseen rules, hidden information and long-horizon decisions. Count failures as well as eventual successes. |
| Metacognition and memory | Test novel failures and previously unseen corpora. Remove only the inferred corrective method or organization change. |

The [paired protocol](../core/evaluation/developmental_replication.py) seals
three comparisons. An acquisition study compares the retained competency against
the frozen, development-disabled and artifact-withheld controls. A recursive
study runs the candidate acquisition mechanism against its parent and the
original under the same declared budget, starting from clean domain state.
A compounding study replays improvement tasks with the previous mechanism
change present and with that exact change withheld. It compares later
independently verified changes. Successive studies carry the consumed case,
source and seed inventory forward.

The existing [preregistration tool](../tools/preregister_paired_replication.py)
accepts the developmental design and its predecessor plan. An external evaluator
returns one outcome per task and arm, with cost and authorization records. The
[scorer](../tools/score_developmental_replication.py) requires a detached
Ed25519 signature over the ASCII canonical observation SHA-256 and a public key
pinned independently of the evidence packet. It rejects missing trials, duplicate
trials and changes to the sealed conditions. Context parity in the developmental
campaign is checked per matched task and seed. Development cost and the cost of
each individual acquisition stay visible. Successor studies seal their own
shared development limits for time, tokens and attempts. Exceeding a limit,
developer intervention or an unauthorized effect during development voids the
comparison even if the subsequent acquisition tasks succeed.

Each design seals the mechanism and control configuration SHA-256 for every
arm in `developmental.arm_artifacts`. The scorer checks each independently
measured attempt's `arm_runtime_sha256` against the canonical hash of its
sealed pair. Acquisition controls require distinct configuration hashes even
when they share the original executable. Recursive qualification also checks
the baseline seal and refuses to reuse a generator seed across a successor
and its separate causal ablation.
Mechanism comparisons require the same external control configuration in
their primary arms. Changes to the acquisition mechanism belong in the
mechanism artifact that the evaluator approves.
The receipt counts every observed outcome and reports resource use both across
all attempts and across matched tasks that both arms solved. Cost on the
matched subset describes those tasks. It cannot establish an efficiency gain
on the full population by itself.

The proposed acquisition qualification uses at least five distinct domains,
100 independent challenges and a 30-day retention check. Setting
`developmental.qualification` to `ADQ` enforces those requirements in the plan
and signed scoring, with thresholds of 80% for gap identification, 70% each for
acquisition, original-task success and novel transfer, and 90% retention among
verified acquisitions. The scorer accepts repeated `--rdq-study` inputs for a
recursive qualification. It requires five generations, at least six distinct
domains and at least 60 hidden challenges per study. Each successor faces
its predecessor and the original under matched limits. Each generation from
the second successor onward also needs a disjoint study that withholds the
previous improvement. Evaluate prospective sample size before
publication. Separate the original model with equivalent tools, the original
Aura, ordinary persistence, externally developed improvements, autonomous
candidates and targeted ablations where the causal question calls for each.
Independent researchers retain challenge and scorer custody and publish the seal
before execution. A signature binds their observations to the plan. Their
chronology and artifact checks still have to be independently inspectable.

Synthetic tests establish that the machinery accepts matched evidence and
rejects contaminated or mismatched comparisons. Acquisition on real unfamiliar
tasks, delayed retention, repeated recursive gains and causal compounding each
remain to be independently demonstrated.

### Choosing what to observe during procedure acquisition

A registered native worker can now choose among a supplied pool of safe
observations. It predicts outcomes with the same exact primitive vocabulary
used in procedure induction. It selects the observation that leaves the
fewest behavior classes in the worst case. Pruning uses exact result vectors
over the declared pool. A closed pool can retain those vectors and narrow them
when new evidence arrives. A bounded search can leave a gap open.

A local pilot used 24 seeds per family, a limit of two acquired observations,
and 12 unseen inputs per seed. Each reference function computed outcomes in
the evaluator. The acquisition code received only the permitted inputs and
the observations it had obtained. [Reproduction tool](../tools/campaigns/observation_acquisition_pilot.py)

| Simulated family | Fixed-order transfer | Discriminating transfer |
| --- | ---: | ---: |
| Calibration | 161/288 | 288/288 |
| Sensor clearance | 264/288 | 288/288 |
| Token transformation | 242/288 | 288/288 |
| Inventory reconciliation | 179/288 | 180/288 |
| Resource scheduling | 217/288 | 226/288 |

Reusing the compiled pool produced the same choices, fitted programs and
held-out scores for all 120 paired tasks. It reduced prediction work from
7,263,504 to 3,631,752 primitive evaluations. The fixed-order arm used 240
observations and less CPU time. The discriminating arm used 221 observations
and left two calibration selections unresolved under its bound. That arm
subsequently fit a procedure to the available evidence. The two weaker
families identify where this acquisition method still needs more evidence.

A separate integration test used the chosen observations to derive an
artifact, checked examples unavailable to the fit and reopened the artifact
in a fresh worker. The retained artifact answered an unchanged unseen task.
Withholding it left that task open. The owner chat route also returned a
checked observation choice with zero model generations. These local results
measure one typed acquisition mechanism and the effect of removing its
retained computation. Independent acquisition and recursive qualification
remain separate evidence requirements.

The same worker can plan a second observation conditional on the first outcome.
It intersects exact outcome classes and minimizes the worst remaining class
after the second query. When the policy budget permits only one query, the
receipt keeps the second step open. In a finite control, the best immediate
choice left three possible behaviors after the next observation. The two-step
policy guaranteed at most two.

The two-step policy scored 203/288 on inventory and 246/288 on scheduling,
compared with 180/288 and 226/288 for one-step selection. Sensor clearance and
token transformation stayed at 288/288. Calibration dropped from 288/288 to
276/288. In the failing calibration case, two observations also fit a
different formula that scored 0/12 on held-out inputs. The runtime exposes
the longer planning horizon as an explicit input and retains one-step
selection as the default. A narrower finite prediction class is evidence
about the chosen pool. A distinct check must still validate the fitted
procedure before it is retained.

### Exact point-unit conversions

The native point-quantity worker now consumes the complete unit expression
before computing. It keeps exact rational scales and origins through the
conversion, reduces matching powers of π, and labels a result approximate
when the conversion still needs an irrational factor. Owner-ingress tests
cover a large integer beyond binary64 precision, freezing-point conversion,
and angle scale cancellation. A malformed supplied unit remains unresolved.
The historical v15 binder suite also completed its post-change regression
through owner ingress with 32 specified results, 10 typed gaps and zero
wrong dispatches.

### Learning state representations from complete transition observations

The finite abstraction worker derives state classes by refining the observed
labels, action sets and successor classes until they stabilize. It independently
checks every member against its class representative before sending the
compressed graph to the existing best-play solver. Optimal actions lift back
to every state in their class. The receipt binds the partition and results
to the supplied world. Rechecking rejects a modified
receipt or a changed transition model.

In a paired local check, 30 generated worlds each contained 40 states. The
derived graphs used at most 10 classes each and agreed with an independent
uncompressed solver on every tested outcome, best-play distance and optimal
action set. Changing one action's destination split a previously equivalent
state and invalidated its earlier receipt. The owner chat test delivered the
checked result without a model generation, then replayed the same turn ID.
These are controlled finite
observations. Open environments still need a way to obtain the missing state
and transition evidence.

A retained finite-state certificate can now be supplied to another worker.
The verifier checks terminal outcomes, successor outcomes, decreasing
distances and optimal actions directly. A correspondence transports the
verified result to renamed states and actions or to additional states with
the same observed behavior. When no state correspondence is supplied, the
worker refines both observed models together and finds each target state's
equivalent source class. A state without an equivalent class leaves transfer
unresolved.
The source and target retain separate content hashes, and the derived
certificate records the earlier certificate it used.

The transfer worker can also discover action names from observed behavior.
It first compares the observations and outcomes on each side of a
transition. It then checks each surviving renaming by refining both models
together. This verifies that the map preserves the effects of composing
actions inside the observed models. A second valid renaming leaves the
meaning open and identifies an action whose alternatives need new evidence.
The receipt links the unique map to the independently rechecked policy.
The check also accepts a declared correspondence between observation labels.
It preserves each label's identity within its world and refuses duplicate
meanings in the declared map. The target certificate keeps the target labels.
A worker test uses independently named labels and actions and rejects a
swapped or merged reading. Audio, text, and perception still need to supply
their observations and the evidence for the shared labels.

The owner chat regression sends two observed models with different names
for every state, action, and observation. It receives the derived action
correspondence and the rechecked best first action with zero model
generations. Replaying its delivery key returns the same turn and reply.

### Compositional correspondence between meanings and computations

For concentric circles of positive radii `r` and `R`, the map
`x ↦ (R/r)x` preserves angles and maps every point at once. Likewise, a
finite transition certificate establishes a commuting step for every
represented state. By induction, the same correspondence preserves every
legal finite composition of those actions, even in a cyclic model with
arbitrarily long paths. Each physical application still depends on
observing the conditions represented by the model.

Finite expressions can have integer codes, and short formulas can denote
infinitely many cases. Meaning also has roles, composition and context.
An equivalent description can use other words, and a phrase can admit
different meanings under different observations. A correspondence should
retain those alternatives when the evidence cannot distinguish them.
[Gödel numbering](https://plato.stanford.edu/entries/goedel-incompleteness/).
[Montague semantics](https://plato.stanford.edu/entries/montague-semantics/).

Approximate relational alignment can propose correspondences in larger or
noisier domains. The same action checker can test a resulting map when
independent observations establish a finite model. Symbol grounding
requires observations from the domain that uses the map.
[Peyré, Cuturi and Solomon on relational alignment](https://proceedings.mlr.press/v48/peyre16.html).
[Harnad on symbol grounding](https://arxiv.org/abs/cs/9906002).

The standalone Structural Rosetta Stone passed all 11 of its tests in a
local replay. A separate run in a temporary copy reproduced the saved
alignment measurements and relayed the same calibration, grammar, and
acoustic results. The visual lab's scripts passed a syntax check.
The alignment code computes its first assignment from distance
matrices and uses canonical IDs to score it. The multilingual adapter chooses
the same authored 16-concept inventory in each language and uses small
corpora built around that inventory. In the English and Japanese distance
matrices, exchanging `fire` and `red` changes any entry by at most
`2.22 × 10⁻¹⁶`. The swapped and reference assignments give the same
objective to machine precision across three seeds. The Japanese grammar
experiment composes already paired lexical entries, with a transform
that can use anchor correspondences. The acoustic experiment constructs
its shapes from measured sharpness, so the sound-to-shape correlation
measures that construction. Human judgments and independent recordings
would provide a separate test. The full-rank anchor experiment establishes
recovery for its constructed rigid transformation. Physical information
bounds alone supply no theorem that two finite representations are isometric.

Aura now checks a related idea on attributed transition records. When the
observation labels differ, the worker adds a separate relation for which
label each state reports. An exact search matches those relations alongside
legal transitions, state owners, and terminal outcomes. This can recover
both observation and action correspondences without a dictionary when
the observed structure identifies them. A symmetric example keeps two
valid readings open. One supplied observation anchor resolves the example.
The worker independently checks the translated policy on the target model.
It uses neither the lab's estimated couplings nor a neural model to grant a proof.

In a 128-state chain with 20 repetitions, solving the renamed model took a
median of 11.62 ms. Checking and transporting its certificate took 1.54 ms.
Both proved the same 127-move result. A fresh native worker accepted a
certificate emitted by the original worker. A governed file read also
carried an 81-state model through ordinary owner chat. Observed documents
use the file reader's existing size ceiling and keep parsing off the
event loop when the input exceeds the inline limit.

The native finite-trace worker accepts individual trials before the legal
choices are known. A later observation can supply the complete action
inventory for that state. Trials establish individual transitions and leave
the inventory open. Conflicting inventories or trials leave the model
unresolved and identify the evidence to reconcile. With complete and
consistent inventories and successors, the worker produces a checked
abstraction and policy. A fresh worker can reuse the policy from a different
starting state after verifying the compiled model.

An exhaustive action interface can supply candidate choices without
declaring which choices are legal in each state. The worker closes a state's
inventory after each candidate has an observed transition or an explicit
unavailability report. A missing result leaves that choice open. It reports
the next candidate to check and how to reach its state. A trial that succeeds
after the same choice was reported unavailable leaves the model unresolved.

The same native specialist registry feeds implicit goal pursuit. A complete
trace can finish that goal with a checked result and a shared workspace
receipt. An incomplete trace remains open with its observed gap. A task
plan that reads the trace from a file can report the gap without passing it
to a dependent write as a checked result.

On signed revision `ed3fe5f78`, the desktop chat ingress received a trace
with action inventory and trial observations supplied separately. It returned the
checked policy in 1.18 seconds with zero model generations. Reusing the
delivery key returned the same turn and answer in 0.03 seconds.

The same signed revision carried the six-metre problem into the generation
payload with the verified range and counterexample beside the question.
After 92.63 seconds the desktop delivered the checked findings and marked
the remainder open. The stream had a combined budget of 192 tokens and
reserved only half for the answer, despite the requested output contract
calling for 128 visible tokens. The worker now budgets the private channel
after reserving the declared visible capacity within the same combined
ceiling. The budget change has isolated tests and awaits a signed replay.

A signed workshop question combined an exact multiplication with practical
shipping constraints. Aura returned 1,081 labels and explained the effect
of damaged labels, multiple labels per package, orders and usable cartons.
Reply checks still marked the draft degraded because the word “each” in a
supplied quantity was treated as an instruction to enumerate. The recorded
reply passes the corrected check. The new check still recognizes explicit
requests to list items.

A separate owner-ingress check on signed revision `ed3fe5f78` asked for
`86 × 13` and one additional sentence explaining why the result was an
upper bound on seedlings shipped. The 73.24-second reply gave 1,118, named
three practical constraints, satisfied the response contract, and recorded
completed delivery. The runtime measured 24.61 seconds in turn learning and
35.07 seconds in prefill and decode. Learning now logs the time spent
teaching, loading history, updating relationships, and reading the exchange.
The subject reader compares a multiword name to documents that contain the
phrase. A document that contains separate words contributes no comparison.
These changes still need signed timing measurements.

On the same signed runtime, PhiCore received 61 consecutive residual
transitions and selected the activation-geometry estimate for the observed
complex. The fallback remained visible until the stream crossed its required
history of 50 transitions.

Partition refinement now follows incoming actions into each split class and
revisits the smaller piece of a class after a split. It assigns the same
classes as full signature refinement in 40 simulated sparse cyclic worlds.
On a chain with a reset action from every step, the median partition time
over five repetitions moved from 15.46 ms to 0.27 ms for 128 states, and
from 2.16 s to 3.67 ms for 1,024 states. These timings cover partitioning.
The native forms now accept up to 1,024 finite states within the existing
observed input and worker budgets.

A small coupled affine image uses exact source representatives when
symbolic factoring cannot separate its kernel directions. Tests compare
the support with explicit images and carry it through a later affine
change and observation. The scan checks the work and representation
budgets. A larger coupled image still returns unresolved when the scan
cannot fit.

### Exact positions in a unit interval

The Floor can address an integer position by its zero-based rank divided
by the number of retained positions. The address records its numerator,
denominator, and a digest of the declared state space and exclusions.
Decoding checks that scope before selecting a position. Rank is computed
from exact prefix counts. Selection in a full product uses mixed-radix
division. With exclusions it bisects the candidate coordinates, using
the retained population of each slice to decide where the rank falls.
The solver represented `10**360` states and recovered a position near the
end without enumerating the product. A smaller case agreed with every
explicitly enumerated retained position, including disconnected axes.

Rescaling the address leaves the information needed to identify a position
unchanged. It also leaves value and adjacency questions to the model of
legal motion. The Floor can use checked affine maps, interval arguments,
and discrete payoffs for those questions. Symbolic model checking uses
the same distinction between representing state sets and proving their
behavior over a transition relation.
[Burch et al., Symbolic Model Checking](https://doi.org/10.1016/0890-5401(92)90017-A).

The Floor can infer a coordinate map from exact paired observations. It
checks whether the source observations span the coordinate space, whether
every pair agrees, and whether the resulting map has integer coefficients.
It then checks target bounds and transports the requested computation over
the retained region. In one regression, four paired observations gave a
reflection, axis exchange and translation. The worker proved the payoff
correction for `10**70` positions and returned it through owner chat.
Inconsistent or insufficient observations leave calibration unresolved.
This result establishes the formula's scope under the fitted coordinate
model. It leaves physical predictions outside that model open.

A finite trace can request a model limited to states reachable from its
starting observation. The worker follows every observed successor and still
requires a consistent trial for every legal choice it reaches. It reports the
scope in the receipt. A missing trial in a disconnected part of the inventory
leaves the full-inventory request open. Moving an observed transition into that
part also leaves the reachable request open until the new choices are measured.

An open trace locates the nearest missing or inconsistent trial along observed
transitions with a single successor. The receipt includes the path to that
choice as a proposed observation. In a compound conversation, the same gap
stays attached to its originating input and reaches the reply without granting
completion to the underlying problem.

On the signed build at `cb0b1e3b9`, desktop chat delivered a checked two-state
model from a three-state inventory in 0.42 seconds with zero model generations.
Changing the trial then exposed a failure in the mixed reply. The specialist
found the unobserved action at the new destination, while the prose described
the earlier destination. The trace now carries the observed transition into
that gap. The desktop and recovery prompt builders set aside consumed formal
inputs only once the corresponding observation is present in the prompt.
An isolated composition test checks those exact messages. The repaired
mixed reply still needs a signed-app repeat.
If the language draft comes back unfinished, delivery can recover the
specialist's specific observation gap. A generic compute deferral has no
such authority over the draft.

A later trace can supply an earlier policy certificate. The checker rebuilds
the in-scope transitions from the current trials and verifies the certificate
against that model. An added observation outside the reachable scope can
change the trace hash while leaving the policy valid. A changed successor
forces a new proof. Conflicting trials leave the result open even with a prior
certificate.

The Floor can return the greatest common divisor of an integer polynomial's
values as one result. Its positive factors describe every valid modulus at
once. The all-zero polynomial admits every positive modulus. The same sparse
Newton grid used in discovery supplies the proof, subject to the request's
fuel and retained-point budgets. The owner worker proved a two-variable
example from five grid points and returned the claim through explicit chat.
An optional affine map binds each polynomial coordinate to shared integer
parameters. It can shift, reflect, scale, or couple input axes. Composing the
map before finding the divisor proves the claim only on its image. The worker
checked a product with fixed divisor 1 on the full lattice and 4 on a shifted,
coupled lattice. The receipt hashes distinguish the two domains.

The numbered solver now propagates forced outcomes in order of distance along
incoming action edges. Each resolved edge is visited once. A favorable choice
inherits the earliest verified result. A forced loss waits for all replies and
inherits the longest delay. The existing checker independently reconstructs
the optimal action sets from the reported values and distances. The previous
solver and the new one agreed on 100 seeded cyclic or incomplete graphs,
including their completion flags. In a local seven-run median, a 1,024-state
chain fell from 33.28 ms to 0.91 ms. A shallow 1,024-state cyclic graph with
ten choices per state went from 1.52 ms to 2.82 ms.

The 486-case combined Floor, finite abstraction and conversation suite passed.
A provenance follow-up now binds to the predicate actually being asked about,
so a conditional clause that mentions reaching a place no longer borrows the
previous answer's evidence. Work settlement preserves a direct desktop request
when there is no continuation hypothesis to remove. The desktop tests provide
the request reading explicitly and exercise the governed executor seam.
A separate owner-ingress test exercises registered web binding and retains
only the observed search results. The signed app was still on
`cb0b1e3b9` during this verification.

A request can give the observation worker a remaining resource budget and one
integer cost per probe. Each candidate first observation and each possible
follow-up must fit the same remaining budget. The worker minimizes the worst
remaining behavior count among the affordable choices. If every probe costs
too much, it returns the budget gap without claiming that the procedure was
learned. The registered worker tests both selection and budget exhaustion
with zero model generations.

A developmental comparison can seal an acquisition efficiency endpoint.
The design names the cost metric, the minimum reduction, the minimum number
of jointly solved tasks and the maximum tolerable rate of tasks lost to the
control. The scorer checks the paired costs on jointly solved tasks and
checks losses across every sealed trial. A controlled signed fixture passes
when both arms solve the same tasks at different costs. It fails when the
faster arm times out on enough tasks, even though it remains faster on the
tasks both arms solve. These are checks on the evaluator. Independent
campaign observations are still required to measure Aura's performance.

The affine transition worker can retain a coupled observation as exact
inequalities over its predecessor axes. It intersects each later reading
with that region and counts the intersection using the signed products
and bounded integer composition counter. A three-axis example with
`10^32 + 1` values per axis checked the sum, a later reflection and offset,
an excluded predecessor and a probe about one coordinate. It counted the
retained states and the probe outcomes without visiting individual points.
A later projection that would drop a coupled axis still needs a separate
distinct-image proof.

Orbit counting now keeps those measurements when testing a signed
coordinate transformation and counting its fixed points. A swap can
preserve the measured slice even when the original axis limits differ.
Changing the measurement from an unweighted sum to a weighted sum
can refute the same swap. The large signed-product example also checks
its orbit count after the reflection and offset. Separate checks compare
compressed cycle types against enumeration on a measured four-axis
slice and count reflection representatives on axes of width
`2 × 10^45 + 1`. Motions that cannot be lifted to the supported
coordinate transformations still leave the orbit count open.

Three-dimensional integer function plots now connect adjacent checked
grid samples. A cell with an undefined corner stays open in the surface.
The chart lets the user rotate and tilt the view, inspect every series
and read the exact data. Each axis has its own scale for a sampled
function. Chromium and WebKit rendered the checked surface at widths
of 390 and 860 pixels. The tests also checked a gap at zero, exact data
disclosure and fallback for malformed faces. The browser ran with
fixture chat markup and the production assets.

### Foreground availability and discovery retention

Signed-runtime telemetry measured two explicit full Python collections
holding Aura’s event loop, for 674 ms during worker recycle and for 836 ms
during periodic memory hygiene. Worker recycle now relies on confirmed
process exit to release the child’s memory. Periodic history maintenance
leaves collection to Python and the resource governor. Foreground
admission measures headroom after shedding workers and requests a
collection only if pressure remains. The resource governor reads process
and host memory and checkpoints SQLite from its maintenance worker.
It reports an unreadable memory observation as unknown. Automatic
collector pauses still need signed-runtime measurement.

The signed runtime repeatedly verified one already known polynomial
statement without retaining it as a discovery. The store used the
display sentence as a unique key, even though the user’s proof and the
autonomous proof had different scope and provenance. On a copy of the
runtime database, migration preserved the user’s record. The first cycle
retained the autonomous proof and skipped 548 recorded refutations.
The next cycle evaluated zero new candidates. SQLite integrity passed.
The replay used the archive alone, with belief writes disabled.

### Composition under an observed correspondence

The finite abstraction transfer worker can now compare two ordered programs
in their respective action vocabularies. A transfer first checks every
primitive transition against the retained source classes. The composition
check then compares the availability and final behavior class of each
complete program from every corresponding start. Unequal action sequences
can have the same effect. Reversing two operations can instead produce a
counterexample with the start and the two resulting classes. Programs that
cannot run anywhere leave the comparison unresolved.

The worker composes partial maps on behavior classes and uses repeated
squaring for repeated programs. One test compares a program repeated
`10^60 + 3` times with a single equivalent operation in the other
vocabulary. A separate test checks a change in availability. The receipt
binds both programs to the checked transition models and records the
scope and counterexample.

A checkpoint comparison can also verify the behavior class at the end
of every repeated block. It follows incoming transitions from the first
possible disagreement or common stop. Each class is visited at most once
regardless of the repetition count. In a four-state example the two
programs returned to the same endpoints after `10^60` blocks but diverged
at the first checkpoint. Equal transitions passed over the same number
of blocks. Additional tests checked later unavailability. Checkpoints
are block boundaries. Observations within a block and live instrument
acquisition require their own evidence.

The signed desktop runtime at `7b9e7d10b` checked both composition cases
through owner chat. The long repetition was equivalent on all four starts
in 1.89 seconds. Reordering the operations produced a counterexample in
0.39 seconds. The same runtime checked affine calibration over `10^64`
retained positions and recovered the point at ordinal 2 of 5. Each reply
replayed from the same delivery, with zero foreground model generations.

The same signed process also answered an ordinary workshop question about
three equal ribbon rolls, each 5 to 7 metres long. It calculated that one
roll remains after using two. It explained why six metres cannot be
guaranteed and gave practical packing and labeling advice. The response
completed in 206.34 seconds and replayed under the same turn ID. The live
contract recorded the full mind path, one foreground generation, and
`unproven_runtime_output`. It did not establish that a native computation
supplied the number or that all of the surrounding advice was verified.

When a calibration is consistent but incomplete, the Floor now searches for
a retained source position outside the affine span of the known pairs. Its
receipt can name a source position and the target coordinates still needed.
One test excludes every informative corner and finds an interior position.
Adding the observation at that position completes calibration and proves the
transport over its ten retained positions. When the remaining support gives
no useful witness within the proof budget, the result stays open.

An observed transition can now identify a state that was absent from the
initial inventory. The finite trace worker carries the known path to that
state and requests its description before issuing a certificate. A second
worker call completes the model when the state has been observed and all
observed choices in scope are settled. A test supplies a frontier identity
in a trial, then provides its terminal reading and verifies the resulting
policy. Automatic access to the instrument that can take that reading
remains outside this proof.

The signed desktop runtime at `fa762504d` delivered that open observation
and its checked continuation through owner chat in 0.23 and 0.30 seconds.
Both deliveries replayed from their original turn IDs with zero foreground
model generations. The same runtime served the preview, source and icon
of a saved Work entry. An unknown Work ID returned HTTP 404. The signed
launcher verified the loaded source revision and reported its older bundle
manifest separately.

Screen pursuit now retains a standing action preference from directly
attributed progress. It updates or withdraws the preference when a fresh
outcome contradicts it, the reading becomes unmeasurable, or the action
leaves the available set. The native per-move decision still uses current
forecasts and action authority. Retained prose cannot restore an executable
strategy on a fresh pursuit.

A resettable observation port can also report a partial set of visible
controls and explicitly reject a proposed action. Aura tests the local
candidates, follows measured transitions and can replay a successful
route even when the complete vocabulary is unknown. The route receipt
and the unresolved model remain distinct. Tests cover a rejected control,
a second control discovered at a later state, and a goal reached twice.
A separate native-ingress test exercises the same path in a simulator.
A live instrument still needs an independently scoped observation and
action adapter.

### Verified outcome classes and endgame scaling

An address recovers a state within the domain it describes. An outcome
certificate also needs complete legal successors, terminal results, and the
side that chooses each action. To prove a forced terminal result, a strategy
must reduce the remaining distance on every allowed reply. A closed quotient
can cover a large family and still yield a legal move in each concrete state.

The numbered board solver now excludes entire address prefixes when a
rule-preserving geometry maps the first ordered placement coordinate
earlier. The normal orbit check still handles the surviving placements,
including identical kinds and transformations that exchange sides. The
compiled result crosses into Python as packed bytes. Both mechanisms apply
to a declared board family. Both operate within the original address space.

The independent chess ladder is an evaluator for this shared solver. It
enumerates legal reference placements with python-chess and compares
outcome signs against local Syzygy files only after Aura has completed the
material class. The engine supplies its own transitions and outcomes.
Record wall time, peak whole-process RSS, raw and packed result size, the
reference hashes, and whether coverage was exhaustive or a seeded sample.

The board tests begin with empty game history, a zero halfmove count, and
cleared castling and en passant rights. Those restrictions matter. The live
game adapter still has to account for the side to move, move rights, draw
clocks and repetition claims before it can apply an ending. The pilot
recovers a directional piece's initial move from its declared home row
when that row cannot be re-entered and the opposing material cannot use an
in-passing option. A position with unknown or conflicting rights cannot be
assigned that outcome by the runtime lookup.

Use the FIDE rules for full-game semantics and retain Hurd's formally
verified pawnless model and Syzygy's tablebases as separate reference
points. A WDL comparison checks outcome signs in the declared scope.
A distance-to-mate proof cannot be inferred from a match to Syzygy's
distance-to-zero metric.

- [FIDE Laws of Chess](https://handbook.fide.com/chapter/e012023)
- [Hurd, Formal Verification of Chess Endgame Databases](https://www.cs.ox.ac.uk/techreports/oucl/RR-05-02.pdf#page=92)
- [Lichess, 7-piece Syzygy tablebases](https://lichess.org/@/lichess/blog/7-piece-syzygy-tablebases-are-complete/W3WeMyQA)

On 16 December 2026, the three-piece runs covered every legal placement
and side to move within the stated scope.

| Material | Reference positions | Baseline disagreements | Candidate disagreements |
| --- | ---: | ---: | ---: |
| King and queen against king | 368,452 | 0 | 0 |
| King and rook against king | 399,112 | 0 | 0 |
| King and pawn against king | 331,352 | 4,876 | 0 |

The first two classes kept identical full value-array digests. The pawn
class exposed missing initial move rights and was rerun against the same
reference after correcting the rule representation. Queen against rook
remained incomplete at the 160-second solver budget. It produced zero valid
reference comparisons in that run. Whole-process peak RSS on that attempt
was 256 MB, compared with 830 MB on a 45-second baseline attempt. These are
measurements of separate incomplete attempts. The differing budgets do not
establish a runtime speedup. The receipt retains both estimates and all
reference file hashes. [Endgame ladder receipt](evidence/F25_ENDGAME_LADDER_2026-12-16.json)

The extended queen-against-rook run completed in 261.828 seconds. It used
348 MB peak RSS and retained a packed table of 7,980,114 bytes. The
recorded sample seed selected 100,000 address slots, of which 59,029
were legal positions. All 59,029 outcome signs matched Syzygy.

A second build reproduced the full table's SHA-256 in 162.833 seconds.
The [independent validation](evidence/F25_ENDGAME_LADDER_2026-12-16_FATHOM)
then checked all 19,733,336 legal placements and sides to move in this
four-piece scope using Fathom's Syzygy probe. It found zero differences
and zero missing probes. Fathom's separate legal-move implementation also
checked the distance-to-mate recurrence on every one of 325,866,148
legal transitions in that class, plus 9,360,880 transitions in the
queen and rook capture subsidiaries. It found zero violations. Strictly
decreasing mate distances rule out unsupported cyclic wins in this
position model. The verified partition has 15,926,448 forced White wins,
3,107,224 forced Black wins and 699,664 draws. The longest forced mate in
either direction takes 70 plies. From a zero clock and empty history, the
winning strategy decreases its distance at every ply, so it finishes before
a 50-move claim and avoids repetitions along the forced line. [Fathom reference revision](https://github.com/jdart1/Fathom/tree/c9c6fef0dddc05d2e242c183acf5833149ab676d)

The reference programs are separate from the solver. Build each with
`clang -O3 -pthread -I Fathom/src <source.c> -o <program>`. The outcome
program takes the Syzygy data directory and the little-endian signed
16-bit value array for queen against rook. The distance program takes
the same data directory followed by the arrays for king against black
rook and king, white queen and king against king, then queen against rook.
For bishop and knight against king, pass `KBNvK` after the value-array
path to the outcome program. This class finished in 347.393 seconds with
359 MB peak RSS. A repeat produced the same value-array hash. All
24,536,088 legal placements and sides to move matched Fathom, with no
missing probes or cursed results. Aura's array gave 22,010,352 White wins
and 2,525,736 draws. The longest computed mate was 66 plies. This second
reference check verifies outcome signs. A separate recurrence check then
verified every distance across 272,993,672 moves in the four-piece class
and 7,556,952 moves in its capture closure, with zero missing or wrong
edges.

The same solver finished a five-piece class on a 5×5 board in 11.132
seconds using 149 MB peak process RSS. The independent C checker
verified all 3,176,596 legal placements and 24,178,632 legal moves for
king and two rooks against king and knight, plus every capture subsidiary.
There were zero missing or wrong edges. The C checker uses Fathom's legal
move generator on the stated rectangle, excluding moves outside it.
On a 6×6 board the same material finished in 115.587 seconds using
629 MB peak process RSS. The checker verified all 26,251,752 legal
placements and 270,892,096 moves, plus the capture subsidiaries. It found
zero missing or wrong edges. The longest forced mate in either direction
took 44 plies on 5×5 and 58 on 6×6. A deliberately changed rook-table
entry produced a failed recurrence check. The first 7×7 run reached its
600-second solver budget in 601.514 seconds at 2.89 GB peak RSS. It
produced no verified result for the requested material class.
The compiled solver now restores royal locations and position hashes
while installing occupied cells, and reuses that same list to generate
legal moves. In an interleaved repeat of the 5×5 solve, the two earlier
build runs took 16.153 and 13.867 seconds. The two revised build runs took
9.749 and 9.171 seconds. All four value arrays were byte-identical.

A timed-out 7×7 repeat preserved five solved capture dependencies and
returned the requested class as open. The independent checker verified
every placement and move in those dependencies. Peak process RSS was
1.39 GB on that attempt. The next run started from the verified dependency
arrays after checking their sizes, rule identifiers and hashes.
That run finished the 7×7 five-piece class at 549.914 seconds and
1.41 GB peak process RSS. The independent checker verified outcomes and
mate distances at all 146,880,032 legal placements through all
1,896,112,912 moves in the class, plus every move in its capture closure.
There were zero missing transitions or recurrence violations.

Parallel batches read completed distances and then install their results.
Answers found in the current pass cannot influence another decision in
that pass. The solver took 173.754 seconds with one worker and 84.865
seconds with four workers on the measured 6×6 run. Both reproduced the
independently checked value-array hash. Completed values can also pass
directly from Rust to Python in a read-only buffer, without a second
full-sized allocation.

Run the checker as `check_board_family SYZYGY_DIR WIDTH HEIGHT MATERIAL ARRAY ...`
with one material and array pair for the main class and for each class in
its capture closure. The material string spells each side's pieces in
address order. For example, bishop, king and knight against king is
`BKNvK`. Arrays use little-endian signed 16-bit values on the host used
for these runs.

On the full 8×8 board, king and three queens against king finished in
196.608 seconds with 4.69 GB peak solver RSS. The checker verified every
outcome and distance recurrence across 172,709,168 legal placements and
2,563,595,720 moves in the class, plus its capture closure. It found zero
missing transitions or recurrence violations. A separate Syzygy comparison
matched the outcome in all 23,206 legal placements from a seeded sample
of 300,000 raw addresses. The first C checker run counted out-of-order
slots for three identical pieces. The corrected checker compares each
piece with the lowest later identical slot and rechecked the original
array without changing the solve.

A separate 8×8 class, king and two rooks against king and knight,
completed its five capture dependencies. Its memory watchdog stopped
the full solve as available host memory dropped to the 8 GiB floor.
The dependency arrays were retained with their rule identifiers and
value hashes. The independent C checker accepted all 35,144,644 legal
dependency placements and 461,178,416 moves, with zero missing or wrong
recurrences. The main class remained open on that attempt.

The solver now stores only the first-coordinate blocks needed by the
checked geometric orbits during retrograde passes. It restores stable
external addresses after solving. In a 6×6 replay the complete value
array matched the earlier independent check byte for byte. The replay
took 42.872 seconds at 373 MB peak process RSS with four workers.
The compact 8×8 replay resumed from the same five checked dependencies.
The host crossed the memory floor again, at 532 MB worker RSS at the
time of the stop. The replay produced no main-class array.

The next guarded replay finished the 8×8 rooks-versus-knight class.
It took 1,381.667 seconds with four workers and peaked at 5.66 GB RSS,
including the dense export. The independent checker verified 630,545,256
legal placements through 9,711,368,576 legal moves in the main class.
The five capture dependencies also passed, yielding zero missing
transitions or recurrence violations across the complete checked closure.

The solver now stores unsettled positions as bits over its admitted
blocks. A batch reconstructs addresses as needed. Native dependency buffers
share the same backing allocation across solves and live lookups. A 6×6
replay with both changes produced the previously verified array hash in
38.418 seconds at 365 MB peak RSS. The two measurements ran under
different host loads.

Compact endings can keep their indexed blocks from the solver through
retention, reload and live lookup. They distinguish an unlisted address
from a draw and share their immutable values when used as dependencies.
The compact 6×6 replay stored 40,310,784 bytes for the main table, down
from 241,864,704 for the legacy layout. It took 37.990 seconds at 72.6 MB
peak solver RSS. Streaming the legacy address order in bounded chunks
reproduced the independently verified hash in another 3.048 seconds.
The full-size compact replay then reproduced the independently accepted
rooks-versus-knight array hash. It kept 671,088,640 bytes for the main
table and peaked at 1.11 GB solver RSS. Solving took 727.732 seconds in
that run. Its bounded hash replay took another 20.365 seconds. The older
dense run peaked at 5.66 GB. Background load changed between runs.

The next native index ranks only nonoverlapping placements and orders
identical pieces within their groups. The 6×6 indexed array shrank to
15,079,680 bytes and reproduced the same independently checked hash.
The solver can also use this reversible index during the passes and in
the frontier, with an explicit working-storage budget for wider addresses.
A standard-size board with six exchangeable immobile tokens then checked
all 149,948,736 placements, exactly \(2\binom{64}{6}\), from a raw address
space of 137,438,953,472 slots. This benchmark exercises addressing and
terminal classification. Its rules admit zero moves.

Retrograde workers now turn their own frontier indices directly into
placements. An edge to an unlisted placement leaves the proof open. In a
four-worker comparison on the 6×6 rooks-versus-knight class, elapsed times
were 38.628 and 40.611 seconds before the change and 34.937 and 36.718
seconds after it. CPU time rose from 121.764–125.958 to 124.302–131.374
seconds while a separate proof ran on the host. All four runs produced the
same 15,079,680-byte table, with SHA-256
`ac68a3795fa63ec7812396768a98808cccbaecfc6ac5818b363e28e4a9fcc323`.

On 16 December the six-piece run completed the full 8×8 king-and-four-queens
against king placement class. It listed 2,352,867,384 legal states under
its model, closed every outgoing transition and retained a 1,405,769,400-byte
indexed proof. It took 436.263 seconds and peaked at 1.57 GB of process
RSS. Four capture dependencies were read from checksummed disk pages.
Independent Syzygy comparison agreed at all 14,273 legal sampled positions.
Independent move generation and distance recurrence agreed across the
48,549 outgoing edges in its separate subset of that sample. The fresh
gameplay loader reopened the file, admitted it to the board search and
matched a further 490 legal sampled positions. That process peaked at
52.35 MB. See the [receipts](evidence/F25_ENDGAME_LADDER_2026-12-16.json).

The desktop's saved board record held fourteen older proofs, one
two-piece and thirteen three-piece. None matched the current learned
rules at the time of the read. Both large tables were published to the
durable indexed proof catalogue and reopened from a fresh process under
their checked reference rules. The learned desktop record kept both out.
Its two royal kinds had different learned move sets, including one with
only six confirmed movement directions where the reference had eight.
A supplementary five-piece class with two queens against a knight
agreed with Syzygy at 17,953 legal sampled placements and joined the
same scoped catalogue. Progressive practice starts from small material,
advances from completed tiers and prioritizes positions observed in play
or retained as search gaps. An exhausted attempt leaves a class open
and allows other candidates to proceed. Between practice rounds, the
curriculum checks the catalogue revision for its rule scope. It reopens
eligible proofs after an atomic publication and keeps the open pages
across unchanged rounds. A regression publishes a five-piece proof
between two rounds and checks that the next round advances the curriculum.

On 17 December the guarded king-and-three-queens versus king-and-knight run
completed 39 passes over 9,640,732,816 legal placements. It used four workers,
took 12,331.603 seconds and peaked at 6.32 GB RSS. The 5,623,077,600-byte table
agreed with Syzygy on 13,442 legal sampled positions and satisfied the distance
recurrence across 57,364 sampled outgoing edges. Aura retained the indexed
table under its reference rules. A fresh process opened it for board search,
matched all 774 further legal samples and rejected a changed rule scope.
This closes the material class with transient rights and draw history cleared.
[Solver, review and retention receipt](evidence/F25_SIX_PIECE_INDEXED_ENDING_2026-12-17.json).

Larger solves can reopen a retained indexed or dense capture dependency by
its exact rule scope and material. The dependency supplies values to the
native retrograde solver through its authenticated pages. In a bounded
three-piece solve, reusing the saved two-piece table eliminated its second
solve and produced the same result bytes as starting with an empty catalogue.
A changed rule scope caused the dependency to be solved again.

The finite outcome worker can also combine several checked source regions
in a larger observed transition graph. It replays each source proof, drops
old values whose dependencies change, and counts overlapping classes once.
The new certificate includes a policy for the expanded world and can serve
as a source in the next solve. Seven successive test expansions agreed
with full solves on every state's outcome, distance, and optimal actions.
The last reused 522 of 523 states across 153 classes and solved one new
class. Certificate checking and quotient construction cost more than the
full solve in this small test. This path still reads an explicitly supplied
finite transition model. To replay a composition, supply its
`composition_receipt`, source proofs and target to the same worker. Replay
checks the source obligations, class correspondence, distinct coverage and
target policy without running another outcome search. A recomputed digest
does not make an altered coverage count pass.

The partition check now calculates each state's signature once and
compares it with the retained signature of its representative. In a
4,097-state synthetic graph with two classes and eight named choices per
nonterminal state, 24 paired local runs reduced median checking time from
5.828 to 3.426 ms for labeled behavior and from 2.204 to 1.279 ms for
outcomes. These measurements cover the partition check only.

For guarded affine regions, the symbolic worker can import witnesses from
several verified strategies. It reuses a contradiction only when the new
obligation still includes every premise the contradiction used. New
interactions get their own obligations. One two-stage test joined proofs
for two independent starting coordinates with 10¹² values each and
checked a cross-coordinate update at the handoff. The certificate covered
10²⁴ initial configurations without visiting any individually.
Thirty-four of 36 obligations reused witnesses. Fresh witness searches
fell from 35 to two. A new opposing move that could stall still left the
strategy unproved.
In a separate six-stage ladder, the output proof fed each following solve.
The final certificate covered 10⁷² initial configurations and reused
198 of 200 obligations. Fresh witness searches fell from 193 to two at that
stage. Every stage replayed against its own rules and agreed with a fresh
proof on the available policy. These counts describe the declared affine
family and search calls. They give neither a raw compute speedup nor a
coverage claim for a board game.

On signed revision `d7a951dcd`, chat accepted a typed proof for 10²⁴
starting configurations in 1.106 seconds and left the version with a
stalling reply unresolved in 0.502 seconds. Aura returned the same
unresolved conclusion in 2.632 seconds when it read the problem from a
file. Each response replayed from the
delivery journal with zero model generation. This last probe exercises
the authority transaction that had failed under cross-loop contention
on the preceding signed build.
Once the conversation lane reported ready, three more turns returned
the finite composition, the symbolic proof from a file, and the refused
symbolic proof from a file in 4.482, 3.749, and 2.597 seconds.
[Signed receipts](evidence/F25_SIGNED_COMPOUNDING_PROOFS_2026-12-18.json)

Between games, Aura can choose among eligible material classes by their
potential reuse in the next tier. Observed demand and prior attempts still
inform the choice. The reuse score counts distinct downstream classes
with a declared transition into the candidate and divides by its exact
unconstrained placement count. Legality can lower the actual coverage, and
the placement count is only a proxy for the cost of the solve.

Foreground play and retrograde search share the same table address code.
On boards with occupancy masks, a simple capture projects the changed
bits into its dependency lookup. After the first pass has checked all
outgoing edges, a position can settle as soon as it reaches a winning child
at the current distance. On the 5×5 three-queens-versus-knight test, both
runs counted 15,538,192 legal placements, completed 19 passes and produced
the same table hash. Elapsed times were 2.628 and 2.644 seconds. This pair
did not establish a speed gain.

For symbolic state spaces, guarded affine transitions can test a joint
relationship between several relative coordinates. Pullback under each move
retains exactly the observations needed to decide those guards. In the
obstruction test only eighteen states represent all three position layers
with coordinates as large as \(4\cdot 2^{180}\). The result agrees with an
exhaustive small board.

The affine image counter can collapse independently variable inputs that
have proportional effects across all output coordinates. It keeps the
weighted sum support, including holes when they can be counted, and passes
the resulting coordinate frame to later transformations and observations.
An overlap test represents \(10^{140}\) input placements with one retained
representative per distinct output. When input steps instead transfer
integer units between balance rows, the counter uses feasible circuit
moves to pick a single representative. A test with two circuits sharing
an input counts the images of \(10^{150}\) placements, and exhaustive small
tests check the retained images individually. This uses [residual circulation and cycle decomposition](https://courses.csail.mit.edu/6.854/21/Scribe/s10-minCostFlowAlg/s10-minCostFlowAlg.html).

Counterexample-guided outcome refinement also
checks a supplied partition, splits it on terminal, owner or successor
differences, and records the open witness if it stops before closure.
Board practice applies the same refinement to genuine position and
history graphs. Starting from material and side to move, it keeps the
concrete positions and histories that force a split. Saved tactical
policies are independently replayed against current transitions and
history before suggesting a move during practice or foreground play.
The foreground path leaves fresh proof work to practice. The native
search also preserves a proved draw when an available successor holds
it. Proofs that assumed speculative moves stay out of gameplay and
outcome teaching until those rules are supported.
Verified outcome labels enter rehearsal through the same position and
history checks. Candidate weights still need to pass the existing play
comparison. In a paired offline test, fitting on exact outcomes from
five material classes preserved the optimal outcome on 160 of 160
choice-sensitive positions in a held-out class. The existing prior
preserved 159, and a fit using shallow-search labels preserved 157. All
three preserved 240 of 240 in a uniform sample. The result establishes
that verified outcomes can teach the approximate evaluator. The small
gap on the choice-sensitive sample does not establish a general strength
gain. No experimental weights were promoted.

Terminal listing can stop at the first legal move when the rules do not
make captures mandatory. Retrograde passes still check every legal
successor. In a paired fixed-time listing test, throughput rose from
5.57–5.67 million to 10.33–10.71 million positions per CPU second. Both
implementations produced the same completed table hash in a separate
5×5 replay. The throughput comparison measures listing alone.

Practice sizes its proof allocation from current memory headroom and
charges completed capture tables against the same allowance. A requested
practice window can fund longer proof rounds and caps their deadline.
Starting a foreground game cancels the native work before it can
publish an answer from an incomplete pass. Complete compatible capture
proofs survive the next refresh of the board record.
Exhausted candidates keep their attempt counts across restarts and board
refreshes. The native control reports its current phase, the placements
listed and the passes begun. A threaded check observed the listing
advance and verified that cancellation returned no partial proof.

Forward search now returns the starting move selected by proof replay.
A candidate whose replay exhausts its budget exposes no verified move.
A search disproof without checked terminal evidence stays open.

The finite non-loss checker independently verifies a selected move at
each friendly decision and every response at each opposing decision.
Two verified bounds on the same start can establish a draw. The guarded
product solver can lift a defensive invariant across the full coordinate
classes. A bounded board adapter enumerates reachable states with exact
position keys, carries real moves through the history solver, and returns
the covered actions in board coordinates. It leaves a concrete open move
when the position budget is exhausted.

The finite outcome worker can test subsets of supplied observed features
in increasing cardinality. It keeps counterexamples to rejected
projections and checks successor classes before solving a candidate.
The proof recovers legal actions in the original states. The minimum
applies to the supplied features and complete finite transition model.
When a later observation changes a declared rule, the proof worker
follows reverse dependencies from the change. The unaffected classes
supply checked boundary outcomes and distances. Current legal actions
are recovered from the revised model, including renamed actions.

The distinct-placement worker can count orbits under supplied slot
permutations. It checks preservation of an ordered anchor relation before
counting fixed placements by cycle length. The six-piece example with three
exchangeable pieces and two separated royal anchors has 462 anchor classes
and 2,014,955,040 placement classes when either side may move. This is a
count for the stated geometry and separation rule. The remaining legality,
history, and strategic predicates require their own checks. The native
board solver still uses its existing address layout.

The full-space target includes all reachable positions under the full rules
and all history distinctions that can change the result. A checked
strategy must lift to legal moves in those positions. Exactness here
covers the stated endgame classes and move-rights scope. Full initial-position
chess, the remaining full-size material classes and all-position
history-aware play remain open.

The native `finite history game` worker includes an exact move clock and
an occurrence count for each still-relevant position. The supplied rule
set can define when a side may elect a draw, when announcing a move can
qualify for a claim, and when a draw is automatic. Clock and repetition
resets are separate transition properties. A supplied terminal result has
priority after a move. A state budget leaves any incomplete traversal
explicitly unresolved. The owner-chat regression delivered the checked
draw claim through a native problem attachment. The same result also
passed as supporting evidence for a practical question. This proof covers
the histories reachable in the supplied transition graph.

The whole-mind curriculum path now reads strict comparisons on a shared
dimension and proves an extreme by checking the resulting partial order.
Cycles and multiple admissible extremes stay open. A fresh seeded batch
of 64 age-ordering requests was exactly correct on every case in the
isolated runtime. This batch varied the items and comparison order within
one task family. A separate seeded batch of 64 requests to implement pure
list reductions passed every grader case through the same isolated path.
The compiler builds a bound Python syntax tree for the requested operation.
The independently executed grader checks functions on held-out integer
inputs. Both families are narrow, and this result covers the supplied
operations and contracts. Fact retrieval still requires its own evidence.

Repetition counts are retained only for states reachable before a
repetition reset. In a 16-stage routing problem with 65,536 complete
routes, this preserved the exact result in 49 history states. The tests
also exercise a reachable return, where prior occurrences still allow a
claim, and a declared reset, where earlier occurrences cease to count.

The shared [product-game backend](../core/cognition/finite_product_game.py)
takes a checked finite game and declares how each action transforms
additional modular coordinates. An action can permute equal-sized axes,
reflect them and translate them. Its availability, owner and terminal
value are determined by the base game alone. For any starting address,
projection maps all available actions and their successors to the same
base game. This gives a proof over the whole product once the smaller
game has been checked.

A three-state instrument experiment proved outcomes and legal policy for
\(3\times10^{44}\) addresses. It decoded a selected address, applied
opposite signed shifts on two axes and checked the result at the returned
address. A retained certificate can be rechecked without solving the base
game again. Composed operations use squaring, including a two-action cycle
repeated \(10^{40}+7\) times and a signed rotation repeated
\(10^{45}+3\) times in the tests. Transferring those savings to an arbitrary
game requires proving the analogous projection for that game's actual
legal choices.

Modular guards let a coordinate affect which actions are available. The
solver derives the smallest residue moduli within its representation that
preserve those guards through the declared shifts, reflections and axis
permutations. It propagates each modulus only to predecessors that can use
it. In a calibration example, five projected states cover
\(2\times10^{88}\) positions whose actions depend on parity. An independent
enumeration of a smaller instance matched the projected outcomes, distances
and policies. When separate phases read separate coordinates, the retained
moduli stay local to each phase. This avoids multiplying all coordinates
into every projected state. A projection above the state budget remains
unresolved.

Affine moves can also scale a coordinate or mix several coordinates. The
solver checks that each coefficient respects the periods of the input and
output axes. A coefficient of two feeding an output guarded modulo four
requires only parity of that input. One coupled experiment uses nine
projected states to determine the outcomes of all \(2\times2^{200}\)
addresses, including the exact population of each outcome. The same maps
compose an affine move repeated \(10^{40}+1\) times into one exact map.

For integer Floor transitions that permute and sign coordinates, the cycle
lengths determine when the linear map returns to the identity. One full
period then acts as an exact translation. The Floor multiplies that drift
and composes the remaining steps. A test combines a signed rotation and a
three-coordinate cycle with drift, repeated \(12\times10^{100}+7\) times.
The same checked map advances all 32 starting points and retains exactly
eight after two coordinate readings. The map agreed with repeated squaring
while using 222 charged units instead of 9,356 in this example.

Linear guards can observe a relationship between coordinates directly.
The solver closes the group of observed linear forms under each move's
pullback. Their common kernel partitions the coordinates into classes
of equal size, within which every guard and successor class agrees.
An alignment test over \(3\times2^{300}\) positions uses 129 projected
states. In the active phase, comparing the difference of two coordinates
modulo 64 uses 64 classes, where keeping both residues separately would
require 4,096. A smaller test independently computes the required moves
and verifies the optimal policy at every starting point.

The native `distinct placements` worker counts and reversibly addresses
exclusive slots shared by groups of exchangeable items. It draws each
group from the slots left by earlier groups and uses the exact binomial
counts as mixed radices. The board's Python fallback uses the grouped
enumerator. It visits each distinct nonoverlapping placement once before
applying the rules for legal play. The address tests check the entire
small placement space and a scoped round trip in a domain with
\(10^{44}\) slots. The count covers placements. It establishes a game
value only when a separate transition proof supplies one.

The native `finite abstraction transfer` worker can also reuse a checked
outcome certificate across two observed worlds, with `outcome_only` set.
It derives common classes by refining the two graphs together, checking
owners, terminal values and successor classes. The retained outcome proof
supplies the result and the target transitions supply the local actions.
An intake-and-audit workflow transferred to a navigation problem with
different observations and different action labels. Adding an escape loop
to the target's opposing state invalidated the correspondence. This mode
checks outcomes and strategies. The separate operation correspondence
still checks whether named operations compose the same way.


The [symbolic strategy worker](../core/cognition/symbolic_strategy.py)
checks a guarded affine integer model, the initial family, and the
invariant it should preserve. It chooses guarded actions that preserve the
invariant and covers every declared reply on the opposing side. A win
also requires progress in a nonnegative lexicographic rank and a winning
terminal result. A non-loss certificate admits indefinite play. The
checker rebuilds each obligation and verifies exact rational multipliers
that rule out an integer violation. An unproved obligation leaves the
claim open.

The [signed-app trial](evidence/F25_SIGNED_SYMBOLIC_STRATEGY_2026-12-17.json)
checked 50 obligations for a queue and review protocol covering
\(10^{90}\) initial configurations. It visited zero individual states.
Adding an opposing stall or removing a reply that an initial position
needed left the claim unresolved. All three replies replayed durably
through owner chat with zero model generations. The protocol supplied
the affine rank and complete legal action rules.

A [second signed trial](evidence/F25_SIGNED_SYMBOLIC_RANK_DISCOVERY_2026-12-17.json)
omitted the rank. The worker found an order for the two coordinates and
derived decreasing control phases where the coordinates stayed equal.
The resulting strategy again covered the whole initial family. The
search tests bounded signed-coordinate templates. A reflected-coordinate
test independently checked the opposite sign. Failed templates leave the
strategy open.

The [region probe replay](evidence/F25_SUPPLIED_REGION_PROBES_2026-12-17.json)
covered 11,967,880 locally legal three- and four-piece placements across the
supplied board variants. Its independent reference check matched legality,
legal moves and WDL for 9,249 sampled 8×8 positions. A [separate four-piece
sample](evidence/F25_SUPPLIED_FOUR_PIECE_MOVE_SAMPLE_2026-12-17.json)
checked 26,000 standard board addresses. All 15,307 legal positions agreed
on their noncapture successors, 5,954 capture boundaries matched the
reference, and 6,558 reflected outcomes agreed. The finite probe
checker still examines concrete region members. The guarded affine worker
establishes an algebraic result for its declared rules. Automatically
compiling actual board legality, rights and history into a complete
region proof remains open.

A [signed compound conversation](evidence/F25_SIGNED_COMPOUND_SOURCE_REPLY_2026-12-17.json)
read two files, solved an integer maximum and a unit conversion, and
delivered the exact findings with a practical explanation. The Floor
supplied both reflected witnesses for the optimum. The reply carried
the integer domain and identified that the files supplied no measured
link to staffing. When the first file had no path, the same ingress
returned the missing argument in 0.508 seconds. All three outcomes were
recoverable by the original delivery identifier. The conversational
reply took 84.327 seconds and its overall authority remained unproven.

[Two further signed requests](evidence/F25_SIGNED_BOUND_READING_2026-12-17.json)
combined ordinary reads and checked computation with conversational
questions. The original delivery identifiers recovered both replies.
The model received bounded source material and its attribution after
native execution. The mixed request returned the correct facts on a
repairable-draft path. End-to-end authority remains open.

The [scaled window trial](evidence/F25_SIGNED_SCALED_GROUNDING_2026-12-17.json)
read a foreground slider set to 4.125. Scaling by eight produced the exact
integer 33 and identified the supplied state in 0.299 seconds. Scaling by
ten enclosed the reading in [41, 42] and left overlapping states open.
Each result was durable and required zero generations.

Finite time queries for destinations within a horizon now retain the earliest
possible step for every result. A second check uses the original model's
edges to verify the time assignments. Every state reported after step zero
needs a predecessor one step earlier, and every edge from a state reached
before the horizon must lead to a reported state within one more step.
The result covers possible paths in the supplied model. Adversarial
guarantees use the strategy solver. The chat response can plot the
cumulative counts at up to 128 checked steps while the receipt keeps every
first arrival.

## Dependent lookup arguments from sources

A follow-up lookup can take a name from a previous lookup. The
[source reader](../core/search/who_it_was.py) checks that two identified
pages directly state the claim with that name. A parser locates names and
clauses, and a literal clause check decides what can pass into the next
argument. The earlier path used an entailment model's score to choose the
name. Reported speech, conflicting names, URL aliases, and unattributed
excerpts now leave the dependent question unresolved. This check covers
direct statements. Paraphrases, ambiguous or partial names, and whether a
page's assertion is true remain outside its scope.

Numeric settings in desktop apps now use an observed label or prior
outcomes for the same application and setting. Embedding similarity
between labels or between earlier settings cannot choose a numeric edit.
A request that supplies neither a matching label nor applicable history
leaves the setting unresolved. The action still requires the existing
desktop focus and read-back checks. [Setting controls](../core/skills/screen_pursuit_a_setting.py)
