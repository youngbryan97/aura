# From the Structural Rosetta Stone to checked transfer

<!-- reader-navigation:start -->
> Aura tests ways of doing more work on hard questions. It can check a proposed answer with a program, or use a learned representation to work out the steps.
>
> Doing extra work takes time. Compare answers on fresh problems to see when the extra work earns that time. On a difficult delivery plan, check whether the routes satisfy the constraints and whether the software can say when the answer is uncertain.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#reasoning) · [Terms and examples](VARIABLES_EXPLAINED.md#reasoning) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#reasoning)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura can take a strategy proved in one observed finite world, find how a
second world's action and observation names correspond, and check the
strategy again in the second world. This work tests when shared structure
is enough to carry a result across different labels.

## What the original experiment showed

The standalone Structural Rosetta Stone lab tried to match representations
using the relationships between their elements. A local replay passed all
11 tests. Its multilingual experiment used an authored 16-concept
inventory and small corpora. Swapping `fire` and `red` in the English and
Japanese distance matrices changed entries by at most
`2.22 × 10⁻¹⁶` and gave the same matching score across three seeds. The
grammar experiment started with paired vocabulary. The acoustic shapes and
the rigid anchor calibration were constructed for their respective tests.
These results locate a concrete ambiguity and show how an anchor can
resolve it under stated assumptions.
[Lab replay and limitations](F25_SYMBOLIC_REASONING_PLAN.md#compositional-correspondence-between-meanings-and-computations)

## What Aura added

Aura compares worlds that supply states, legal actions, observations and
outcomes. It groups states by the behavior the query needs to preserve and
then checks candidate maps between the two vocabularies. A second valid map
leaves the meaning unresolved. In a regression, two actions both reach the
same settled state. The evidence supports either translation until one
observed action pair fixes which is which. Changing a destination can
invalidate an earlier match even when the two action sets still look similar.
[Correspondence code](../core/cognition/finite_state_abstraction.py) ·
[Ambiguity and transfer tests](../tests/test_finite_state_abstraction.py)

After finding a map, Aura verifies the transferred policy against the
target's legal replies. It can also compare whole ordered programs across
the two vocabularies. Two programs can agree at the end and diverge at an
earlier checkpoint. The checker can compare these intermediate outcomes
and return a counterexample when the programs differ.
[Program composition](F25_SYMBOLIC_REASONING_PLAN.md#composition-under-an-observed-correspondence)

## Measured results

The ordinary mathematics reader now lowers supported bound calculations to
the same typed program used by the semantic learning work. It runs the
program through the existing Floor compiler and compares the result with
direct mathematical evaluation. Each solution set keeps its own constraints
before passing values to the next operation. The
[bridge checks](../tests/test_math_program_bridge.py) exercise different
wordings, solution sets with the same variable name, and operand order.
They do not establish coverage of unrestricted prose.

The correspondence checker can also carry a polynomial proof to renamed
coordinates and reordered equations. Coefficients, powers and the role of
the requested expression keep their meaning. The checker transports the
witness and the identity, then verifies them on the receiving equations.
Question continuation tries this with the derivation from the original
question. [Proof transfer tests](../tests/test_polynomial_proof_transfer.py)

| Case | What held |
|---|---|
| State representations in 30 generated worlds | Each 40-state world reduced to at most 10 classes. Outcomes, distances and optimal action sets agreed with an independent uncompressed solve in the tested worlds. [Fixture results](F25_SYMBOLIC_REASONING_PLAN.md#learning-state-representations-from-complete-transition-observations) |
| Renamed 128-state chain | Over 20 repetitions, fresh solving took a median 11.62 ms. Checking and transferring a retained proof took 1.54 ms. Both gave the same 127-move result. [Transfer comparison](F25_SYMBOLIC_REASONING_PLAN.md#compositional-correspondence-between-meanings-and-computations) |
| Ordered programs in signed owner chat | An equivalence check on four starts with `10^60 + 3` repetitions took 1.89 s. A reordered program returned a counterexample in 0.39 s. Both replies replayed with zero foreground model generations. [Signed composition record](F25_SYMBOLIC_REASONING_PLAN.md#composition-under-an-observed-correspondence) |
| Signed transfer check, 18 December | The app verified a scoped transfer and left a second request open when it named an unobserved action. Both replies were durably retrievable from their own sessions. [Signed receipt](evidence/F25_SIGNED_CONTROL_AND_CORRESPONDENCE_2026-12-18.json) |
| Composing retained proofs, 21 December | Seven successive expansions of supplied finite graphs agreed with fresh solves. The last reused 522 of 523 states. Checking certificates and building the reduced graph cost more than a fresh solve in that small trial. [Composition results](F25_SYMBOLIC_REASONING_PLAN.md#verified-outcome-classes-and-endgame-scaling) |

The checked results apply to the supplied rules and observations. Aura can
acquire some of these observations by acting in a supplied simulator. One
signed 20 December trial closed five behavior classes after 10 visits and
returned a checked policy. A control with a one-transition budget left the goal open. Acquiring
enough evidence to identify a new vocabulary and verify a strategy in an
unfamiliar live environment remains open.
[Signed acquisition trial](evidence/F25_SIGNED_OUTCOME_ACQUISITION_2026-12-20.json) ·
[Floor results](F25_SYMBOLIC_REASONING_PLAN.md#december-results)
