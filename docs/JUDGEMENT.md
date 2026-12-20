# Judgement: choosing well on the evidence she has

<!-- reader-navigation:start -->
> The architecture is the software that coordinates Aura’s conversations, memory, attention, and actions.
>
> Following information through the system explains how a component can change what you see or what the computer does. A stored correction can only affect a later answer if the reply uses the record that contains it.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#architecture) · [Terms and examples](VARIABLES_EXPLAINED.md#architecture) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#runtime)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Status: Design and evidence · 17 December 2026 · F25

Bryan has watched Aura make bad moves with, as it seemed, every reason in front of her to make good ones. At move
58 of her first game against Stockfish at full strength, in a level position, her small solver counted every move two
plies deep and put the move she was about to play six pawns below its best. Her deep search, after 0.0 s, called it
level, and the deep search is the part that decides. Stockfish's score went from level to more than five pawns for
itself.

Replayed in the lab, the case is not what it seemed. A fresh look of her deep search, on one thread or eleven, for 1 s
or 20 s, makes the same move for the same reason: it lets the rooks come off into an ending of bishops of one colour,
and it judges that ending about level (−0.7 at depth 48). Stockfish judges it lost by 6.4. The solver's six pawns came
from its own reading of the board area by area and only matched the loss by chance: nothing in her saw why the ending
was lost. Every part of her looked through the same judgement of where the line ends, and that judgement was wrong.

This page is about that failure: how a choice is made from evidence, what the research on judgement says, and what she
already has for it. Nothing here hands a choice to her language model. Every part named is code that can be measured.

## What the failure is

Bryan, 17 December 2026: "Sometimes it's not about computing the best judgement. Sometimes it's just about the logic
and reasoning and rationality and logistics behind making the best choice and trusting the evidence." And: "best
evidence should trump whoever gives it. A trustworthy person may tell you that the earth is 2000 years old. Your friend
who may not have a degree can provide you with tons of evidence it's 4 billion."

Her turn settles a disagreement by rank. The deep search is the referee: another part may propose a move, and the deep
search checks it at its own depth (`_checked` in `core/agency/playing_pieces_by_kind.py`). A claim that the move she
is about to play loses is not checked by anyone. Where the deep search had no time to look, its word still stands.

## What was measured

1,571 of her moves against Stockfish from 1 December to 17 December, in 52 games, each paired with what her parts said
before she moved and what Stockfish's own scores before and after say the move cost. Only positions Stockfish searched
16 plies or deeper, with the game not yet decided, are counted.

- 72 moves, 4.6 per cent, cost her a pawn or more. They hold 81 per cent of everything she lost: 53,417 of 66,336
  centipawns. Her games are lost on a few decisions.
- 36 of the 72 came with some warning from a part of her: the small solver putting her move a pawn or more below its
  best, her look changing its mind at a quarter of its depths or more, a share of the turn under 5 s, or a look under
  12 plies deep. Those 36 hold 27 per cent of what the 72 cost. The largest losses came with no warning at all.
- The same warnings came with 441 of her other 1,499 moves, so a warning alone marks a costly move about one time in
  thirteen, against one in twenty-two without it.
- How well each sign, read before the move, told a costly move apart (0.5 is chance): a shallow look 0.66, a short
  share of the turn 0.64, how often her look changed its mind 0.57, how far below the solver's best her move was 0.56.

Most of what she loses, then, she loses with all her parts agreeing and all of them wrong. Some she loses with a
warning she did not act on. The first is a fault of judgement; the second is a fault of how evidence is weighed. Both
are here.

## What the research says

**Brunswik's lens model.** A judge sees the world through several imperfect cues. How well the judge does
("achievement") depends on how well the weight the judge gives each cue matches how far that cue really tells the
outcome. Hammond carried it into the study of expert judgement ([lens model](https://sk.sagepub.com/ency/edvol/embed/medical/chpt/lens-model);
[Hammond's contributions](https://www.cambridge.org/core/product/identifier/S1930297500008780/type/journal_article)).
Her parts are her cues, and what each has told is in her record.

**Statistical prediction beats unaided expert judgement.** Meehl's review and Dawes's "robust beauty of improper linear
models" found simple weighted sums of the right cues beating clinicians, even with weights set by hand
([Dawes 1979](https://www.cmu.edu/dietrich/sds/docs/dawes/the-robust-beauty-of-improper-linear-models-in-decision-making.pdf);
[Meehl's contribution](https://pubmed.ncbi.nlm.nih.gov/16041780/)). A rule that reads all the signs every time beats
one that reads one sign or none.

**Intuition is learned only where the world is regular and the feedback is quick.** Kahneman and Klein agree that
expert intuition can be trusted where cues are stably linked to outcomes and the expert has had feedback to learn them,
and that feeling sure is no evidence of being right
([Conditions for intuitive expertise](https://pubmed.ncbi.nlm.nih.gov/19739881/)). A board is such a world. Her glance
is learned from her own longer looks (`core/cognition/a_quick_judgement_from_slow_ones.py`).

**Experts look at better options, not more of them.** De Groot found grandmasters search about as much as weaker
players; they go straight to the critical lines ([summary](https://exeterchessclub.org.uk/node/601)). Klein's
firefighters recognised a course of action, then simulated it forward to see whether it would fail
([recognition-primed decision](https://Www.Wikipedia.org/wiki/Recognition-primed_decision)). The check is a simulation
aimed at the plan's failure.

**A move is checked against the reply that refutes it.** Kotov's tree of analysis, and the blunder check strong
players make before every move, ask what the other side does to the move about to be made
([Kotov's method](https://www.chess.com/blog/GMBethHarmonsChessLegacy/think-like-a-grandmaster-the-move-decision-process-every-chess-player-must-learn)).
Croskerry's "premature closure" in medicine is the same error in a clinic: deciding before the possibilities that
would overturn the decision have been ruled out ([cognitive forcing strategies](https://pubmed.ncbi.nlm.nih.gov/12514691/)).

**Thinking has a value, and it can be computed.** Russell and Wefald: a computation is worth doing while the expected
improvement in the decision exceeds its cost; with no such computation left, act
([metareasoning](https://aima.eecs.berkeley.edu/~russell/papers/mitecs-metareasoning.pdf)). Her record of when more
thought changes her answer (`core/cognition/when_more_thought_changes_the_answer.py`) is that estimate for one kind of
computation, a deeper pass.

Until 18 December 2026 that estimate was read against how often a pass had changed an answer in all the searches she
had kept, most of them practice searches ending near ten deep. Past twenty-five deep one pass in two hundred changes
it, so every answer looked settled: in her second draw with Stockfish at full strength she meant to take 67 seconds a
move and took 10 on average. From game to game the average went from 3 to 53 seconds, by what she had practised. The
estimate is now read against the level at which her own timed searches take the time meant. On 34 positions of her last
two games, given 4 seconds each, her searches took 1.9 by the old level and 4.4 by the new, steady ones 0.6 at the least
and unsteady ones the 12 allowed.

Since 20 December 2026 a decision no clock runs on also ends by that estimate. It works out the chance that
any pass still to come changes the answer, and stops where that is under one in twenty. In its first form it left out a next pass that
was not expected to end in time, and so took the least settled answers for settled. It lost a match to the way she
played before by 9 games to 1 with 30 drawn. With that pass counted the match came to 17 and 14 with 57 drawn.

**Noise is error too.** Kahneman, Sibony and Sunstein separate bias (wrong the same way) from noise (wrong by
different amounts each time), measure noise by putting the same case twice, and reduce it by judging the parts of a
case separately before the whole ([Noise](https://www.mckinsey.com/capabilities/strategy-and-corporate-finance/our-insights/sounding-the-alarm-on-system-noise)).

**Good judges keep score.** Tetlock's superforecasters were open to evidence against their own view, used fine
gradations of probability, and scored their forecasts so they knew how wrong they had been
([Good Judgment Project evidence](https://aiimpacts.org/evidence-on-good-forecasting-practices-from-the-good-judgment-project/)).

**Judge the decision, not the outcome.** Poker players call it "resulting": taking a bad outcome as proof of a bad
decision ([outcome-blind analysis](https://bigthink.com/?p=596085)). A move that lost to a deep tactic may have been the
best she could see; a move that ignored a counted refutation was a bad decision whatever came of it.

**Sometimes less is better.** Gigerenzer's fast-and-frugal heuristics beat regression where data are few and the world
noisy, because they ignore what cannot be estimated well
([Homo heuristicus](https://sites.socsci.uci.edu/~lpearl/courses/readings/GigerenzerBrighton2009_HomoHeuristicus.pdf)).
A weight fitted on 23 cases is worse than no weight.

**Practical wisdom is seeing what matters here.** Aristotle's phronesis is knowledge of particulars, learned from
experience; McDowell reads it as seeing which features of a situation are salient rather than applying a rule
([intellectual virtues](https://www.webpages.uidaho.edu/ngier/490/intellectvirtues.htm);
[McDowell and others](https://muse.jhu.edu/books/9780791488638/9780791488638-7.pdf)).

## The principle she is built to

Evidence is weighed by what it is, never by who gives it.

1. **A claim that comes with its line is checked by following the line.** Every part of her that says a move is bad
   can say why: the reply, and what it comes to. That line is played out and looked at. It is not outvoted.
2. **A proof outweighs an estimate, whoever offers it.** An ending worked out to the end, a forced mate, a count of
   every reply within its reach: within that reach these are settled. A score from her judgement at the end of a long
   line is an estimate, however deep the line.
3. **An estimate counts for as much as the looking behind it.** A look of 0.0 s and one of 40 s are not the same
   witness because the same part made them.
4. **A record of who was right decides where to look, not who wins.** The signs measured above say which decisions are
   likely to be costly. Those are the decisions where checking is worth its time.
5. **A decision that is not settled is not made as if it were.** Where her own look keeps changing its mind, or her
   parts disagree and the disagreement has not been settled by checking, the decision gets more looking, aimed at the
   disagreement.

## What she already has

| Need | Her faculty | Used in a turn? |
| --- | --- | --- |
| Is this decision hard? | `core/agency/her_judgement_as_it_goes.py`: a look far more unsteady than her looks in this task | Yes, on one sign only |
| When is more thought worth it? | `core/cognition/when_more_thought_changes_the_answer.py` | Yes, between depths of the search |
| Who has foretold outcomes better? | `core/cognition/who_judges_better.py` | No: used to pick teachers |
| What do her judgements come to? | `core/cognition/how_far_her_judgement_holds.py` | Yes, for her chance of the game |
| A glance learned from longer looks | `core/cognition/a_quick_judgement_from_slow_ones.py` | Yes, in practice |
| Exact answers within reach | the small solver (`core/cognition/who_can_wait_longer.py`, `what_each_area_of_a_board_comes_to.py`), endings worked out to the end | Yes, but outranked by the deep search |
| How sure is sure enough? | `core/cognition/how_sure_she_is.py` | No |

## Judgement tested on its own

Bryan asked for judgement tested in isolation: this choice or that one, over many situations, some close, some that
look better at first and are worse further on. `core/cognition/choices_with_known_answers.py` is that bench, for any
chooser and any situations. A case is a situation, what each option truly comes to, and what a short look made of
each. A case is clear, close, or a trap: a short look prefers an option worth at least the margin less than the best.

The chess cases are every position Aura was to move in, in her 19 games against Stockfish from 14 to 17 December, after
the judgement she plays by was fitted on 13 December. Each legal move's worth is Stockfish's look at every move to
depth 18; the short look is its look to depth 3. Stockfish teaches and measures in the lab only. 845 of the 1,038
positions were undecided (the best move worth under four pawns either way). With a quarter of a pawn as the margin,
131 are clear, 559 close and 155 traps.

What each chooser's choices cost, in centipawns a move (a costly choice costs a pawn or more):

| Chooser | All | Clear | Close | Trap | Costly |
| --- | --- | --- | --- | --- | --- |
| What she played in the games | 18.2 | 6.7 | 4.3 | 77.9 | 1.5% |
| Her search, 0.1 s, one thread | 17.4 | 9.8 | 7.9 | 58.1 | 3.9% |
| Her search, 1 s | 12.4 | 8.7 | 7.2 | 34.2 | 2.8% |
| Her search, 5 s | 9.7 | 3.1 | 5.4 | 31.0 | 2.1% |
| Stockfish, 0.1 s, one thread | 5.1 | 1 | 3 | 14 | 0.8% |
| Stockfish, 1 s | 3.0 | 0 | 2 | 7 | 0.4% |

Stockfish's rows are favoured: its own longer look is the answer.

What the bench shows:

1. Traps hold most of what her moves cost: 79 per cent of what she lost in these positions, from 18 per cent of them.
   On clear and close choices she is near Stockfish.
2. Her worst moves in these games were not misjudgements. In four of her eight costliest, her judgement in the game
   was 6.4 to 7.6 of her commonest piece from her own search's judgement of the real board. Searched on the real board
   with her record as it stood before each game, she plays the right move all four times, and judges within a pawn
   and a half of Stockfish. She was judging a board that was not the one in front of her. Each time her judgement had
   jumped in a single turn, by more than one exchange of moves can move it (−1.8 to +6.7; 0.0 to −6.8; −0.7 to −7.6).
   One of the four walked into mate.
3. Where her deep search and her small solver disagree, the deep search's choice is the better one about three times
   in four. Her deep search outranks the solver because it looks twenty or more plies further, and on these cases
   that evidence is the better.
4. Whether more thought will change her answer, she can read from signs of her own. The strongest is her quick look
   choosing another move than her longer one, the mark of a trap. All her signs together, fitted on half the games
   and tested on the rest, tell it apart at 0.73 (0.5 is chance). The unsteadiness of her search, the one sign her
   hard-decision rule reads today, tells it at 0.58.
5. Her costliest choices at 1 s she cannot see coming: no sign of hers tells them apart (0.48). They are where all
   her looks agree and are wrong. Her judgement follows the answer closely with more than eleven pieces on the board
   (correlation 0.88 to 0.92). With fewer, nearly every position was drawn (the answers spread by 7 centipawns), and
   none of her choices there was costly. The choices that cost most are made with 11 to 17 pieces left, choosing
   which ending to go into: 12 of 117 costly at 5 s, against 6 of 617 with more pieces. Turn 58 of the first
   full-strength game is one.
6. Playing a position out with her own search on both sides is no second witness at her strength: from turn 58 it gave
   Black two wins in four after the losing move and after the safe one alike.
7. The habits of her search are not what costs her the traps. On 19 December eight of them were changed one at a time,
   on the undecided positions of half the games (454 cases from 10 games), at 400,000 positions a move. A trap cost
   24.1 centipawns as she searches now and 23.2 under the best of the eight, which is noise, and five of the eight
   made her choices clearly worse overall. None was adopted. The other half of the games is unspent.

## Situations, not one rule

Bryan, 17 December 2026: "Recognition of what strategy should apply where and when a situation is baiting into a worse
than usual move is also helpful vs just applying a rule to cover all situations. You have to apply situational
awareness." Point 4 says she can tell a baiting situation from her own signs, and point 5 says where she cannot. The
research names the skill: Lieder and Griffiths model choosing a strategy as learning, from experience, which strategy
pays in which situation ([strategy selection as rational
metareasoning](https://doi.org/10.1037/rev0000075)); Klein's experts first recognise what kind
of situation they are in. The order of work follows from it:

1. **A reading that moves further than the world can move it is checked before it is acted on.** Built. State
   estimation calls this gating: a measurement too far from what the last state allows is a fault until a second
   look confirms it. Her judgement of any task now says when it moved, either way, by far more than it has moved at
   one step in that task (`moved_far` in `core/agency/her_judgement_as_it_goes.py`; the surprise it already read
   counted falls only, and one of the three misread boards was a rise). At a board, a judgement that moved so far
   has the change she followed last read again from where she stood before it, with the side the board shows on
   every square where a piece's look went unread and its side was taken from her record
   (`_the_last_change_read_with_its_sides` in `core/agency/playing_pieces_by_kind.py`). Where moves her rules allow
   explain the board so, and differ from the ones she followed, she follows them instead, takes back the judgement
   made of the misread board, and decides again. A move of hers the board showed made is never explained as another.
   On the board of 17 December it finds their queen's capture. Its limits: "far" needs about nine turns of the game
   to be measured against, it reads again only the last change followed, and it reads only the sides of unread
   looks. It cannot be measured on the bench, which has no screen, and no misread board has shown in her games since
   the fix of 17 December.
2. **Thinking goes where her signs say a situation is baiting her.** Measured, and not built: her record already
   reads what her signs tell. Her search's passes were gathered on positions of her games before 14 December (11,844
   passes, to fit on) and on the bench's positions (18,149, to test on). Whether the next pass changes the answer:

   | Signs | Log-loss on the bench's passes | AUC |
   | --- | --- | --- |
   | A flat chance | 0.3770 | |
   | Her curve's five (changes lately, passes held, fall, depth, share of the work) | 0.3430 | 0.727 |
   | Those and how late the answer came (the depth it was first given at, over the depth reached) | 0.3415 | 0.728 |
   | Those and the share of pieces gone | 0.3429 | 0.727 |
   | Those and passes held without the cap of six | 0.3425 | 0.726 |
   | Those and every change, unfaded | 0.3416 | 0.727 |

   No sign tried gains half a per cent. Per pass, her five signs tell as much (0.727) as every sign of point 4
   told per decision (0.73).
3. **Her judgement of endings.** Measured, and open. On 60,000 positions of lab games held out of her fitting, her
   judgement follows the teacher's as closely with few pieces as with many (correlation 0.95 with 11 to 17 pieces,
   0.96 with fewer, 0.92 with 25 or more; a unit of hers worth 0.9 to 1.0 of the teacher's throughout). What fails
   is narrower. Of the positions she judges within one of level, the truth is three or more from level in about one
   in twenty by her quick judgement, in lab positions and in her games alike. With 17 to 25 pieces her five-second
   search brings that to 0.4 per cent; with 11 to 17 it does not (4.7 per cent, 4 of 86 in her games). Those
   positions are decided by long plans: a king walked to a trapped piece, a majority of pawns, a bad bishop. Along
   Stockfish's line from turn 58 she judged the ending at about half its size at every ply, at depth 22 to 32. A rule
   that steers her away from endings needs her own record to show her judgement weaker there, and it does not. What
   could teach it is positions of that kind, taught at volume by her learning from a better one, and measured on
   positions held out.

   Tried on 19 December, and nothing was adopted. Of the positions with 11 to 17 pieces that she calls level, this is
   the share that is truly decided, on games held out of her fitting. From one million lessons, with some repeated:

   | Lessons | Misread |
   | --- | --- |
   | One million, as now | 14.6% |
   | The same, her biggest misses repeated | 16.4% |
   | The same, those with 11 to 17 pieces repeated | 16.6% |
   | The same, a random share repeated | 15.3% |

   With 750,000 new lessons added, on another set of held-out games, two seeds averaged:

   | Lessons | Misread |
   | --- | --- |
   | One million | 11.6% |
   | And new ones with 11 to 17 pieces | 9.6% |
   | And new ones drawn at random | 9.9% |

   Repeating lessons made it worse. New ones of any kind helped, and a diet of this kind helped no more than chance
   would allow over a random one.

   How far new lessons of every kind go, and whether a wider network holds more of them, on the same 246,645 held-out
   positions (two seeds averaged; misread is the share of positions with 11 to 17 pieces called level that are decided):

   | Lessons | Width 128, hers now | Width 256 | Width 512 |
   | --- | --- | --- | --- |
   | Half a million | 13.2% | | |
   | One million | 11.3% | 10.7% | 11.1% |
   | Two million | 11.1% | | |
   | 4.2 million, all she has gathered | 9.3% | 9.6% | 9.3% |

   More lessons still help, and less each time: eight times as many took off under a third of the misreadings. A wider
   network holds no more of these positions. Over every position its error falls by 4.5%, and it would also slow her
   search, so hers stays as it is. Lessons alone will not close this gap at a rate she can gather them.
4. **A pass of her search begun only where it can finish.** Built as a habit of her compiled search
   (`predicts_the_next`): measured on 600 of the bench's positions at a 2 s share, it chose as well as the present rule
   (8.7 centipawns a move against 9.0 at equal time; 18 moves differed) with a shorter slow tail. It is off until
   something it serves needs it.

What this page does not promise: judgement as good as Stockfish's. Its judgement is a network trained on billions of
positions, and its search has more than fifteen years of tuning. The bench says how far she is from it on each kind of
choice, and whether each change closes the distance.
