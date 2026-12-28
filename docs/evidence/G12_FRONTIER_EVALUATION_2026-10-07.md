# G12: her performance against named current baselines, with resources stated

G12 asks for her performance on independent broad tasks against named
current baselines, with resource and tool access reported fairly. This page
fixes the protocol before the numbers; the numbers follow as the runs finish.

## Systems

* **Her**: `Aura-Qwen3.8-27B-persona-crsm-7f6a2e83f73f5eef9d15`, the model
  her runtime serves, 4-bit MLX, on this host (Apple silicon, 64 GB).
* **Her base model**: `Qwen3.8-27B-4bit-3e6447f082e8`
  (mlx-community conversion of `Qwen/Qwen3.8-27B`), same host.
* **Published current systems**, as their authors measured them on their own
  protocols (context, not matched experiments): Qwen3.8-27B, Qwen3.6-27B,
  Qwen3.7-Plus, Muse Glimmer-30B and Opus 4.6 Max from the
  [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B) (August
  2026; temperature 1.0, top-p 0.95, thinking on; read 7 October 2026);
  GPT-5 (high) and o3 on MATH-500 from the public aggregation at
  [benchlm.ai](https://www.benchlm.ai/benchmarks/math500) (July 2026; read
  7 October 2026).
* **Systems measured on the same questions under the same protocol**: the
  [BBEH leaderboard](https://github.com/google-deepmind/bbeh/blob/main/leaderboard.md)
  (read 7 October 2026) reports o3-mini (high), DeepSeek R1, Gemini 2.0
  Flash, GPT-4o and Gemma 3 27B on the 460 questions of BBEH Mini with the
  paper's instruction ([Kazemi et al. 2025](https://arxiv.org/pdf/2502.19187)).

## One protocol for both local systems

Each request is the benchmark's own text in one user turn through the
model's chat template, private reasoning on at her serving effort, one
greedy decode, up to 32,768 tokens, no tools, no retrieval, no retries; a
reply stopped at its budget has no answer. Decodes run eight at a time
(`tools/g12_batched.py`), the same for both systems. Rows are written once.

| Benchmark | Requests | Grader |
| --- | ---: | --- |
| MATH-500 | 500 | PRM800K's `grading` package on the last `\boxed{}` |
| IFBench | 300 | AllenAI's own `run_eval`, in its own environment |
| BIG-Bench Extra Hard Mini | 460 (20 from each of 23 tasks) | the authors' evaluator after "The answer is:" |

## Resources and access, stated

Both local systems: 4-bit weights, one machine, no network at answer time,
no tool calls, greedy decoding, the token allowance above. The published
systems ran on their providers' hardware at full precision, sampling at
temperature 1.0 where the card says so, with their own harnesses. Their
numbers are reported beside hers, not as matched results; the matched
comparison is her against her base model under one protocol.

## Results

Appended here, dated, as the runs finish. The page above was committed
when 72 of her 500 MATH-500 rows were written and no other run had started.
Paired comparisons and intervals come from `tools/g12_analysis.py`.

## Amendment, 8 October 2026, before any run above is complete

Measured decoding on this host puts the plan at about 40 hours of her
model's time, half of it the base model's runs. To give that time back:

* G12 is assessed on her three runs against the named systems: on BBEH
  Mini, the leaderboard's systems on the same 460 questions under the same
  instruction; on MATH-500 and IFBench, the published numbers with their
  protocols stated. The base model's runs follow when the model is free,
  are reported when they exist, and no longer gate the result.
* The decode width may change from eight to the width a measurement on
  this host finds fastest. Every row records the width it was decoded at;
  greedy decoding in a batch can differ from a single decode in the last
  digits of the arithmetic.
* BBEH Mini rows that G09 needs are decoded first, into this run's own
  directory, so neither item decodes a question twice.

## Amendment, 21 December 2026, before the runs above are resumed

Saved so far: 72 MATH-500 rows and 40 BBEH Mini rows, all from October. They
stand, and those questions are not asked again. No IFBench request has been
sent.

* The runs above are now called arm A, her model alone. The model file, the
  wording of the requests, greedy decoding and the 32,768 token allowance are
  unchanged.
* Arm A resumes at commit `558933417` with MLX 0.32.0, mlx_lm 0.31.3 and
  transformers 5.6.2. The width stays at eight. A group that falls below half
  full hands its unfinished sequences to the next one (`--carry`), so the
  machine is not left waiting on one long answer.
* The order is BBEH Mini, MATH-500, IFBench. The run may be stopped and
  resumed between answers. An answer that was unfinished when the run stopped
  is decoded again from its start, and nothing is kept of it.
* An answer that spends its whole allowance without finishing is wrong.
* A second arm will ask the whole of her: her solvers, her checks and her
  delivery together, through the route her window uses. Its protocol will be
  added here before any scored question is put to it.

## Amendment, 21 December 2026, the order of arm A

* From here arm A runs MATH-500, then IFBench, then the rest of BBEH Mini. The
  amendment above put BBEH Mini first.
* The reason is time. At the pace measured tonight BBEH Mini needs 24 to 37
  more hours, and the other two sets are much shorter.
* 48 BBEH Mini rows and 72 MATH-500 rows are saved at this point. They stand.
  The BBEH answers in progress are dropped unread and decoded again later.
* The commit, the model file, the requests, the decoding, the allowance and
  the width are unchanged.

## Amendment, 23 December 2026, before the whole of her is asked anything for a score

Saved so far, all by her model alone: every MATH-500 row (478 of 500 right), 48 of 460 BBEH Mini rows and 4 of 300 IFBench rows. They
stand. Nothing below has been asked of the whole of her for a score. Where it was asked in practice, that is said.

### Three arms

* **A. Her model alone.** The protocol above, as amended on 21 December, at commit `558933417` with `--batch 8 --carry` on MLX
  0.32.0, mlx_lm 0.31.3 and transformers 5.6.2. All 500 MATH-500, 460 BBEH Mini and 300 IFBench requests. What is left of it
  takes turns with arm B, in the order given below, because both need the whole machine.
* **B. The whole of her.** The same requests, word for word, sent to an isolated copy of her app through the route her window
  uses (`tools/run_g12_whole.py`), one new conversation each, at commit `1afc2b476` unless a later one is named at the end of this page. Her reasoning, her solvers, her checks on a
  draft and her delivery all take part. The copy holds her knowledge and what she has learned, and no conversation or
  personal memory. She remembers what she is asked, so after 25 questions a new copy takes over that was never asked anything (after
  100 for the planning puzzles). Each copy is asked first why the sky is blue, to load her model. Each row says how many of the
  run's questions its copy had been asked before. She is never told whether an answer was right. Outside connections are blocked. She is told the asker will wait 2,400 seconds, which is the time arm A's
  32,768 tokens take on this host.
* **C. Answers with no model in them.** The requests of arm B that her own solvers settled with no generation, counted from
  arm B's rows. Practice says to expect few on these three benchmarks: her solvers cannot yet read most of their questions as they are
  written. The shuffled objects of BBEH Mini are the exception. It says to expect nearly all of the planning puzzles below, and some of SimpleQA.

### If she changes while this runs

She is still being built while these runs go on. Each benchmark is asked at one commit, from its first question to its last. A benchmark
that has not begun may be asked at a later commit, where the change was settled on practice questions and passed the same checks. This
page then names that commit, and what changed, before the first question is asked. No score has been worked out when that is decided.

Other programs build and test on the same laptop meanwhile, and that can make her slower. How busy the machine is gets recorded every 15
seconds, with the power it uses.

### Which requests arm B answers

A whole turn takes longer than a batched decode, so arm B answers 150 of the MATH-500 requests, all 300 of IFBench and 5 from each of
BBEH Mini's 23 tasks. The order comes from a SHA-256 of `g12-whole-20261221`, the benchmark and the request's own id. A
run carried on later takes the next ones in that order. Thirteen MATH-500 and thirteen BBEH Mini questions were asked of her in
November and December by `outside_bar/`. The order draws four of each, and her score is given with them and without them. The other
eighteen are asked after everything else, marked, and left out of her score. All twenty-six are set beside what she got on them then.

### What is compared

Arm B with arm A on the requests both answered, by an exact two-sided McNemar test, with the same graders. Each arm alone with a
95% Wilson interval, beside the published systems, whose own protocols are stated above. Time and tokens are reported for both.

### A reply that broke, and a wrong answer

These runs measure what she can do. Where something broke, it is repaired and the request is asked again. Where she answered,
the answer stands.

* A reply broke where her app returned an error, sent nothing, sent another model's words in her place, or stopped her before
  the allowance above was spent. `what_broke` in the runner reads this from the reply's own record. It is not told whether the
  answer was right.
* A request that spent its whole allowance and has no answer is wrong, in both arms.
* A right answer in a reply that broke is asked again too.
* Every broken row is kept, beside the commit that repaired it, and the number of them is reported.
* Any repair made during arm B is made to the fault. Practice for it uses questions from outside the three benchmarks.

### Every answer will be published

When the scores are published, so is every answer behind them: the question's id, her reply, her model's reply where it was asked alone,
the grade, the time, the commit, and every reply that broke. The wrong ones are included. The questions and their keys are not, because
a published key can end up in what other models are trained on. This was decided before any question was asked for a score.

### What was changed before this, and on what

The faults found on 21 December were found on practice questions: MATH's training split, BIG-Bench Extra Hard outside Mini, and
requests written for the purpose. None of the questions scored here was used for those repairs.

One kind was used elsewhere. On 22 December a checker of bracket sequences was run on BBEH Mini's 20 questions of that kind
(`bbeh_dyck_languages`), with their answers, while it was being built (`d7cc733d9`, `82bae7b98`). It agreed with 19. So those 20 are
no longer unseen for arm B. Its BBEH Mini figure is given over the other 22 kinds as the headline, and over all 23 beside it.
Arm A is her model alone, has none of this code, and is reported over the same 22 and 23.

Two kinds of BBEH Mini were asked of her in October, in the G09 test (`G09_PROCEDURES_RESULT_1_2026-10-13.md`): the bracket
sequences and the shuffled objects. She answered all 40 with procedures she had worked out from the other 180 questions of each
kind. Arm B still has those procedures. They were not learned from Mini, and they are part of her. Each question here ends with a
paragraph on how to give the answer. Where nothing in the whole request is new to the problems her procedure was proven on, its answer
is sent with no model at all. Otherwise her model writes the reply. The figure without either kind is given as well.

A fault found on 22 December bears on all of her earlier mathematics. Two of her own checks were cutting her finished replies. One took
pieces of formulas for claims to have run a program. The other took "I'll write both equations:" for work she had only announced. All
three practice answers in mathematics had lost lines, and one had lost its answer. Of the 25 wrong mathematics replies in the four
earlier runs of twelve, 3 were empty and 17 had no boxed final answer. It is mended (`2e8b8783f`), measured on saved replies to training questions.

Nine more were found in practice on 23 December, before any question was asked for a score, and are mended in the commit under test.
Three of them, the sixth to the eighth, came from 30 prompts of IFEval, a public test of keeping to instructions that is not scored here. 20 of the 30 were kept
on every instruction, and 3 of the other 10 had been lost to the sixth and the seventh.

* A check for replies that have lost their grammar threw away worked traces of who holds what, because they are mostly names
  (`0812cfc35`). It was measured on right answers her model gave in October to questions of BIG-Bench Hard: 8 of 27 of one kind before, none after.
* What her own parts find was read back from a record that hides phone and card numbers, so a figure such as 416.125 or 1914-1918
  reached the reply blanked out (`7b66fef93`).
* Her procedures were not asked where another part of her had already answered one sentence of the request (`4eed0b689`).
* A request her own parts had settled went to her model all the same where it was longer than 4,096 characters (`361d1fbad`).
* A question that offers choices was taken for several questions, and right replies that named one choice were marked unfinished
  (`8b6fd9f16`). It was measured on right answers her model gave in October, from the halves set aside for practice: 53 of 73 in MuSR
  before and 4 after, 29 of 108 in MMLU-Pro before and 1 after.
* "At the end of your response, add a postscript" was heard as a file to write. She asked which file and answered nothing
  (`cac24928f`). Of the first 386 prompts of IFEval, 17 were taken for a tool's job. Now 4 of those 17 are, and 2 of the 155 others.
* A finished answer in three points was laid out again by her last check, with no word added, and then withheld as not her own words
  (`cac24928f`). The same commit reads how often a word is asked for, and whose length "keep each under 12 words" is.
* One part of a request asked something of a tool without saying to what, and the whole turn stopped there with a question. Now the
  question is asked beside her answer to the rest (`9bcf49c03`).
* A question that defined something her exact solvers could not work out was answered "unresolved", and her model never saw it
  (`1afc2b476`). Of the 7,500 training questions of MATH, which are not the ones scored here, those solvers took 50 and sent 38 back
  that way. The same commit puts an answer of theirs in the box a request asks for. 24 of the 7,500 are now answered with no model.
  All 24 are right, and all 24 are in the box.

A tenth is not mended. She kept sentences of one practice question as facts about the person asking, and they came with every question
after it. The clean copies above keep that from passing between most questions. Up to 24 earlier ones can still be in her memory.

Another fault bears on how the two arms
compare. Her app stopped every decode at 8,192 tokens whatever the turn had been given. In October her model alone went past
that on 23 of its 40 BBEH Mini answers. The stop now follows the allowance (`99f2d5fe5`).

### SimpleQA, asked again

October's SimpleQA scores (9 of 200 for her model alone, then 58 and 68 with her library) came from the half of the questions set
aside for practice. Since then she has been given a way to answer from her own library with no language model
(`core/knowledge/what_her_library_says.py`). It was built on 22 December, and the way her answers are weighed changed twice that day.

1. Each answer was judged by itself. Settled on October's 200. On 200 others, scored once: sure of 75, 64 right.
2. The different answers share one certainty. The reason was a reading of 271 questions people had typed to a chat program, where 3 of
   the 7 answers she would have given outright were wrong. On 200 more, scored once: sure of 33, 30 right.
3. Nine signs are weighed, one of them from a second small reader that says whether a sentence answers a question. The reason was the
   same reading again, where 3 of 4 were wrong. Settled on October's 200 and on 500 searches from Natural Questions (open), both
   from halves meant for training or practice. On 200 more of SimpleQA, scored once: 95 right by October's rule (47.5%, 40.7 to 54.4),
   105 by the second reading, and sure of 36 with 32 right. On 400 unread searches, scored once: sure of 9, 7 right. This is the way
   that is run below.

Two more changes were made after those scores, on questions already opened. An answer that is the title of its article can now be given
(`45d7de5b6`). An answer she is between 30 and 80 per cent sure of is now passed to her model with that figure, where before she kept it
to herself (`e972ac8bf`): over 1,400 practice questions, her first answer was right 108 times out of 207 when she was 30 to 50 per cent
sure, and 123 out of 864 when she was less sure than that.

After those scores were taken, one of the nine signs was made stricter (`a37249c49`): two answers now agree only where they say the same
thing whole. The nine weights were fitted again for it on the same practice questions, gained nothing, and were left as they were.

Her offline Wikipedia changed as well. The scores of October and of the three rules above were made on a copy of July 2026. The runs
below use one of 1 December 2026, with the pages her own searches kept carried over.
The two copies were compared on 600 questions already opened, on the code of that evening: of the 200 from SimpleQA, 92 were right by
October's rule from July's copy and 94 from December's; of the 400 searches, 91 and 91.

The other half of SimpleQA, 2,163 questions, has not been opened. Arm B answers 300 of them, in the order given by a SHA-256 of
`g12-whole-20261221`, the benchmark and the question's own id. They are graded by October's rule, which is stricter about wording
than OpenAI's own grader, and by a second reading that also takes a number written as a word, a span of years written short
("1903–04" for "1903 to 1904", added on 22 December after a practice question), and a shorter form of the same name or date. Both are given, and October's is the headline. October's rule looks for the answer on the last line of a reply. She can now
give the answer first and its source last, so the first line is read as well as the last. The lines between them, which are what she
quotes, are not read. The answers she gives with no model at all are counted as arm C. The 200 questions of October are asked again
beside them, and marked as practice.

### SimpleQA was asked with the web open, and will be asked again

This page says there is no network at answer time. On 23 December, from 03:47 to 05:48, the 300 questions of SimpleQA were asked with
it open. Her log shows a visit to the web during 112 of them. The setting that was meant to shut the web,
`AURA_SECURITY__INTERNAL_ONLY_MODE`, decides who may connect to her. It stops no connection of her own.

It was found at 06:02, while looking for what broke four of the 300. No score had been worked out, and none has been since.

* All 300 are asked again with the web shut, and that is her score on SimpleQA. The 188 that had no visit are asked again too, because
  a page she finds for one question is kept in her library and could answer a later one. Each copy of her kept 26 to 31 such pages.
* The first 300 answers are kept and will be published, marked as given with the web open. Their score is given beside the other, with
  a warning: SimpleQA's questions and answers are themselves on the web.
* They are asked after the other benchmarks of this part. Three of the four breaks came from faults that can happen with the web shut
  as well. A name given in Japanese beside the English was read as a slip (mended in `5828178b2`). A question of fact was sent back as
  a search. A draft that went round in circles was given no second try. The commit they are asked at is named here before the first
  question.
* No other benchmark went to the web. Her log shows no visit during the 359 planning puzzles, and her library is the same size after
  them. The first copy that was asked IFBench, begun at 05:48, had the web open as well. What its log shows is added here when it ends.
* Every copy of her begun after 06:06 has the web shut. Any connection that leaves this machine is refused inside her process and in
  every program she starts, and the browser she drives runs under the operating system's own rule. Five ways out are tried before
  each start, and she is not started if one of them is open.

### What broke in the first two benchmarks, and how a break is read

Written on 23 December before any score was worked out. 12 of the first 709 replies broke: four in SimpleQA and eight of the first 50
in IFBench. None broke in the 359 planning puzzles. Every one is kept, and every one is asked again at a commit that has the repair.
How that is done is in the last two sections of this page.

The runner's first reading of a break did not keep to the rule above. It took any used-up limit for the allowance, and her app sets
smaller limits of its own. So four replies that her app had cut off at 512 or 566 tokens (IFBench 31, 239, 252 and 266) were
entered as finished. The runner now reads the limit from the reply's own record. Read again that way, those four of the 709 changed,
and all four changed from finished to broken.

| Request | What happened | Repaired in |
|---|---|---|
| SimpleQA `8d96ded65ac2f1ae` | a name in its own script beside the English was read as a slip | `5828178b2` |
| SimpleQA `c24a34dfef5ee84c` | a question of fact was sent back as a search | `32e5cc143` |
| SimpleQA `c25f546d93f7c07e` | a draft that went round in circles was given no second try | `38bc87abf` |
| SimpleQA `f954312d042ebe6f` | a long reply about a fact was taken for a sum with no result | `92f7466a7` |
| IFBench 31, 239, 252, 266 | a long answer had 1,072 tokens, then 566 to finish in | `ab1bf731d` |
| IFBench 191 | a crash after a tool gave a poor answer | `781ca764e` |
| IFBench 103 | "yes" was refused as too short, where a yes or a no was asked for | `16051acc2` |
| IFBench 158 | a finished answer was sent back for want of set words, and the second had the whole wait again | `279932b83`, `c66d17ef9` |
| IFBench 182 | a finished reply was taken for unfinished code by the look of its lines | `a6113532e` |

IFBench's first copy of her, begun at 05:48, had the web open. Her log shows no visit during the 25 questions it was asked, so those
answers stand.

### The planning puzzles, asked again

`outside_bar/` asked her the same twelve problems of PlanBench's Blocksworld, and twelve of its disguised twin, four times: twice on 19
November, on 26 November and on 19 December. She got 9, 12, 11 and 4 of the first and 10, 11, 10 and 1 of the second.

PlanBench sets no half aside. Every problem asked of her in any saved run is listed by number in
`tools/g12_planning_asked_before.json`: 179 of 500 and 169 of 500. She also has a program for each puzzle, which she wrote in October
and kept because it agreed with all 250 solved problems it was checked on. Those 250 are not new to her either. What is left is 74 of
the first puzzle and 85 of the second, and the headline comes from those.

From 14 December to 22 December those programs were silent in conversation. A new rule let one of their answers through only where a
separate checker could reach it again, and for plans there is no such checker. On 22 December, in practice, her model spent 227 seconds
on a problem her program solves in 0.2; asked again after the change, the whole reply took 1.9. The rule was replaced (`e65562dd6`): the program answers where nothing in the wording of the
request is new to the problems it was proven on. While that was built, her programs were run by themselves, outside conversation, on 37
of the 74 and 37 of the 85. Every plan was right, and nothing was changed because of an answer. The rule read the wording of 66 and 72
of them. So 100 more of each are asked as well, made new on the day of the run by `tools/new_planning_puzzles.py` in PlanBench's
own wording. The seed is the commit under test, which nobody can know before the code is settled. They are reported beside the headline.

This explains the four runs of twelve. In the three November runs, 63 of the 72 replies were her program's plan, word for word, and all 63
were right. The other nine were wrong. On 19 December none of the 24 replies was her program's, and five were right. The same problems
are asked again, and marked as practice.

A plan is right if it reaches the goal under the puzzle's own rules, whatever plan the benchmark has on file.

### MMLU-Pro and MuSR, asked again

October asked 139 different questions of MMLU-Pro and 40 of MuSR, from the half set aside for practice. The same are asked again and
marked as practice. 60 of MMLU-Pro and 40 of MuSR are asked from the half never opened, in the order given by the same hash. They are the
headline for those two.

Added on 23 December at 03:51, with neither of the two begun and no score of any benchmark worked out: their replies get a second
reading as well. October's rule reads MMLU-Pro by the words "answer is (C)", which its request asks for, and it does not see the
letter in "answer is **(C)**". The second reading takes bold marks out first and allows a colon. It can take a mark away as well as
give one, since the last answer in the reply is the one that counts. Both are given, and October's is the headline.

### Which of IFBench's two counts is the score

Added on 23 December at 05:00, with no IFBench question asked of the whole of her and no IFBench reply of either side graded: AllenAI's
grader gives two counts, and the page above did not say which is ours. The headline is the loose one, prompt by prompt, because that
is the one IFBench's authors report. There an instruction counts as followed where the reply follows it as it stands, or with its
first line, its last line or its asterisks taken away, and a reply is right where all of its instructions are followed. The strict
count, on the reply as it stands, is given beside it. Both sides are marked by the
same copy of the grader (`1c40f0c`). It gave the same marks four times out of four on the answers its authors ship.

### The order

1. The whole of her, on what counts for the headlines, the quickest first: the planning puzzles, SimpleQA, IFBench, MATH-500, BBEH Mini,
   MuSR and MMLU-Pro.
2. Her model alone, on IFBench and on the questions of BBEH Mini that the whole of her was asked.
3. The whole of her, on the questions she was asked before.
4. Her model alone, on the rest of BBEH Mini.

The last section of this page changes 3 and 4, before any score was worked out.

No score is worked out until 1 and 2 have both ended. The numbers above were settled before the first question was asked. If some of
3 or 4 is still open when the scores are published, it is asked later, and this page will say what it was.

### Her app changed finished replies, so IFBench begins again

Written on 23 December at 10:29, with 50 of IFBench's 300 questions asked, none of the four benchmarks after it begun, and no score of
any benchmark worked out.

Each reply keeps a record of what her app changed in it after her model wrote it. Read over all 709 replies, that record shows four
steps that changed finished answers they were not made for:

| Request | What the step did | What it was made for |
|---|---|---|
| IFBench 63 | joined a long answer into one paragraph and dropped lines of it | a reply that repeats itself without end |
| IFBench 29 and 119 | took lines out as an invented past | a memory of the person that never happened |
| IFBench 31 (it also broke) | took out a line about the time or the weather | a wrong claim about the hour or the weather here |
| SimpleQA `d2686a9918008483` | wrote her own energy reading over a figure | a wrong claim about her own state |

With the eight that broke, 11 of the first 50 IFBench replies were not what she had written, or never arrived. Asking only those again
would mean choosing questions by hand, so nothing is chosen:

* IFBench is asked again from its first question, all 300 at one commit. That is her score.
* The first 50 replies are kept and will be published, marked as asked before the repairs. Their score is given beside the other.
* SimpleQA was to be asked again whole in any case. It is asked first now, before IFBench, and no longer after the other benchmarks.
* A reply that breaks from here on is asked again under the rule above. A reply that arrived is never asked again, right or wrong.

### The commit for everything that is still to be asked

SimpleQA, IFBench, MATH-500, BBEH Mini, MuSR and MMLU-Pro are all asked at `19962b52f`. The planning puzzles were finished at `1afc2b476`
and stand as they are.

The repairs in the table above and in the table of breaks came from replies in SimpleQA and IFBench. The logs were read with quoted text hidden; the opening words of
two SimpleQA questions and of one SimpleQA draft, and one line of one IFBench reply, were seen before that was done. The rest of what changed since
`1afc2b476` was settled on questions that count for no score: practice questions, the published solutions to MATH's
training half, the published answers to the 27 puzzles of the older BIG-Bench Hard, GPT-4's published replies to IFEval (an older test of
written instructions), and October's saved answers to the practice halves of MuSR and MMLU-Pro. Each of these went through every check a reply of hers has to pass, and through every reader that decides what kind of
request she was given. The checks were found to refuse good work, and the readers to mistake a puzzle for something else:

| What was put through | Before | Now |
|---|---|---|
| 1,500 long MATH solutions, held to have no answer | 376 | 0 |
| 7,500 MATH solutions, held to be damaged text | 384 | 24 |
| 1,500 MATH solutions, the line with the answer taken out as a promise | 16 | 1 |
| 60 right or wrong verdicts on a quoted argument, held to leave a question unanswered | 11 | 0 |
| 120 puzzles about cause, sent to a search | 109 | 17 |
| 50 practice stories of MuSR, sent to a search | 20 | 1 |
| 400 MATH problems, a number such as 0.5 looked for as a file | 30 | 4 |
| 541 IFEval replies, 625 MATH solutions and 100 of October's, lines lost to the rule against loops | 46 | 0 |
| 1,620 finished BIG-Bench Hard answers, the last line ("The answer is: Yes") trimmed where the reply was marked down for something else | 1,217 | 0 |
| 500 practice questions of SimpleQA, ended with "The web search returned no usable sources." and nothing more | 3 | 0 |
| 23 figures that belong to something else ("the car has 20% energy"), her own reading written over them | 23 | 0 |

Two more faults showed in practice, on requests made up for it. She was asked to write one sentence ten times. First the rule against
loops stopped her. With that mended, the rule against false promises took out all ten lines, because the sentence began with "I will".
Words that the request itself gives between quotation marks are no longer read as a promise of hers.

The checks still have to catch what they were made for. A solution cut off half way is held to have no answer in 164 of 344 cases, where it
was 184. Of 338 announcements of work not done, each written four ways, the same 76 slip by as before. Of 27 false figures about
herself, made up for the purpose, 24 are put right where she was asked about herself. Of the 21 that could stand in an answer about
something else, 19 are put right there. Both counts are the same as before.

The commit also holds the work of the other development agent up to `d0068d973`: how measured
quantities, dates, quoted speech and withdrawn requests are read in conversation. None of it was fitted to a question of these benchmarks.

One part of her had to be fitted again for this commit. Her reader of requests tells what kind of thing a person is asking for from the
states of her own model, and its fit is kept under a key that covers the code which lays out a conversation for that model. That code
changed. The runs were started at 11:23 on 23 December, and their own check of the first copy found the reader absent and stopped them
before a question was asked. It was fitted again on the same 898 invented examples (`core/understanding/examples.py`), in a copy of her
that was asked nothing. None of the examples comes from a benchmark. The last of the practice runs, at `70e7387ca`, had gone without
this reader. The one before it had it.

### What is given beside each answer, and how strictly it was marked

*Written on 23 December at 23:30. IFBench is under way, no question of MATH-500, BBEH Mini, MuSR or MMLU-Pro has been asked of the
whole of her at this commit, and no score of the second asking has been worked out.* The headline counts stay as they are set above.
This adds what a reader needs to check them.

**What made the answer.** Each published line will say what wrote the reply: her language model, one of her exact programs, a passage
from her library, or a mix of them. It will say how many times her model was asked, and what her app changed in the text afterward. All
of this is read from the record kept with the reply.

**How strictly it was marked.** A grader that accepts another way of writing the same answer has made a choice, and a reader should see how much hangs on
it. So a second, stricter count goes beside each headline:

| Benchmark | Headline | Stricter or looser count beside it |
|---|---|---|
| MATH-500 | the `grading` package of PRM800K, which takes 0.5 for 1/2 | the last boxed answer is the key, character for character, spaces aside |
| BBEH Mini | its authors' rule, which takes `(A)` for `A` and 3.0 for 3 | the answer its authors' rule reads out of the reply is the key itself |
| IFBench | loose, as its authors report | strict, on the reply as it stands |
| SimpleQA | October's rule | the second reading described above, which is looser |
| MuSR and MMLU-Pro | October's rule | the second reading, which looks past bold marks and a colon, and is looser |
| Planning | the plan is carried out and has to reach the goal | none is needed |

No answer is marked by hand, and no language model marks one. The same counts are given for her model alone, on the benchmarks it was asked.

**What it was marked against.** These are the files, by SHA-256. Anyone who has them can mark the published answers again.

| File | Version | SHA-256 |
|---|---|---|
| MATH-500 `test.jsonl` | | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| IFBench `IFBench_test.jsonl` | `1c40f0c` | `d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a` |
| BBEH Mini `data.json` | | `14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026` |
| SimpleQA `simple_qa_test_set.csv` | | `feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032` |
| MMLU-Pro `test-00000-of-00001.parquet` | `b189ec7` | `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8` |
| MuSR `murder_mystery.csv` | `7c365b4` | `ce19b6dc0b953f698e79528c72705804bc97e772a4303734808971f63ce233a7` |
| MuSR `object_placements.csv` | `7c365b4` | `98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c` |
| MuSR `team_allocation.csv` | `7c365b4` | `ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8` |
| PlanBench, Blocksworld | `fc638a1` | `8dd4ce10bf082b580720a91001ae77b4cdc611e79122760fa6673186b28a3e21` |
| PlanBench, Mystery Blocksworld | `fc638a1` | `11fc76918332cce89be6211475bc4afd100334f3777f66ca7b2c60c7b34825ed` |

The questions are picked by `chosen` in `tools/run_g12_whole.py`, from the order given above. The 200 new planning puzzles come from
`tools/new_planning_puzzles.py` with the whole hash of commit `1afc2b476` as the seed.

**What she was sent.** Both arms get the same words: the question, and for MATH-500 and BBEH Mini the one line their runners add
(`INSTRUCTION` in `tools/run_g12_math500.py`, `BBEH_SUFFIX` in `tools/run_g09_organ.py`). MuSR and MMLU-Pro are worded as in
`tools/run_general_reasoning.py`. For her model alone that is all of it, inside the model's own chat
template. The whole of her gets them as a message in a new conversation, and her app builds what her model then reads. That text
differs from question to question, and it was not kept. The code that builds it is in this repository at the commit named on each line,
and one full example, for a question made up for the purpose, will go out with the answers.

### Another way a reply can break, and the commit for what broke

*Written on 23 December, before any score of the second asking was worked out.* One reply to SimpleQA ended with her app's own words
that the rest of the request was still open. The question names a past date, and it was taken for a question about today. A search of the
web was tried, the web was shut, and the app sent a passage her library was unsure of and stopped there. Her model was never asked. By
the rule above that is a break: her app stopped her before the allowance was spent. The runner did not read it as one, and now it does,
from the status of the reply. It is not told whether an answer in it was right. By this rule two of SimpleQA's 300 replies broke,
this one among them. A third had nothing in it. None of the 359 planning problems broke.

Both causes are mended at `044fc573c`. A year with a comma behind it was not read as a year, and "newspapers" was read as "news". Of the
2,163 open practice questions, 4 met that, and none does now. The second cause was the larger one: any question she searched for because it
is about the present ended there when the search found nothing. Now it ends there only where the person asks for sources or about a day,
such as "who won yesterday?". For the rest her model is asked last, and the reply still tells that the search found nothing. The empty
reply was one her model had finished without its last full stop. Her app added the stop, then took the changed text for its own
words and held it back. That is mended in the same commit.

Of the first 297 replies to IFBench, 39 broke too. The same commit holds their mends:

| replies | what broke them | mend |
|---|---|---|
| 17 | a long reply was served cut, or withheld for being cut, because a request of one part was allowed two pieces | a reply whose room ran out goes on until she ends it or the turn's time is up |
| 3 | she was taken to be asked for work on the screen, because of words in what the text was to be about; two ended waiting for a yes | where the work goes is read from the grammar |
| 3 | she was taken to be asked for a picture, and the turn ended waiting for a yes to painting it | something to be read is no picture, and a tool is not given the order itself to work with |
| 1 | the last check refused a reply the repair had passed | both read the reply the same way |
| 2 | she was taken to be asked for a program to be built, or for things to be searched out, and answered that the work was queued for later, where whoever asked could not see it | an asker who says they are waiting for the reply is answered in it |
| 1 | a full stop, written when she was asked to go on, was thrown away, and then the reply was withheld for having none | a closing mark finishes the reply |
| 1 | a story in the first person was stopped as a claim to a human childhood | the "I" of a text somebody asked for is its narrator's |
| 1 | a piece of a long reply was cut at its budget and also carried a note about its wording, and the two together threw it away with all that came before it | a note is no reason to withhold anything |
| 5 | a whole reply that left out a part or missed a word count was withheld, and a smaller model answered or nobody did | the reply is kept, and her words come before another model's |
| 2 | an answer made of words from the request was refused twice as adding nothing to it, and a smaller model answered | an answer that names one of the things the request offers is read as one, and so is what is left of a text she was asked to change; an answer she gives again when asked again stands, and a short one she ended herself is not dropped for having no full stop |
| 1 | after a very long reply to the question before, her model read the conversation over for 47 seconds, and nothing told it to stop; this question waited, gave up, and a smaller model answered | a turn that waits for her model stops that reading |
| 1 | three short sentences were thrown away as text that is no language, for having few small words; the second try was sent a prompt that let her model think with no room to, and said nothing | a short sentence needs no small words, and a second try is sent the prompt the first was |
| 1 | a long reply stopped inside a block of code, and the next piece was refused for the line breaks written in that code | a piece is judged inside what the piece before it left open |

Three of the first of these ended with a request for permission and stood as answers until 23 December, because the runner did not look for that. It now
counts a turn that ends waiting for a yes as broken. A request for permission can never score as right, so asking those again can only
raise her score, and the first replies stay in the archive for that reason.

What broke is asked again once the first asking of every benchmark has ended, at one commit that holds all of the mends. This page will
name it before it is used. Everything else stays at the commit named above.

### What her model was given, beside the question

The section on what is given beside each answer says that the text her app builds for her model was not kept. The words were not, but
the logs of the copies hold more than that section says. Her app sends no system prompt: since October it takes out any text that tells her
model who to be or how to talk. What it puts beside a question are readings, such as the time, passages from her library,
and sometimes the state of her body and mood. For every reply the logs give the name and the size of each reading. They also give the number of characters anywhere in
it that read as an instruction, which is none for nearly every reply. Each published line will carry all of this.

BBEH Mini's answers are graded by our own copy of the rules in its authors' `evaluate.py`. On 100,000 made-up answers (seed 20261223),
31,442 of them right, the copy and their file gave the same mark every time. No question of the benchmark was used for that.

### What broke in MATH-500 and in BBEH, and a later commit for what is asked again

*Written on 24 December, before any score of the second asking was worked out.* IFBench ended with 39 broken replies of 300, the ones in
the table above. Of the first 150 replies to MATH-500, 5 broke:

| replies | what broke them | mend |
|---|---|---|
| 1 | the slash in a formula was read as the path of a file, so she was taken to be asked for work on the machine, and the turn ended waiting for a yes | a slash that divides names no path |
| 1 | the code that draws a problem's figure was read as an order for a picture, and the turn ended waiting for a yes | code that comes with a problem is material, and a tool that makes things is called for only where something is ordered |
| 1 | a check for replies that begin again took a line of working for one, since each line of a sum is most of the line above it, and cut the draft there; the second try ran out of room | a reply begins again only where it returns to its own first paragraph and most of what follows is old |
| 2 | our own tests, run beside her, took the machine's memory. Her runtime stops her model when memory runs that short, and it did. The first question got nothing, and the next was given up while her model was loading | where the asker said how long they will wait, her model is waited for and asked again |

The third fault also took lines out of replies that did not break. Put to the 7,500 published solutions of MATH's training problems, written
the way she writes formulas, the old check took something out of 419 and the new one out of none. The replies it shortened in the scored run stand as they were
served, because the rule above asks again only for what broke.

A sixth fault broke nothing by itself. The runner tells her that the asker will wait 40 minutes. On 23 December she was changed to
use that time, and the change reached only the replies she thinks about in private first. A plainer reply still had the clock she sets
for herself, between 91 and 148 seconds, and the room that fits it. Of the 290 replies to IFBench that her model wrote, 162 had room for
fewer than 3,000 tokens. Of those, 51 took more than one piece from her model, against 8 of the other 128. All 162 stand under the rule above if they
did not break, and they count in the score at `19962b52f`. What is asked again has the whole wait.

Of the first 89 replies to BBEH Mini, nine broke:

| replies | what broke them | mend |
|---|---|---|
| 2 | her model had finished the answer, a long list with no full stop in it. The check that holds each sentence against the turn's record took the list for one sentence, longer than the 512 tokens its reader can take, stopped on an error, and the turn ended with nothing sent | a sentence too long for that reader is left unread, and an error that comes after a finished answer no longer keeps it from being sent |
| 2 | the answer was the letters of the choices, such as "BD, A". The last letter was read as the word "a", so the answer was taken to be cut off in the middle of a sentence and was withheld | letters that name choices she was given are no words |
| 1 | two words of the problem were read as somebody asking how she feels, and her mood was sent in place of the answer | a message is about how she feels only where that is what it asks |
| 1 | the machine's memory was at 90%, and her runtime stopped her model | none in her. It is asked again |
| 1 | the runner's own clock. From 16:34 on 24 December the host held itself to a third of its power for heat, she wrote 11 to 12 tokens a second instead of 19 to 25, and the reply was not done after 45 minutes | the wait she is told is worked out from how fast she wrote her last ten answers, and is never shorter than it was. Where heat holds the host back, the runner lets it cool before the next question |
| 2 | the two questions after that one were refused as busy, because she was still writing the reply that had been cut off | a question refused as busy is put to her again until she is free |

All of these are mended at `1104fd352`, which also holds everything named in the section before. What broke in any benchmark is asked again
at that commit, and not at `044fc573c`. Nothing had been asked again when this was written.

MuSR and MMLU-Pro had not begun when this was written. Whichever of them has still not begun once this page is on main is asked at `1104fd352` from its first
question to its last, and its score is named with that commit.

The last three mends are in the runner that puts the questions to her, and not in her. The rest of BBEH's first asking, from its 90th question on, uses that runner,
taken from `1104fd352`. She herself stays at `19962b52f` for all 115.

### What broke since then, and the commit that every broken question is asked again at

*Written on 25 December, before any score of the second asking was worked out.* BBEH Mini ended with 10 broken replies of 115, MuSR with 1 of
40. None of the first 28 replies to MMLU-Pro broke.

| replies | what broke them | mend |
|---|---|---|
| 1, BBEH's 91st | the answer was the letters of two choices, taken for a sentence cut off in the middle. This is the second fault in the table for BBEH above, and she was still at `19962b52f` | the mend named there |
| 1, MuSR | her model wrote a title and a line saying that it would now look into the question, and stopped. The line was taken out, as it should be. The title left over was then taken for a reply, so she was not asked for another, and a later check left nothing to send | where something was taken out and only titles are left, there is no reply yet, and her turn is asked again |

The second mend is not in `1104fd352`. Every broken question of every benchmark is therefore asked again at `e387d3919`, which holds all the
mends named on this page. It differs from `1104fd352` in one other thing: a sentence counts as telling her something only if it says that
something is so. Nothing had been asked again when this was written. MMLU-Pro is asked at `1104fd352` from its first question to its last.

A question that breaks again is asked again once its cause is mended, until there is a whole answer. An answer that arrived whole is never
asked for again, right or wrong. The report gives both scores: the first asking, with every broken reply counted as a miss, and the score once each has
been answered. It also says how many questions were asked again and how often. Her model alone is treated the same way.

The runner no longer lets the host cool between two questions. It did so before three questions of BBEH, and that cost more time than it won.
Since 04:33 on 25 December it asks one after another. The wait she is told still follows how fast she has been writing.

### What broke in MMLU-Pro and a second time, and the commit for what breaks from here on

*Written on 25 December, before any score of this run was worked out.* MMLU-Pro ended with 1 broken reply of 60. Of the questions asked again
at `e387d3919`, seven of the first 42 had broken a second time by 20:33, for the reasons in the other lines.

| replies | what broke it | mend |
|---|---|---|
| 1 | the reply said "proceeding", an everyday word in a question of law. `PROCEEDING` is also a name in her own code, and a check that keeps such names out of her replies read them without regard to upper and lower case. The whole answer was thrown away | the check knows a name only in the case it is written in |
| 3, IFBench, the second time | she had ended the reply herself. The question asked for at least so many of a thing, which a check could not count, and it called that part missing. She was asked for it three or four more times, each time what she wrote was set aside because the reply already answers the part, and the reply went out with the record of the last of these, which had been cut off | the check says that it cannot tell, what is set aside is not asked for again, and the reply keeps its own record |
| 1, IFBench, both times | the question asks for a yes or a no, and a phrase with a comma stands before it, as in "In winter, is the bridge closed?". A check read it for no such question and refused her one-word answer as too short, twice, and a sentence of a smaller model went out in its place | the check reads the question for what it is |
| 1, IFBench, the second time | she shut herself down while she was answering. The Mac had put its clock forward by 0.07 seconds that afternoon, and the library she asks when a process began then gave a time one whole second later for every process. She took her own process for one that had ended | she reads the time that the system wrote down when the process began |
| 1, IFBench, both times | three sentences were asked for, and she was held to 288 tokens for them. They had to be worked out first, so the reply was cut. It went on in pieces of the same 288 tokens, 34 of them on 25 December, and never ended | more than one sentence sets no limit on her room, and a reply that was cut at a limit does not go on under it |
| 1, IFBench, both times | the question asks for a stretch of its own words to be copied. Her copy was refused because no word in it was new, and then because it ended in the middle of a sentence | the check knows an order to copy, and a copy ends where it was told to |

There are seven mends: these six, and one to a check that read "one-word names" as a call for the word "names" and would have cost two of the three
replies another round. The last of them is `36e401e3f`, "fix(chat): how many sentences does not say how much room they take". It is called the last
mend below, and the record of each answer gives the hash of the commit it was given at. The other 58 broken questions had begun to be asked again at
`e387d3919` by then, and they stay there. The one of MMLU-Pro is asked again at the last mend, together with any that breaks a second time, after her
model alone has been asked IFBench and BBEH Mini. Where a question breaks there too, what broke it is mended and written here before it is asked again.

### What is added where the time allows, and what waits

*Written on 25 December, before any score of this run was worked out.* The report has a date, 27 December. What is left of the time
goes to questions she has never been asked. The order from here on is:

1. The 58 questions that had broken before MMLU-Pro are asked again, as said above.
2. Her model alone, on IFBench and on the 115 questions of BBEH Mini that the whole of her was asked.
3. Her model alone, on the same 40 questions of MuSR, 60 of MMLU-Pro and 300 of SimpleQA that the whole of her was asked. It is asked as it is
   asked BBEH Mini: the question as its only message, private reasoning on, one greedy decode, no tools.
4. MMLU-Pro from its 61st question to its 120th and MuSR from its 41st to its 80th, in the order that drew the first ones. The whole of her answers them at
   the last mend, and her model alone answers the same ones.
5. The whole of her, on the 24 planning puzzles and the 200 questions of SimpleQA that she was asked before.
6. GPQA Diamond, which is new here: the first 100 of its 198 questions in an order drawn the same way, for the whole of her at the last mend and then for her model
   alone, and then the other 98. The wording, the order of the options and the reading of the answer are those of OpenAI's simple-evals (its option
   order for one pass, `random.Random(0)`). A second reading that also takes a letter in bold is given beside it, as for MuSR and MMLU-Pro. The file's SHA-256 is
   `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`. Its authors ask that the questions are kept off the open web, so they
   are not in the published answers.

The clock ends this, never a score. No question is begun after 14:00 PST on 27 December, and nothing is marked before the last one is answered. A set
that was begun counts with every question asked of it, and the report says how many that is. Where a set grew, the score of its first 60 or 40
questions is given too.

Three things wait until after the report: the 40 questions of MuSR, 139 of MMLU-Pro and 26 of MATH-500 and BBEH Mini that she was asked before, the
rest of BBEH Mini for her model alone, and a second asking on a newer version.

### The whole of her goes first

*Written on 26 December, before any score of this run was worked out.* Her model alone answers IFBench at about 30 tokens a second, eight questions
at a time, and that took until 12:36 today. BBEH Mini takes it about ten hours more, where one had been planned. With that, most of the list above would
not have been asked by Sunday. The questions are there to measure the whole of her, so she now goes first and her model alone gets the
time that is left. The new order:

1. The eight questions that broke a second time, at the last mend.
2. The 24 planning puzzles and the 200 questions of SimpleQA that she was asked before.
3. The first 100 questions of GPQA Diamond.
4. MMLU-Pro from its 61st question to its 120th, then MuSR from its 41st to its 80th.
5. The other 98 questions of GPQA Diamond.
6. Her model alone: the same questions of MuSR, MMLU-Pro and SimpleQA first, then the added ones.

Her model alone was stopped on BBEH Mini with 14 of the 115 shared questions answered. Those answers are kept and the rest are asked later. Until then
there is no comparison on BBEH Mini. IFBench and MATH-500 have theirs. The other rules above stand as they were: the clock ends it at
14:00 PST on 27 December, no question is begun after that, and nothing is marked before the last one is answered.

### Her model alone was reading filler

*Written on the afternoon of 26 December, before any score of this run was worked out.* In arm A, 50 of the 300 IFBench replies ended inside the
model's private reasoning. This afternoon the shortest of them was asked again by itself. In its group it had ended after 400 tokens. Alone it
was still being written after 29 minutes. The cause was ours to find, in the library that decodes a group.

Prompts decoded together are filled up on the right to the longest of them. The model keeps a running state in three of every four layers,
and those layers are told each prompt's length so that they stop there. mlx-lm 0.31.3 starts a group with a left padding of nought, then
looks at that alone and never at the lengths. So every prompt shorter than the longest in its group was followed by filler in that state. On a
small model of the same build with made-up weights, the first word after a short prompt was off by 13 to 115 per cent. With the lengths
looked at, it is off by less than one per cent, which is what rounding does. `core/brain/llm/prompt_cache.py` now sees to it, and
`tests/test_a_group_reads_each_prompt_to_its_own_end.py` holds it.

What this touches:

* **Arm A.** All 500 MATH-500, 300 IFBench and 50 BBEH Mini answers were decoded in groups of eight. The 478 of 500 stated above came from
  such groups. All of them are kept and will be published, and none is used for the comparison. The mended runner asks her model again, on the
  requests arm B answered: first the 150 of MATH-500, then IFBench. Both askings are reported.
* **The whole of her.** Not touched. She reads one prompt at a time. Where her worker decodes several drafts at once they are copies of one
  prompt, so there is no filler.
* **Earlier runs in this repository** that decoded different prompts of this model in one group, with `tools/g12_batched.py`: the rounds of G09 among
  them. Their numbers for the model stand as measured, with this fault in them, until they are run again.

The order for the rest of the time: the list above to the end of its fourth point, then arm A's second asking, then the other 98 questions
of GPQA Diamond and her model alone on the added sets. Arm A's second asking is run at the commit that brings this section. It may go on after 14:00 PST on 27
December. If IFBench is not finished when the report is written, the comparison is made on the questions both have answered, taken in the
order of the benchmark's file, and the report says how many.

### Two broken replies the check had missed, and the commit for the last round

*Written on the afternoon of 26 December and finished at 01:58 PST on 27 December, before any score of this run was worked out.* One of the first 40 questions of MuSR stood as answered and was
not. On 25 December at 11:09 her app took the story in it for work on the desktop. The work was refused, and what was sent back was that it had been
refused. The reply's own record says `desktop_objective_failed` and `delivery_state: failed`. The check for broken replies looked at neither. It does
now, and over the 1,324 rows of the first asking it changes this one.

Two faults were behind it, both general. A line of speech in the story was opened with a straight quotation mark and closed with a curly one. The reader of
quotations did not pair them, and read everything after it inside out. And the second half of "he could open the shed and leave the key" was
read as an order to leave the key. Both are mended at `90de72e340`. `tests/test_quotation_boundaries.py` and
`tests/test_a_story_told_is_no_order_to_her.py` hold them, with sentences made up for the purpose.

The second is a puzzle of BBEH Mini, of the kind `bbeh_sarc_triples`, asked on 24 December. It says "your task". Her app took that for a question about the
jobs she has waiting, and sent the list of them in place of the answer she had written. The reply's record holds
`recorded_answer_replacement` and a checksum of the text that stood there before. That text is nowhere in what was sent. The check now
compares the two. Over all 1,423 rows kept by 15:30 it finds this one. In one other puzzle, of the kind `bbeh_nycc`, the list was put in front of her
answer, which is whole behind it, so that reply stands. Only what a message asks or tells her to do is searched for her queue now, and "your task" by itself is no name for it. `tests/test_a_queue_reading_answers_a_question.py` holds that.
Of 18,162 open practice questions, two had met the old wording. The new one was tried on 15,000 of them and met none.

So 61 replies broke in the first asking, where 59 were counted. No reply was graded and no key was read to find this out. What was read is the records, the
length and shape of the replies with the letters hidden, and the words of the two requests that the app had mistaken.

Both questions are asked again in a last round, at `90de72e340`, and so is whatever has broken in the added sets by then. If a new cause has to be
mended first, this page names the later commit.

The order was changed once more on the evening of 26 December, for time. GPQA Diamond stopped after its first 60 questions, and MMLU-Pro went on
from its 61st to its 120th. The last round follows, then arm A's second asking. MuSR from its 41st question to its 80th and GPQA Diamond from its 61st to
its 100th come after that, if the clock leaves room. A set that the clock cuts short is reported with the number asked and stays out of the headline.

Two rows of BBEH Mini also carry a failed delivery. In both, her model used its whole allowance, 26,705 and 27,937 tokens, and reached no answer. They
stay misses, by the rule that was set before the run and holds for arm A too.

### A second asking of three benchmarks, on the night of 27 December

*Written on 27 December 2026 between 16:20 and 18:45 PST, after the scores above were worked out and before any question of this section is
asked.* The scores showed where she lost, and seven causes were faults of ours. A second asking shows what they cost.

1. **She answered some requests without thinking first, and in too little room.** The app decides how much room a reply gets by counting the
   clauses of a request with a pattern of words. A short request got the room of a yes-or-no question, and a reply with that room is written
   without thinking. On 126 of IFBench's 300 requests that is what happened. Sixteen replies also ran out of room and were continued from the
   middle, fourteen of them in that room. Her own reading of a request already knew that something was to be written. It now decides, and a
   demand put as a statement ("the note must be in lowercase") is read as one.
2. **Most of her puzzle readers were built after BBEH Mini was asked.** It was asked at `19962b52f`, a version of 23 December.
3. **Her library had lost its fact boxes and tables, and the numbers inside many sentences.** The import threw away everything in a template
   and every table. Her library is built again from the same dump of 1 December, which was there all along.
4. **Her reviewed formulas could not be reached from a question.** They can now. No question of these three benchmarks is known to need one.
5. **Her app edited pieces of writing she had been asked for.** In a letter or a story, a line such as "you told me last week" was taken out as a
   past she had made up, and "I cannot wait" was replaced as a power she denied having. Nine of IFBench's 300 replies were changed that way, and
   two of the nine came out right. A rule against ending on a question could take the last line as well. The checks now ask whose words they
   are reading.

6. **Her app took the length of a part for the length of the whole reply.** "Every paragraph must be exactly two sentences" was read as a reply
   of two sentences, and a story of 300 words was cut to its first paragraph. This turned up in ten requests made up to try the new version.
   So did a notice she was asked to write that the app took for a pop-up on the screen.
7. **She handed answers she had worked out to her language model to be said again.** The benchmark puts a few lines under every puzzle on how the
   answer is to be given. Her programs took those lines for something still unanswered, so the model wrote the reply. Four kinds of puzzle her
   programs did not read at all with the lines there. The lines are now known for what they are, and a part of her that has the answer gives it.

The first five were found by counting over her records: how many replies were thought about first, which of her programs took a question, how
many library pages have a sentence with a number missing. The seventh was found in the same way. Each question of BBEH Mini was put to her programs
alone, and a count by kind showed one kind where they answered all five and none was marked right. What was wrong was then looked for, and
mended, on puzzles of BBEH that are not in Mini. The wording of a benchmark question was used for none of the repairs, and their tests
use examples made up for the purpose. The questions themselves have been asked before, though, and these repairs were chosen because of how she
did on them. So a gain here shows what the faults cost. It is no measure of how she would do on questions she has not met.

So 105 puzzles she was never asked come first. They are the next five of each kind of BBEH Mini in the order of the rules, for the 21 kinds the whole
of her had not met before the scored run, without the ones `outside_bar/` holds. The file with their ids has the SHA-256
`1db5e3e70ff742eb4b7f56dfc93ae70b890e0f7be4174c33eeec8f380e679d46`. Her puzzle readers were built on questions of these kinds outside Mini. They were
finished before any score of BBEH Mini had been worked out, except for the seventh repair above and what the other development agent has added
since. That work is on mathematics and on how a question's words are read. This is the figure to read as her score at the new version.

The rules:

* The 105 new puzzles first. Then the same questions as in the first asking, all of them and not only the misses: the 300 of SimpleQA, then IFBench
  in the order of the first asking until 05:30 PST on 28 December. The 115 of BBEH Mini come last, if there is time before then. They stood second
  until her programs were put to them alone, which took a minute and had no language model in it. They answered 75, and 73 of those are right. That
  count is given as what it is, and not as a score of the whole of her. The hours go to the two benchmarks where only a full run can tell.
* One version from the first question to the last, named below before it starts, and one library, built before SimpleQA begins. If BBEH
  Mini has to begin before the library is ready, it is asked with the old one, and this page says so. (It was ready at 17:57, before any
  question, and is used for all of them. On 600 practice questions of fact asked of both, the old library had 210 right and the new one 225.)
* The same graders, and no internet, as before. A new copy of her for every 25 questions, which has been asked nothing.
* A reply that breaks is a miss. It is not asked again.
* The new puzzles have a score of their own. It is never added to that of the 115.
* The first scores stay where they are. The second stand beside them, whatever they are, with the version each was asked at. IFBench is compared
  on the requests that both askings reached.
* If the clock ends SimpleQA before its last question, the comparison is made on those it reached, and the page says how many.

The version: `cba0463c188e77755d01193eaf9e847722c2bb4f`, named at 18:45 PST.

**Changed on 27 December at 18:49 PST**, with 3 of the new puzzles asked and no answer of this section read or marked by anybody. Bryan asked that
whatever breaks tonight be mended, and that the results be as up to date by morning as they can be. The other development agent goes on pushing
through the night, and some of its work may change what her own programs answer. Three of the rules above change with that:

* **What breaks is mended, and asked again at the mended version.** Two figures are given: one where the first try that broke is a miss, and
  one where the last answer counts. An answer that is whole and wrong stands.
* **A newer version is taken in between two copies of her,** and named below before anything is asked of it. What she has been asked by then is
  put to her programs alone, at the old version and at the new one. Where the two give different answers, or only one gives any, the whole
  of her is asked that question again. The two answers are compared with each other and not with the right one, so nobody knows whether a
  question asked again was right the first time. The last answer counts, and the count of the first answers stands beside it.
* **After the new puzzles come those of the 115, and of MATH-500's 150, that her programs now answer by themselves.** They answered 75 and 16 of
  them at the version of 18:27, 73 and 16 of those right, so what the whole of her makes of them is no surprise to us. For the rest of the 115
  and the 150 the first reply stands until there is time to ask again. A score put together that way is given as such: so many asked
  again, so many from the first asking. Her programs answered none of the questions of GPQA, MMLU-Pro or MuSR.

**The end moves from 05:30 to 07:00 on 28 December.** Changed at 20:14 on 27 December, with 86 questions asked and none marked. The paper is posted
three hours later than planned, so there is time to ask more of the same questions again. Nothing else in the rules changes: the order stays as it
is, and what has not been asked again by 07:00 keeps its first answer.

**The version from here on: `06c653a85b44f36571039ed597f5c717c4126216`,** named at 21:59 on 27 December, with 104 questions asked and none marked. Her
programs alone answer 6 of the 430 questions compared differently than at `cba0463c18`: 5 of MATH-500 they left open before, and one more of
MATH-500 has other results laid before her model. Those 6 are asked of the whole of her at this version. No other question is asked again for it.

**The version from here on: `5c5ed4d32b07011e48d80ab62678808538b6bfa9`,** named at 22:26 on 27 December, with 239 questions asked. Her programs alone give the same answers
to the 430 questions compared as at `06c653a85b`, so none is asked again for that. The one that broke, of BBEH Mini, is asked again. What is mended:

* **A table with numbered blanks was taken for a list of questions.** One blank was asked for, and the other eleven were counted as questions too. Her
  whole answer was held to have left five of them out, and she wrote on until the asker had gone. Only what is said outside a table is asked now.
* **A rewrite went on after the wait she was given.** Where she has a draft, the rewrite now ends with the wait, and the draft is sent.
* **"Or fewer" and "or more" were read as an exact number.** A good reply of two sentences was sent back for "three sentences or fewer", and one of
  15 words for "10 words or more". "Five words or fewer" was not read as a length at all.
* **A length at the end of a request was given to its last part alone.** "Compare the two and pick one, in exactly two sentences" set no length for
  the reply. This fault came in with the sixth repair above, on the same afternoon.

The last two were found by the project's own tests and tried on requests made up for the purpose. No question of IFBench had been asked in this
asking when they were mended. They were chosen without looking at one.

**Seen early.** The counts were to be read after the end. At 22:09 on 27 December, while the script that marks the answers was being tried, it printed the
counts for the 105 new puzzles and for the BBEH Mini and MATH-500 questions asked again. They were counts by benchmark, with no question among them. The first
two repairs were finished by then, and the last two are about lengths, which those puzzles do not set. The order and the rules stay as they are.

**The version from here on: `d8d4ab20338dbfc00a1f39772568d2df122e2028`,** named at 23:35 on 27 December, with 361 questions asked. Her programs alone give the same answers
to the 430 questions compared as at `5c5ed4d32b`, so none is asked again for that. The one that broke, of SimpleQA, is asked again. What is mended:

* **A year right after a unit was read as a power of it.** "412 km 2023" became kilometers to the power 2,023, a number too large to hold, and the
  whole reply failed with it. A scale that no number can hold is refused now. When one of the parts that look at a question first breaks, the
  question goes to the others.
* **The last clean-up of a reply took out words that belonged to it.** It is there to take out labels and prompt text that her model repeats. It also
  took out lines that only looked like them. On 540 replies to IFEval, which is open for practice, it changed 82 and made 39 right ones
  wrong. Now it changes 4 and makes none wrong.
* **The newest reading of number questions is in.** It reads spoken arithmetic, named figures, and questions about the order of a draw. These
  come from the other agent's commits since `5c5ed4d32b`.

The clean-up was mended on practice replies alone. No question of IFBench has been asked in this asking so far, and none was looked at.

**The version from here on: `0c5c55298e16bddee9717bbab8978571f1f29b1c`,** named at 23:47 on 27 December, with 373 questions asked. Her programs alone give the same answers
to the 430 questions compared as at `d8d4ab2033`, so none is asked again. What is new:

* **Four checks on what she says of herself no longer read the inside of a piece somebody asked for.** "Let's try it again" in a dialogue was taken
  for a reply that had broken down, and a phone's display in a description for a claim to have read the screen. Of 541 published replies to IFEval,
  46 were sent back before and 42 are now. The grader takes the four. It was mended on those replies alone.
* **The other agent's newest reading of number questions:** units in spoken arithmetic, conditions that share a verb, and named sets.

At 23:39 the asking stopped by itself, and it went on at 23:45. The version named above had changed the code that serves her model, so she read some of her
own examples again at the start, and the script that asks did not wait for it. It waits now. No question was lost.

**The version from here on: `8a9e453e829ca2ff29dc2c38b2392b75089adcd8`,** named at 23:56 on 27 December, with 403 questions asked. Her programs alone were compared with
`0c5c55298e` on the 430 questions, and none of their answers changed, so none is asked again. What is new:

* **A reply's length is read in more shapes and beside other demands:** "300+ words", "5 or 6 sentences", "at least 30 sentences and exactly 2 lists".
  Of the 96 word and sentence limits in the public IFEval prompts, 75 were read before and 89 are now. "Fewer than 10 words in your title" no longer
  holds the whole reply to nine words.
* **The other agent's reading of functions given in words,** with the values they are not defined at.

It was settled on IFEval, which is open for practice. No question of IFBench has been asked in this asking so far, and none was looked at.

**28 December. The version from here on: `cb8df405492795cbcc64a359d6c0e6abe84ce4d7`,** named at 00:36, with 498 questions asked and the first question of IFBench
under way. Her programs alone were compared with `8a9e453e82` on the 430 questions, and none of their answers changed. What is new:

* **A pair that a question only names is no longer a comparison to answer.** One reply of the 498 broke, at 00:23. A SimpleQA question quoted a phrase with
  "versus" in it, and the check that a reply covers both sides of a comparison took the phrase for one. It sent her answer back twice, and what went out in
  its place was a line from her library with the request left open. That question is asked again. It was settled on made-up questions.
* **Four changes of the other agent's to how mathematics is read:** sets of whole numbers with bounds, chances over a line or a square, whether a function is
  odd or even, and ratios given in order.

**The version from here on: `7f3f911db34aef10d67ffebac67d7476c6771daf`,** named at 02:23 on 28 December, with 521 questions asked. Her programs alone were compared with `cb8df40549` on the
430 questions. They answer 37 of MATH-500's 150 now, where they answered 23, and nothing else changed. By the rule above, those 14 are asked of the whole
of her, and they come before the rest of IFBench. What is new:

* **The other agent's reading of a problem that comes with directions for its answer.** The sentences of the problem are read together before they are
  split, and amounts are carried from one sentence to the next. It was settled on practice problems from outside the test.
* **A last look at a reply for what was asked of the writing:** no commas, all small letters, words to leave out, the words to end on. On 540 published
  replies to IFEval, which is open for practice, 416 kept every instruction before it and 444 after. It finds nothing to look at in any request of IFBench,
  SimpleQA, BBEH, GPQA, MMLU-Pro or MuSR, counted by a script that shows no question. So no reply is asked again for it.

**Six questions were named and not asked.** The six of MATH-500 named at 21:59 on 27 December stood on a list for the last stage, and the clock would have
ended the asking before it. They are asked now, with the 14.

**The end moves from 07:00 to 08:00 on 28 December.** Changed at 02:23, for one more hour of IFBench. The count of answers given early on 27 December is still
the only one anybody has seen. What has not been asked again by 08:00 keeps its first answer.

**The version from here on: `252b501956be761219ffbdd976054f3d68b6951e`,** named at 03:01 on 28 December, with 548 questions asked. Her programs alone were compared with `7f3f911db3` on the
430 questions. They answer six more of BBEH's, and nothing else changed. By the rule above, those six are asked of the whole of her. A seventh came out
unanswered while other work held the machine, and was answered as before in three further tries, so it is not asked again. What is new:

* **Rules that give way to one another are followed by a program of hers:** a game and its house rules, a policy and its exceptions. It was written on 156
  puzzles of BBEH outside the test. It has 108 of them right, 5 wrong and 43 left open, and had none before.
* **The other agent's reading of numbers told in groups, and of requests in wording not met before.**
* The ends of a set of numbers are no longer passed to a function that can run text as code.

**The version from here on: `4b3adc7d15f00ee16c6894b9dd9817dd9b6c63c9`,** named at 04:45 on 28 December, with 571 questions asked. Her programs alone were compared with `252b501956` on the
430 questions. They answer two more of MATH-500's, and nothing else changed. By the rule above, those two are asked of the whole of her. The puzzle named under the
version before this one came out as a difference once more, and is not asked again. What is new:

* **A calendar can be read again when the request holds a remark put as an order** ("Note that Ana is free on Monday"). A change of 22:55 on 27 December had left every
  such question to the model. None of the 430 answers compared changed by it.
* **The other agent's work on whole numbers that hang on one another, on changes of scale and on matrices.** A limit in it had closed off powers of a matrix past 64, and was
  replaced before this version was named.
* A sum with a pause in it ("8 times 3, minus 7") is read as one sum.

**Which score of the 105 new puzzles is the one to go by.** Said at 03:01, before any answer is marked at the end: the first whole answer to each. One of the 105
broke and has its first whole answer from the second try. The answers given after a later version are counted too, and stand beside that score. A
program written after a puzzle was asked did not have it as a new one, even where it was written on others.

**One question's opening words were seen.** At 03:01 on 28 December, while a log was read to find out why some answers take 20 minutes, it showed the first few
words of a question of IFBench. The time had gone into her model's thinking, and nothing was changed.

**The second asking ended at 08:00 on 28 December.** Its results are in [G12_SECOND_ASKING_RESULT_2026-12-28.md](G12_SECOND_ASKING_RESULT_2026-12-28.md).
