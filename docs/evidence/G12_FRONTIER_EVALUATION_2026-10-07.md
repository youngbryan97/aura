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
