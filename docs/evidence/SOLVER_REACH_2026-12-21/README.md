# Her solvers' largest answers, worked out a second way

Three scripts ask her solvers for the largest results on record and work each one out again by another method. They call her code
only to put the question. Each also has small versions, small enough to list or play out in full, that hold both methods to a
count that can be checked by hand.

| Script | Asks about | Rows | Right |
| --- | --- | ---: | ---: |
| `recheck.py` | how many settings are really different when dials can be swapped or turned, up to 10^512 settings | 6 | 6 |
| `recheck_games.py` | games and policies, up to a pile of 10^120 | 13 | 13 |
| `recheck_positions.py` | finding one place among 10^360, and choosing what to measure | 7 | 7 |

The JSON files are the runs of 21 and 22 December 2026, and name the commit where the script records it. All three were run again
on 22 December 2026 at `2c1cf8c16`, with the same result.

To run one:

```bash
python docs/evidence/SOLVER_REACH_2026-12-21/recheck.py . /tmp/recheck.json
```

`recheck_positions.py` takes the commit as a third argument.

A large space is not a hard question. Each of these has a rule that covers the whole space, and the solver's work is to find the
rule and prove that it applies.
