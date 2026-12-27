# Everyday examples, 26 December 2026

Small jobs put to Aura's rule language and to her solver, so that a reader can see what they do on something familiar. No language model is called in any of them. They were chosen after the larger runs and prove nothing that those runs do not.

| Script | What it does | Output |
| --- | --- | --- |
| `everyday.py` | Nine jobs written with the 18 operations, each next to the same job in Python | `everyday.txt` |
| `fares.py` | Two sets of receipts. She fits a rule to each, tests it on receipts held back, and compares the two rules | `fares.txt` |
| `blocks.py` | One puzzle about stacking blocks and the same puzzle under random names, matched from positions and moves | `blocks.txt` |
| `everyday_counts.py` | Different boxes of a dozen donuts, and different ways to paint a block, each against a formula or a full list | `everyday_counts.json` |

Run one with the path of a checkout as its argument, for example `python everyday_counts.py ~/aura`. The first three ran at commit `5ee1c643d` and the last at `1de6e61fa`.
