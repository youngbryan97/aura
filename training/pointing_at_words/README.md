# What her reader of ordinary requests is taught

<!-- reader-navigation:start -->
> Aura can learn a small program from examples. It keeps a program after it passes checks, then can call it again on a similar request.
>
> Keeping a checked method can save work the next time. A bad match can also send an answer off course. After learning how to count days between dates, Aura answered three new date questions using the method the next day.
>
> [Plain-language guide](../../docs/PLAIN_ENGLISH_GUIDE.md#learning) · [Terms and examples](../../docs/VARIABLES_EXPLAINED.md#learning) · [Evidence and related work](../../docs/DEMOS_AND_RELATED_WORK.md#learning)
> [All docs](../../docs/DOCUMENTATION_INDEX.md) · [Glossary](../../docs/GLOSSARY.md) · [Worked formulas](../../docs/FORMULAS.md)
<!-- reader-navigation:end -->

`tools/teach_her_to_point.py` reads these files. The reader they teach points at words of a message or says that they are not there.

| File | Rows | What they are |
|---|---|---|
| `requests.jsonl` | 1,478 | Requests, with the place of each input marked. 652 were written for this, about her tools and invented ones. The 826 marked `older` come from the binder's earlier test sets and tests, one for each sentence shape. |
| `nothing.jsonl` | 1,199 | Lines that ask for nothing. 677 marked `older` come from the project's tests. 103 name a line of the film corpus by its number, each one a line that an earlier reader took for a request. The rest were written for this. |
| `waits.jsonl` | 199 | Words put before or after a request that make it wait, such as "if the tests pass", and words that only sound as if they did, such as "as you know". |
| `beside.jsonl` | 124 | Things asked beside a request that no tool answers, such as "what do you make of it?". They are put before or after a request. |
| `frames.jsonl` | 88 | Words that go round a request and settle whether it is asked for, such as "Don't {}". The same request is met in both kinds. |
| `others.json` | | The invented tools, each with what is wanted of it. |

The earlier test sets are therefore used up. They can show that this reader still reads what it was taught, and say nothing of how it reads new
wording.

The six sets written by Gemini and ChatGPT on 22 December 2026 are in none of these files. No sentence of theirs is a lesson. With names, numbers,
paths and quoted text taken out, five of their 240 sentences have the shape of one. Four of the six were read while the reader was built. The other two
were scored once, after it was frozen.
