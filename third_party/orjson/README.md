# orjson 3.13.0 with its four published flaws fixed

<!-- reader-navigation:start -->
> Some pages explain how to use Aura. Others record a past result, list open work, or give the rules for a test.
>
> The date and type of document tell you how to use it. If an old plan calls a test upcoming, look for its result in the current status page.
>
> [Plain-language guide](../../docs/PLAIN_ENGLISH_GUIDE.md#documentation) · [Terms and examples](../../docs/VARIABLES_EXPLAINED.md#documentation) · [Evidence and related work](../../docs/DEMOS_AND_RELATED_WORK.md#measurement)
> [All docs](../../docs/DOCUMENTATION_INDEX.md) · [Glossary](../../docs/GLOSSARY.md) · [Worked formulas](../../docs/FORMULAS.md)
<!-- reader-navigation:end -->

On 10 December 2026 Trail of Bits published four flaws in orjson, the JSON library chromadb and stanza bring into
Aura's environment. Every release up to 3.13.0 has them, and the maintainer had not answered by the time the post went
out. This folder holds a fix written against the 3.13.0 source, the attacks that check it, and a script that builds it.

Aura's own code does not import orjson, so `requirements/core.txt` no longer lists it. Her environment still gets it
with chromadb and stanza (`requirements/ml.txt`), and that copy is the one this build replaces.

## What was wrong, and what changed

| Advisory | What an attacker could do | The fix |
|---|---|---|
| PYSEC-2026-4403 | Make one object key decode as another: after `{"admin": false}`, `{"group:tkim2bobgfja6gmln7n": true}` decoded as `{"admin": true}`. The key cache was found by a 64-bit hash and trusted the hash alone. | A cached key is used only when its bytes equal the key's. A different key with the same hash takes its place in the cache. |
| PYSEC-2026-4404, -4406 | Make `dumps` write past the end of its buffer. Each write trusted room a list or dict had reserved when it opened, and an escaped string (six bytes for a control character) used that room up. | Every write the serializer makes first asks for its own room. The fixed buffer used for small values stops the program rather than write past its end. |
| PYSEC-2026-4405 | Make `loads` read memory freed and reused, through a released `memoryview`. | A `bytearray` or `memoryview` input is read through an export of its buffer, held until it has been read. Getting that export refuses a released view, and holding it refuses a resize, as CPython refuses both to any holder of a buffer. |

## How it was checked

`attacks.py` makes each attack in a process of its own, so a crash counts against the build rather than stopping the
run. Results on an M-series Mac:

| Build | Python | key cache | released view | resized while read | serializer room |
|---|---|---|---|---|---|
| orjson 3.13.0 from PyPI | 3.11 | broken | broken | broken | process died (signal 11) |
| this build | 3.11 | held | held | held | held |
| orjson 3.13.0 from PyPI | 3.12 | broken | broken | not reached | broken |
| this build | 3.12 | held | held | not reached | held |

"Not reached": from Python 3.12 the garbage collector runs only between bytecodes, so nothing can resize the input
while `loads` reads it. On 3.11 and earlier it runs during allocation, and the attack works.

orjson's own test suite gives 1623 passed and 22 skipped for both this build and the PyPI release.

Speed was measured against 3.13.0 built from the same source with the same toolchain, best of 15 runs, alternating
the two builds four times:

| Fixture | dumps | loads |
|---|---|---|
| twitter | +3.2% | +7.7% |
| github | +3.5% | +5.9% |
| citm_catalog | +6.4% | +4.4% |
| canada | +6.9% | -0.5% |

The machine was running other work at the time, so differences of a few percent are within its noise. PyPI's wheels
are built with nightly Rust and SIMD features, and are faster than either build here.

## Build and install

```bash
third_party/orjson/build.sh /path/to/python
```

The script clones orjson at its 3.13.0 tag, applies `aura-security-3.13.0.patch`, and builds a wheel named
`3.13.0+aura.1`. The `+aura.1` is a local version, so it is never taken for an upstream release. It needs git, cargo
and the network, and installs nothing. To install the wheel it prints and check it:

```bash
/path/to/python -m pip install --no-deps --force-reinstall <wheel>
```

```bash
/path/to/python -I third_party/orjson/attacks.py
```

Trail of Bits publish a fork of their own, meteorjson. This patch was written separately, from the source, and is
held to the attacks above.

## License

orjson is licensed "MPL-2.0 AND (Apache-2.0 OR MIT)". Every file the patch changes is under the Mozilla Public License
2.0, and so is the patch. The one file it removes, orjson's buffer.rs in src/ffi, was under the Apache License 2.0 or the MIT
license.
