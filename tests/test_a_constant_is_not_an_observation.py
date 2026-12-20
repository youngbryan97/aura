"""A felt-thought trace says whether it belongs to the reply it is read beside.

It was labelled "last reply (measured)" on the strength of a recent timestamp, which says a measurement exists, not that
it belongs to the reply the line attributes it to. The other line this file held, that somebody was there, is now told to
her finitude only by the phase that runs when somebody has spoken (tests/test_what_a_moment_weighs.py).
"""
from __future__ import annotations

import time
from pathlib import Path

from core.brain.llm.context_assembler import ContextAssembler

ROOT = Path(__file__).resolve().parents[1]


def test_an_unbound_trace_does_not_claim_to_be_this_reply(monkeypatch):
    import core.being.thought_interoception as ti

    class Trace:
        timestamp = time.time()
        fluency = 0.8
        felt_confidence = 0.7
        ambivalence = 0.1
        strain = 0.2
        bound = False

    class Engine:
        @staticmethod
        def last(foreground_only=False):
            return Trace()

    monkeypatch.setattr(ti, "get_thought_interoception", lambda: Engine())

    block = ContextAssembler._build_felt_thought_block(compact=True)

    assert "not bound to this reply" in block
    assert "last reply (measured)" not in block


def test_a_bound_trace_is_the_reply(monkeypatch):
    import core.being.thought_interoception as ti

    class Trace:
        timestamp = time.time()
        fluency = 0.8
        felt_confidence = 0.7
        ambivalence = 0.1
        strain = 0.2
        bound = True

    class Engine:
        @staticmethod
        def last(foreground_only=False):
            return Trace()

    monkeypatch.setattr(ti, "get_thought_interoception", lambda: Engine())

    block = ContextAssembler._build_felt_thought_block(compact=True)

    assert "last reply (measured)" in block
    assert "not bound" not in block
