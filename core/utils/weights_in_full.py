"""How a PyTorch model of hers is loaded: in full precision, whatever precision its file is in.

The library that loads a model sets the precision new numbers get, does its work, and puts back the one it found. That
setting belongs to the whole process. So while a file in half precision loads, every other thread gets half precision
too, and two loads that overlap can put back each other's.

LIVE 22 December 2026, 16:36 and 16:37: her process was killed twice as she started, by an assertion in Apple's code that
no Python can catch ("Destination NDArray and Accumulator NDArray cannot have different datatype"). Her readers were
loading side by side, and one of the files is in half precision. MEASURED the same evening with two of them loaded at
once, over and over: the 37th time one came out with 69 of its 200 weights in half precision, and reading with it on the
chip ended the process with that assertion. Both loaded in full, 74 times: none came out mixed. One reading while the
other loaded, in full: 111 readings beside 69 loads, and each was the same as the first.

A model that is to be held in half is loaded in full and its weights are put back afterwards.
"""
from __future__ import annotations

from typing import Any

__all__ = ["held_at", "in_full"]


def in_full() -> dict[str, Any]:
    """What ``from_pretrained`` is told besides the model's name."""
    import torch

    return {"dtype": torch.float32}


def held_at(model: Any, precision: str) -> Any:
    """``model`` with its weights at ``precision``, a name such as ``bfloat16``. What it works out for itself, such as the
    positions of words, stays in full, as the library leaves it. Her sentence encoder loaded so gives the same vectors to
    the last bit as one loaded in half."""
    import torch

    for weight in model.parameters():
        weight.data = weight.data.to(getattr(torch, precision))
    return model
