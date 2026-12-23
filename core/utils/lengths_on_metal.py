"""How a text is padded for a PyTorch model that reads it on Apple's graphics chip.

PyTorch compiles programs there for each new shape of input and keeps them for as long as the process lives. A model
given texts one at a time, each at its own length, so keeps programs for every length it has ever met. Padded to a
multiple of a few tokens, it meets few.

MEASURED 12 December 2026 with her sentence encoder, texts one at a time. Sixty lengths not met before took 691 MB, 11.5
MB each, and the same lengths again took none. Over 600 texts what was held rose from 1.8 to 5.0 GB; padded, it stood
between 2.0 and 3.1. Her main process had come to 12 GB, which put her practice off for hours at a time. Padded or not,
each of 50 texts agreed with the same text read on the processor at cosine 0.9997 or better. With her reader of
entailment, 150 pairs left 1.7 GB more held, and 0.6 padded; no chance it read was further than 0.004 from the
processor's, against 0.003 unpadded.

Padding here is of a text read alone. Texts read together on this chip come out wrong, padded or not
(EmbeddingEngine._encode_model_payload).
"""
from __future__ import annotations

from typing import Any

__all__ = ["A_MULTIPLE_OF", "padding_for", "reader_device"]

#: Thirty-two measured no better: 3.2 GB held after 150 texts either way.
A_MULTIPLE_OF = 64


def padding_for(device: Any) -> dict[str, int]:
    """What a tokenizer is told besides its texts for a model on ``device``; nothing where it is not that chip."""
    return {"pad_to_multiple_of": A_MULTIPLE_OF} if str(device or "").casefold().startswith("mps") else {}


def reader_device(config: Any, *, mps_available: bool) -> str:
    """Keep affected encoder architectures on the CPU before allocation."""
    # DeBERTa-v2 also serves v3 weights. Its linear layer can abort the
    # Python process in MPSNDArrayMatMul even with float32 and padded inputs.
    # The CPU runs the same weights. MPS exceptions cannot catch SIGABRT.
    model_type = str(getattr(config, "model_type", "")).casefold()
    if model_type in {"deberta", "deberta-v2", "deberta-v3"}:
        return "cpu"
    return "mps" if mps_available else "cpu"
