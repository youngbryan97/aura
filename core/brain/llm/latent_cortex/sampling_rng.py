"""Stateless random keys for seeded recurrent categorical decoding."""

from __future__ import annotations

from typing import Final

SAMPLING_RNG_ALGORITHM: Final = "mlx_categorical_uint32_seed_and_draw_v2"
_UINT32_LIMIT: Final = 1 << 32


def draw_key_seed(seed: int, draw: int) -> int:
    """Pack the seed and draw into the two words of an MLX key without collisions."""
    if type(seed) is not int or not 0 <= seed < _UINT32_LIMIT:
        raise ValueError("sampling seed must be an unsigned 32-bit integer")
    if type(draw) is not int or not 0 <= draw < _UINT32_LIMIT:
        raise ValueError("sampling draw must be an unsigned 32-bit integer")
    return (seed << 32) | draw
