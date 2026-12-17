"""Measure compiled retrograde and compare it to a local Syzygy WDL reference.

python-chess and the selected .rtbw files are supplied to the evaluator.
Aura's production solver does not load them. Run a single material class
per process to measure its peak memory, including dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.agency.pieces_by_their_kind import FIRST, SECOND  # noqa: E402
from core.agency.what_a_small_ending_comes_to import an_ending_worked_out  # noqa: E402
from tests.fixtures.a_game_of_pieces_to_learn import CHESS  # noqa: E402

MATERIAL = {
    "KQvK": ("Q", ""),
    "KRvK": ("R", ""),
    "KPvK": ("P", ""),
    "KQvKR": ("Q", "R"),
    "KBNvK": ("BN", ""),
    "KQQvK": ("QQ", ""),
    "KQQQvK": ("QQQ", ""),
}


def audit(material: str, tables: Path, *, seconds: float, samples: int, seed: int, workers: int = 1) -> dict:
    import chess
    import chess.syzygy

    left, right = MATERIAL[material]
    pieces = tuple(sorted([(FIRST, kind) for kind in "K" + left] + [(SECOND, kind) for kind in "K" + right]))
    reference_files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(tables.glob("*.rtbw")) if path.stem in MATERIAL or path.stem in {"KBvK", "KNvK"}}
    if material + ".rtbw" not in reference_files:
        raise ValueError(f"Missing reference file {material}.rtbw.")
    types = tuple((chess.WHITE if side == FIRST else chess.BLACK, chess.PIECE_SYMBOLS.index(kind.lower()))
                  for side, kind in pieces)
    began = time.perf_counter()
    result = an_ending_worked_out(CHESS, pieces, seconds=seconds, workers=workers)
    build_seconds = time.perf_counter() - began
    receipt = {
        "material": material,
        "complete": result.complete,
        "rules": result.rules,
        "placement_slots": len(result.values),
        "raw_value_bytes": result.values.nbytes,
        "build_seconds": round(build_seconds, 3),
        "workers_requested": workers,
        "reference_sha256": reference_files,
        "scope": "board placements with cleared castling and en passant rights, zero clock and empty history",
    }
    compared = mismatches = cursed = 0
    counterexamples = []
    if result.complete:
        began = time.perf_counter()
        board = chess.Board.empty()
        addresses = (range(len(result.values)) if samples == 0 else
                     np.random.default_rng(seed).choice(len(result.values), min(samples, len(result.values)), replace=False))
        with chess.syzygy.open_tablebase(str(tables)) as table:
            for address in addresses:
                placement, turn = divmod(int(address), 2)
                squares = [(placement >> (6 * i)) & 63 for i in reversed(range(len(types)))]
                if len(set(squares)) != len(types) or any(
                    types[i] == types[i - 1] and squares[i] < squares[i - 1] for i in range(1, len(types))
                ):
                    continue
                board.clear_board()
                board.turn = chess.WHITE if turn == FIRST else chess.BLACK
                for square, (color, kind) in zip(squares, types, strict=True):
                    board.set_piece_at(square, chess.Piece(kind, color))
                if not board.is_valid():
                    continue
                reference = table.probe_wdl(board)
                if not board.turn:
                    reference = -reference
                predicted = int(np.sign(result.values[address]))
                expected = (reference > 0) - (reference < 0)
                compared += 1
                cursed += abs(reference) == 1
                if predicted != expected:
                    mismatches += 1
                    if len(counterexamples) < 8:
                        counterexamples.append({"fen": board.fen(), "computed": predicted, "syzygy_wdl": reference})
        receipt["verification_seconds"] = round(time.perf_counter() - began, 3)
        if result.values.nbytes <= 128 * 1024**2:
            receipt["packed_value_bytes"] = len(result.as_bytes())
        receipt["values_sha256"] = hashlib.sha256(memoryview(result.values.astype("<i2", copy=False))).hexdigest()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {**receipt, "comparison": "all_placements" if not samples else "sampled_addresses",
            "samples_requested": samples, "sample_seed": seed, "compared": compared, "wrong": mismatches,
            "reference_cursed": cursed, "counterexamples": counterexamples,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=MATERIAL)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--samples", type=int, default=0, help="Address sample size. Zero checks every address.")
    parser.add_argument("--seed", type=int, default=163)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or not 0 <= args.samples <= 1_000_000 or args.seed < 0:
        parser.error("Supply a positive budget up to 3600 seconds and a sample count from zero to one million.")
    if args.material == "KQQQvK" and args.samples == 0:
        parser.error("Choose a finite address sample for this material. The C checker exhausts its legal placements.")
    print(json.dumps(audit(args.material, args.tables, seconds=args.seconds,
                           samples=args.samples, seed=args.seed, workers=args.workers), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
