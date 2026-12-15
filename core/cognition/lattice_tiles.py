"""Sparse permutations of rectangular tiles in arbitrary integer dimensions."""
from __future__ import annotations

from math import prod

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.integer_affine_frame import AffineProofLimit, AffineWork


class TileRegion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tile: list[int] = Field(min_length=1, max_length=32)
    bounds: list[list[int]] = Field(min_length=1, max_length=32)


class LatticeTilesSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tile_shape: list[int] = Field(min_length=1, max_length=32)
    grid_shape: list[int] = Field(min_length=1, max_length=32)
    cycles: list[list[list[int]]] = Field(max_length=256)
    regions: list[TileRegion] = Field(default_factory=list, max_length=256)

    def prove(self, *, fuel: int, max_bits: int = 4096) -> dict[str, object]:
        """Transport every tile-local position and evaluate requested regions."""
        work = AffineWork(fuel, max_bits)
        try:
            return self._prove(work)
        except AffineProofLimit as exc:
            return {"status": "unresolved", "reason": str(exc), "proof_steps": work.spent}

    def _prove(self, work: AffineWork) -> dict[str, object]:
        dimensions = len(self.grid_shape)
        if len(self.tile_shape) != dimensions or any(n <= 0 for n in (*self.grid_shape, *self.tile_shape)):
            raise ValueError("tile and grid shapes must agree and be positive")
        work.check(*self.grid_shape, *self.tile_shape)

        def tile_location(coordinates: list[int]) -> tuple[int, ...]:
            if len(coordinates) != dimensions or any(
                not 0 <= i < size for i, size in zip(coordinates, self.grid_shape, strict=True)
            ):
                raise ValueError("tile lies outside the grid")
            return tuple(coordinates)

        destination = {}
        for cycle in self.cycles:
            if len(cycle) < 2:
                raise ValueError("a cycle needs at least two tiles")
            work.charge(len(cycle) * dimensions)
            orbit = tuple(map(tile_location, cycle))
            if len(set(orbit)) != len(orbit) or any(tile in destination for tile in orbit):
                raise ValueError("the listed permutation cycles must be disjoint")
            destination.update(zip(orbit, orbit[1:] + orbit[:1], strict=True))

        tiles, per_tile = prod(self.grid_shape), prod(self.tile_shape)
        population = tiles * per_tile
        work.check(population)
        moved = []
        for region in self.regions:
            work.charge(dimensions)
            source = tile_location(region.tile)
            target = destination.get(source, source)
            if len(region.bounds) != dimensions or any(
                len(pair) != 2 or not 0 <= pair[0] <= pair[1] < size
                for pair, size in zip(region.bounds, self.tile_shape, strict=True)
            ):
                raise ValueError("a reused region must lie within its source tile")
            box = [(lo + i * size, hi + i * size) for (lo, hi), i, size
                   in zip(region.bounds, target, self.tile_shape, strict=True)]
            moved.append({"source_tile": source, "target_tile": target, "global_bounds": box})
        seam = self._changed_seam(destination, work)
        return {
            "status": "proved", "positions": population, "moved_positions": len(destination) * per_tile,
            "regions": moved, "proof_steps": work.spent,
            "unit_adjacency_preserved": seam is None, "seam_counterexample": seam,
            "scope": "tile-local coordinate transport; cross-tile and world-fixed constraints require separate proof",
        }


    def _changed_seam(
        self, destination: dict[tuple[int, ...], tuple[int, ...]], work: AffineWork,
    ) -> dict[str, object] | None:
        # Only edges incident on a moved tile can change. Along an interface,
        # every adjacent pair has the same difference after translation.
        for tile, image in destination.items():
            for axis, size in enumerate(self.grid_shape):
                for step in (-1, 1):
                    if not 0 <= tile[axis] + step < size:
                        continue
                    neighbor = (*tile[:axis], tile[axis] + step, *tile[axis + 1:])
                    other = destination.get(neighbor, neighbor)
                    work.charge(len(tile))
                    difference = tuple(
                        (right_image - right - left_image + left) * length + (step if index == axis else 0)
                        for index, (left, right, left_image, right_image, length)
                        in enumerate(zip(tile, neighbor, image, other, self.tile_shape, strict=True))
                    )
                    if sum(map(abs, difference)) != 1:
                        return {"from_tile": tile, "to_tile": neighbor, "seam_axis": axis,
                                "old_difference": tuple(step if i == axis else 0 for i in range(len(tile))),
                                "image_difference": difference}
        return None


def describe_tile_permutation(result: dict[str, object]) -> str:
    summary = (f"The tile permutation transports {result['moved_positions']} of {result['positions']} positions "
               "by preserving every offset inside each tile.")
    if result["unit_adjacency_preserved"]:
        return summary + " Undirected unit adjacency is preserved."
    return summary + " The receipt shows a seam where unit adjacency changes."
