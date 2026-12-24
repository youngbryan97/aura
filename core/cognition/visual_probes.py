"""Propose bounded trial locations from a screenshot, with no control inventory claim."""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class VisualProbes:
    fingerprint: str
    centers: tuple[tuple[int, int], ...]
    appearances: tuple[str, ...]
    scale_classes: tuple[str, ...]
    palette_classes: tuple[str, ...]
    disjoint: bool


def _block_size(crop: np.ndarray) -> int:
    """Largest square tile that repeats one RGB value within every block.

    Edge coordinates include one extra row and column on the far side.
    Preserve those samples separately, including any changes along them.
    """
    height, width = crop.shape[:2]
    size = math.gcd(width - 1, height - 1)
    if size == 1:
        return 1
    changes_x = np.any(crop[:, 1:] != crop[:, :-1], axis=(0, 2))
    changes_y = np.any(crop[1:] != crop[:-1], axis=(1, 2))
    for changes in (changes_x, changes_y):
        size = int(np.gcd.reduce(np.flatnonzero(changes) + 1, initial=size))
    return size


def _palette_class(grid: np.ndarray) -> str:
    """Record where RGB values agree, so a one-to-one palette change preserves the pattern."""
    if grid.size > 3 * 65_536:
        return ""
    red, green, blue = grid.astype(np.uint32).transpose(2, 0, 1)
    colors = (red << 16) | (green << 8) | blue
    _, first, positions = np.unique(colors.reshape(-1), return_index=True, return_inverse=True)
    if not 2 <= len(first) <= 96:
        return ""
    order = np.argsort(np.argsort(first)).astype(np.uint8)
    height, width = grid.shape[:2]
    key = hashlib.sha256(f"palette-grid.v1:{width}x{height}:".encode())
    key.update(order[positions].tobytes())
    return key.hexdigest()


def _appearance_classes(crops: tuple[np.ndarray, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Remove only exact pixel repetition at a common scale for the whole set."""
    scale = math.gcd(*(_block_size(crop) for crop in crops))
    signatures, palettes = [], []
    for crop in crops:
        # The stride divides both dimensions minus one, so it also
        # retains the trailing boundary and its corner.
        grid = crop[::scale, ::scale]
        h, w = grid.shape[:2]
        key = hashlib.sha256(f"rgb-grid.v1:{w}x{h}:".encode())
        key.update(grid.tobytes())
        signatures.append(key.hexdigest())
        palettes.append(_palette_class(grid))
    return tuple(signatures), tuple(palettes)


def visual_probes(png: bytes, viewport: tuple[int, int]) -> VisualProbes:
    """Find enclosed, contrasting regions in one viewport of a resettable experiment.

    The fingerprint covers the complete RGB image. Even when the regions are
    unchanged, a changed status elsewhere makes the reading different.
    """
    from PIL import Image
    from scipy import ndimage

    wide, tall = viewport
    if min(wide, tall) < 1 or wide * tall > 2_100_000 or len(png) > 10_000_000:
        raise ValueError("trial image outside the observation budget")
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.size != viewport:
            raise ValueError("image scale or viewport changed")
        rgb = np.asarray(image.convert("RGB"))
    frame = hashlib.sha256(f"{wide}x{tall}:".encode())
    frame.update(rgb)
    # Check each channel. Equal luminance does not imply equal colour.
    edge = np.zeros((tall, wide), dtype=bool)
    for channel in range(3):
        plane = rgb[:, :, channel].astype(np.int16)
        edge[1:, :] |= np.abs(np.diff(plane, axis=0)) >= 32
        edge[:, 1:] |= np.abs(np.diff(plane, axis=1)) >= 32
    components, count = ndimage.label(edge, structure=np.ones((3, 3), dtype=bool))
    if count > 8192:
        raise ValueError("too many separate edges")
    centers = {}
    boxes = []
    disjoint = True
    examined = 0
    for index, region in enumerate(ndimage.find_objects(components), start=1):
        if region is None:
            continue
        rows, cols = region
        width, height = cols.stop - cols.start, rows.stop - rows.start
        if min(width, height) < 16 or width * height > wide * tall // 3:
            continue
        if not cols.start or not rows.start or cols.stop == wide or rows.stop == tall:
            continue
        # Only closed boundaries containing their centre are hypotheses.
        examined += width * height
        if examined > 4 * wide * tall:
            raise ValueError("overlapping regions exceed the observation budget")
        mask = components[rows, cols] == index
        inside = ndimage.binary_fill_holes(mask) & ~mask
        if not inside[height // 2, width // 2] or inside.sum() < width * height * 0.4:
            continue
        x, y = cols.start + width // 2, rows.start + height // 2
        # A surrounding panel can itself have a contrasting edge and
        # centre. Its children and that panel are not independent choices.
        if any(cols.start < right and left < cols.stop and rows.start < bottom and top < rows.stop
               for left, top, right, bottom in boxes):
            disjoint = False
        if not any(abs(x - a) <= 2 and abs(y - b) <= 2 for a, b in centers):
            boxes.append((cols.start, rows.start, cols.stop, rows.stop))
            patch = hashlib.sha256(f"{width}x{height}:".encode())
            patch.update(rgb[rows, cols].tobytes())
            centers[x, y] = (patch.hexdigest(), rgb[rows, cols])
            if len(centers) > 32:
                raise ValueError("too many possible trial targets")
    ordered = tuple(sorted(centers, key=lambda point: (point[1], point[0])))
    appearances = tuple(centers[point][0] for point in ordered)
    classes, palettes = _appearance_classes(tuple(centers[point][1] for point in ordered))
    return VisualProbes(frame.hexdigest(), ordered, appearances, classes, palettes, disjoint)
