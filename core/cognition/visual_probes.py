"""Propose bounded trial locations from a screenshot, with no control inventory claim."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class VisualProbes:
    fingerprint: str
    centers: tuple[tuple[int, int], ...]
    appearances: tuple[str, ...]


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
        if not any(abs(x - a) <= 2 and abs(y - b) <= 2 for a, b in centers):
            patch = hashlib.sha256(f"{width}x{height}:".encode())
            patch.update(rgb[rows, cols].tobytes())
            centers[x, y] = patch.hexdigest()
            if len(centers) > 32:
                raise ValueError("too many possible trial targets")
    ordered = tuple(sorted(centers, key=lambda point: (point[1], point[0])))
    return VisualProbes(frame.hexdigest(), ordered, tuple(centers[point] for point in ordered))
