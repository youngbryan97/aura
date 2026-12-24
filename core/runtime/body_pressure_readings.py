"""Read the CPU and memory measurements published in the body state."""

from collections.abc import Mapping
from math import isfinite


def finite_reading(value: object) -> float | None:
    """Treat absent and invalid sensor values as missing observations."""
    if type(value) in (int, float):
        try:
            return float(value) if isfinite(value) else None
        except OverflowError:
            return None
    return None


def published_host_pressures(hardware: Mapping[str, object]) -> dict[str, tuple[float, float | None]]:
    """Return normalized pressures with their original acquisition times."""
    readings = {}
    for pressure, value_key, sensor in (
        ("cpu_pressure", "cpu_usage", "cpu"),
        ("memory_pressure", "vram_usage", "memory"),
    ):
        value = finite_reading(hardware.get(value_key))
        if value is None or hardware.get(f"{sensor}_observed") is False:
            continue
        stamp = finite_reading(hardware.get(f"{sensor}_sampled_at"))
        readings[pressure] = max(0.0, min(value / 100.0, 1.0)), stamp
    return readings
