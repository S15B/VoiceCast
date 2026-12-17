"""Sample-grid planning for bounded ASR windows."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..audio.decode import SAMPLE_RATE


DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_OVERLAP_SECONDS = 5.0
MAX_WINDOW_SECONDS = 30.0


@dataclass(frozen=True)
class WindowSpec:
    index: int
    start_seconds: float
    end_seconds: float
    start_sample: int
    end_sample: int
    samples: int

    @property
    def duration_seconds(self) -> float:
        return self.samples / SAMPLE_RATE


def _finite_nonnegative(value: float) -> bool:
    return math.isfinite(value) and value >= 0.0


def plan_windows(
    interval_start: float,
    interval_end: float,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    sample_rate: int = SAMPLE_RATE,
) -> list[WindowSpec]:
    """Plan bounded overlapping windows on the 16 kHz sample grid."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE}")
    if not (_finite_nonnegative(interval_start) and math.isfinite(interval_end)):
        raise ValueError("interval bounds must be finite and non-negative")
    if interval_end <= interval_start:
        raise ValueError("interval end must be greater than interval start")
    if not math.isfinite(window_seconds) or window_seconds <= 0.0:
        raise ValueError("window_seconds must be finite and positive")
    if window_seconds > MAX_WINDOW_SECONDS + 1e-9:
        raise ValueError(f"window_seconds must not exceed {MAX_WINDOW_SECONDS}")
    if not _finite_nonnegative(overlap_seconds) or overlap_seconds >= window_seconds:
        raise ValueError("overlap_seconds must satisfy 0 <= overlap < window_seconds")

    start_sample = int(round(interval_start * sample_rate))
    end_sample = int(round(interval_end * sample_rate))
    if end_sample <= start_sample:
        raise ValueError("interval is shorter than one sample")
    win_samples = int(round(window_seconds * sample_rate))
    step_samples = int(round((window_seconds - overlap_seconds) * sample_rate))
    if win_samples < 1 or step_samples < 1:
        raise ValueError("window and overlap must span at least one sample")

    total_samples = end_sample - start_sample
    windows: list[WindowSpec] = []
    pos = 0
    index = 0
    while pos < total_samples:
        rel_end = min(pos + win_samples, total_samples)
        abs_start = start_sample + pos
        abs_end = start_sample + rel_end
        windows.append(
            WindowSpec(
                index=index,
                start_seconds=abs_start / sample_rate,
                end_seconds=abs_end / sample_rate,
                start_sample=abs_start,
                end_sample=abs_end,
                samples=abs_end - abs_start,
            )
        )
        if rel_end >= total_samples:
            break
        pos += step_samples
        index += 1
    return windows
