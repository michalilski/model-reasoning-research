"""Bootstrap statistics for repeated and paired runs."""

from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 5000


@dataclass(frozen=True)
class Estimate:
    """Mean with a percentile-bootstrap confidence interval."""

    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.2f} [{self.low:.2f}, {self.high:.2f}]"


def bootstrap_mean(
    values: list[float], confidence: float = 0.95, resamples: int = DEFAULT_RESAMPLES, seed: int = 0
) -> Estimate:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(resamples, data.size), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Estimate(float(data.mean()), float(low), float(high), int(data.size))


def paired_difference(
    treatment: list[float], control: list[float], confidence: float = 0.95, seed: int = 0
) -> Estimate:
    """Bootstrap of the mean per-pair difference treatment - control."""
    if len(treatment) != len(control):
        raise ValueError("paired samples must have equal length")
    diffs = [t - c for t, c in zip(treatment, control)]
    return bootstrap_mean(diffs, confidence=confidence, seed=seed)
