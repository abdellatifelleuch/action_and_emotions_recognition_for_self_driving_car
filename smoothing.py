"""
smoothing.py
============
One-Euro filter — the standard low-latency smoothing for noisy human-pose
streams.  Reference:  Casiez, Roussel & Vogel (CHI 2012),
"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input"

The filter is *adaptive*: at low velocities the cutoff is tight (jitter is
removed), at high velocities the cutoff opens up (no lag during fast moves).
That's exactly what we want for a fluent 3-D avatar.

Vectorised: a single OneEuroVec instance smooths an entire (N, 3) coord
array, so we use one filter for the whole skeleton.
"""

from __future__ import annotations
import math
import time
import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    """Convert cutoff-frequency (Hz) and time-delta (s) to EMA weight."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroVec:
    """
    One-Euro filter applied element-wise to an ndarray of any shape.
    Call `__call__(x)` once per frame; the array shape must be constant.
    """

    def __init__(
        self,
        freq:        float = 30.0,
        min_cutoff:  float = 1.0,
        beta:        float = 0.07,
        d_cutoff:    float = 1.0,
    ) -> None:
        self.freq        = float(freq)
        self.min_cutoff  = float(min_cutoff)
        self.beta        = float(beta)
        self.d_cutoff    = float(d_cutoff)
        self._x_prev:  np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev:  float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if t is None:
            t = time.perf_counter()

        if self._x_prev is None:
            self._x_prev  = x
            self._dx_prev = np.zeros_like(x)
            self._t_prev  = t
            return x

        dt = max(t - self._t_prev, 1e-6)
        self._t_prev = t

        # Filtered derivative
        dx       = (x - self._x_prev) / dt
        a_d      = _alpha(self.d_cutoff, dt)
        dx_hat   = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        # Adaptive cutoff
        cutoff   = self.min_cutoff + self.beta * np.abs(dx_hat)
        # Use scalar EMA per element (cutoff differs per element)
        tau      = 1.0 / (2.0 * math.pi * cutoff)
        a        = 1.0 / (1.0 + tau / dt)

        x_hat    = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class EMAProb:
    """Plain EMA on the softmax probability vector."""
    def __init__(self, alpha: float = 0.6) -> None:
        self.alpha = float(alpha)
        self._p: np.ndarray | None = None

    def reset(self) -> None:
        self._p = None

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self._p is None or self._p.shape != p.shape:
            self._p = p
        else:
            self._p = self.alpha * p + (1.0 - self.alpha) * self._p
        return self._p
