"""
event_stack.py
==============
Sliding-window memory of every label produced by the fusion engine.

Why a "stack"?  The user wants the system to remember what's happened over
the last 10 minutes so the alert engine can ask things like:

    "Has the driver been not_focused ≥ 90 % for ≥ 5 s in the last 30 s?"
    "How many seconds of yawning total in the last 60 s?"
    "What was the dominant label in the last 5 s?"

A naive list of (t, label, conf) tuples works but explodes in size.  We
exploit a property of the stream: consecutive labels are almost always the
same.  So instead of one entry per frame we keep one entry per **run**
(start_t, end_t, label, mean_conf, max_conf, n_samples).

When a new event comes in:

    · same label as the active run AND not too far in the past
        → extend the active run (update end_t, n_samples, conf stats)
    · different label OR too long since the last sample
        → close the active run, open a new one

This is the "automatic refresh / collect same actions" the user asked
for: identical actions don't pile up, they're collapsed into a single
run that you can ask about cheaply.

Old runs (start_t < now - STACK_WINDOW_SEC) are evicted on every push so
the stack stays bounded.

The class is thread-safe (single internal lock).
"""

from __future__ import annotations

import threading
import time
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from config import (
    STACK_WINDOW_SEC,
    STACK_MIN_PUSH_INTERVAL_S,
    STACK_RUN_BREAK_GAP_SEC,
    STACK_MIN_RUN_DURATION,
    STACK_MAX_RUNS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Run container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Run:
    """A consecutive streak of the same label."""
    label:      str
    start_t:    float
    end_t:      float
    n_samples:  int   = 1
    sum_conf:   float = 0.0
    max_conf:   float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_t - self.start_t)

    @property
    def mean_conf(self) -> float:
        return self.sum_conf / max(1, self.n_samples)

    def to_dict(self) -> dict:
        return {
            "label":      self.label,
            "start_t":    self.start_t,
            "end_t":      self.end_t,
            "duration":   self.duration,
            "n_samples":  self.n_samples,
            "mean_conf":  self.mean_conf,
            "max_conf":   self.max_conf,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Event stack
# ─────────────────────────────────────────────────────────────────────────────
class EventStack:
    """
    Thread-safe sliding-window stack of `Run` objects.

    Public API
    ----------
        push(label, conf)                  – add a sample (caller-supplied
                                              clock or `now=None` → perf_counter)
        snapshot()                         – list of all runs in window order
        last_label()                       – label of the most recent run / ""
        active_run()                       – the still-open run / None
        runs_in_window(window_sec)         – runs that overlap the last
                                              `window_sec` seconds
        seconds_above(label, min_conf, window_sec)
                                            – cumulative seconds within the
                                              window where `label` was active
                                              with mean_conf ≥ min_conf
        dominant_in_window(window_sec)     – (label, fraction) winner
        clear()                            – wipe everything
        to_dict_list()                     – serialisable snapshot
    """

    def __init__(
        self,
        window_sec:        float = STACK_WINDOW_SEC,
        run_gap_sec:       float = STACK_RUN_BREAK_GAP_SEC,
        min_push_interval: float = STACK_MIN_PUSH_INTERVAL_S,
        min_run_duration:  float = STACK_MIN_RUN_DURATION,
        max_runs:          int   = STACK_MAX_RUNS,
    ) -> None:
        self._window_sec        = float(window_sec)
        self._run_gap_sec       = float(run_gap_sec)
        self._min_push_interval = float(min_push_interval)
        self._min_run_duration  = float(min_run_duration)
        self._max_runs          = int(max_runs)

        self._lock         = threading.Lock()
        self._runs: Deque[Run] = deque()
        self._active:      Optional[Run] = None
        self._last_push_t: float = -1.0

        # Statistics
        self._total_pushes_received = 0
        self._total_pushes_kept     = 0

    # ── push ────────────────────────────────────────────────────────
    def push(
        self,
        label:      str,
        confidence: float,
        now:        Optional[float] = None,
    ) -> None:
        """
        Feed a new (label, confidence) sample.  Empty / unknown labels are
        treated as "no active label" — they don't extend any run, but they
        DO close the active run if there is one.
        """
        if now is None:
            now = time.perf_counter()
        label = (label or "").strip()

        with self._lock:
            self._total_pushes_received += 1

            # rate-limit ingestion
            if self._last_push_t > 0.0:
                if (now - self._last_push_t) < self._min_push_interval:
                    return
            self._last_push_t = now

            self._evict_old(now)

            if not label:
                # close any active run
                self._close_active(now)
                return

            self._total_pushes_kept += 1

            if self._active is not None:
                same_label = (self._active.label == label)
                gap        = now - self._active.end_t
                if same_label and gap <= self._run_gap_sec:
                    # extend
                    self._active.end_t      = now
                    self._active.n_samples += 1
                    self._active.sum_conf  += float(confidence)
                    if confidence > self._active.max_conf:
                        self._active.max_conf = float(confidence)
                    return
                # otherwise close and open new
                self._close_active(now)

            # open new run
            self._active = Run(
                label    = label,
                start_t  = now,
                end_t    = now,
                n_samples= 1,
                sum_conf = float(confidence),
                max_conf = float(confidence),
            )

            # cap total run count
            while len(self._runs) > self._max_runs:
                self._runs.popleft()

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()
            self._active = None
            self._last_push_t = -1.0

    # ── snapshots ───────────────────────────────────────────────────
    def snapshot(self) -> List[Run]:
        """Return all closed runs plus the active run, in chronological order."""
        with self._lock:
            self._evict_old(time.perf_counter())
            out = list(self._runs)
            if self._active is not None:
                out.append(self._copy_run(self._active))
            return out

    def last_label(self) -> str:
        with self._lock:
            if self._active is not None:
                return self._active.label
            if self._runs:
                return self._runs[-1].label
            return ""

    def active_run(self) -> Optional[Run]:
        with self._lock:
            if self._active is None:
                return None
            return self._copy_run(self._active)

    # ── queries used by the alert engine ────────────────────────────
    def runs_in_window(self, window_sec: float,
                        now: Optional[float] = None) -> List[Run]:
        """Runs that overlap [now - window_sec, now]."""
        if window_sec <= 0:
            return []
        if now is None:
            now = time.perf_counter()
        cutoff = now - window_sec
        return [r for r in self.snapshot() if r.end_t >= cutoff]

    def seconds_above(
        self,
        label:      str,
        min_conf:   float,
        window_sec: float,
        now:        Optional[float] = None,
    ) -> float:
        """
        Total wall-clock seconds within `window_sec` of NOW where `label`
        was the active label AND mean_conf of the run ≥ min_conf.

        We clip each run's interval to the [now - window_sec, now] range
        before summing, so partial overlap counts correctly.

        `now` is overridable for testing.
        """
        if window_sec <= 0:
            return 0.0
        if now is None:
            now = time.perf_counter()
        cutoff = now - window_sec
        total  = 0.0
        for r in self.snapshot():
            if r.label != label:
                continue
            if r.mean_conf < min_conf:
                continue
            if r.duration < self._min_run_duration:
                continue
            a = max(r.start_t, cutoff)
            b = min(r.end_t,   now)
            if b > a:
                total += (b - a)
        return total

    def dominant_in_window(
        self,
        window_sec: float,
        now:        Optional[float] = None,
    ) -> Tuple[str, float]:
        """
        Return (label, fraction) of the label with the largest cumulative
        share of `window_sec`.  fraction is 0…1.  Returns ("", 0.0) if
        nothing matches.
        """
        if window_sec <= 0:
            return "", 0.0
        if now is None:
            now = time.perf_counter()
        sums: Dict[str, float] = {}
        cutoff = now - window_sec
        for r in self.snapshot():
            a = max(r.start_t, cutoff)
            b = min(r.end_t,   now)
            if b > a:
                sums[r.label] = sums.get(r.label, 0.0) + (b - a)
        if not sums:
            return "", 0.0
        label, total = max(sums.items(), key=lambda kv: kv[1])
        return label, total / window_sec

    def label_counts(self, window_sec: float,
                      now: Optional[float] = None) -> Dict[str, int]:
        """How many runs of each label are currently in the window."""
        runs = self.runs_in_window(window_sec, now=now)
        return dict(Counter(r.label for r in runs))

    # ── persistence helper ──────────────────────────────────────────
    def to_dict_list(self) -> List[dict]:
        return [r.to_dict() for r in self.snapshot()]

    # ── stats ───────────────────────────────────────────────────────
    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "received":  self._total_pushes_received,
                "kept":      self._total_pushes_kept,
                "n_runs":    len(self._runs) + (1 if self._active else 0),
                "window_s":  self._window_sec,
            }

    # ── internals (lock held by caller) ─────────────────────────────
    def _close_active(self, now: float) -> None:
        if self._active is None:
            return
        # ignore micro-runs entirely — they're noise
        if self._active.duration < self._min_run_duration:
            self._active = None
            return
        self._runs.append(self._active)
        self._active = None
        # sliding window pruning is handled in _evict_old

    def _evict_old(self, now: float) -> None:
        cutoff = now - self._window_sec
        while self._runs and self._runs[0].end_t < cutoff:
            self._runs.popleft()
        # auto-close active run that has gone stale
        if self._active is not None and (now - self._active.end_t) > self._run_gap_sec:
            self._close_active(now)

    @staticmethod
    def _copy_run(r: Run) -> Run:
        return Run(
            label=r.label, start_t=r.start_t, end_t=r.end_t,
            n_samples=r.n_samples, sum_conf=r.sum_conf, max_conf=r.max_conf,
        )
