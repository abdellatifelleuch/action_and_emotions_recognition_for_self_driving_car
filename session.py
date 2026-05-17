"""
session.py
==========
A "session" is a 10-minute (configurable) monitoring run.  Once started,
the SessionRecorder snapshots the EventStack every SESSION_TICK_SEC and
writes a chronological summary to disk when the session ends.

This is what the user asked for in:

    "an empty stack that detect[s] multiple actions during the recording
    for 10 min[utes] try to collect same action and refresh it
    automat[ic]ly"

The "stack" is the EventStack defined elsewhere; this module is what
DRIVES it for a fixed period and writes the persistent log.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import (
    SESSIONS_DIR,
    SESSION_DEFAULT_LENGTH_SEC,
    SESSION_TICK_SEC,
    SESSION_FILENAME_FMT,
)
from event_stack import EventStack
from alert_engine import Alert


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SessionTick:
    """A 1-Hz snapshot of what's happening, recorded into the session file."""
    t:                  float                       # seconds since session start
    active_label:       str
    active_confidence:  float
    phone_present:      bool


@dataclass
class SessionSummary:
    """Aggregate stats produced when the session ends."""
    started_at:        str               # ISO-8601
    ended_at:          str
    duration_sec:      float
    total_alerts:      int
    alerts_by_severity: Dict[str, int]   = field(default_factory=dict)
    alerts_by_rule:     Dict[str, int]   = field(default_factory=dict)
    label_seconds:      Dict[str, float] = field(default_factory=dict)
    label_runs:         Dict[str, int]   = field(default_factory=dict)
    n_ticks:            int               = 0


# ─────────────────────────────────────────────────────────────────────────────
# Session recorder thread
# ─────────────────────────────────────────────────────────────────────────────
class SessionRecorder(threading.Thread):
    """
    Drives a fixed-length session.  Each tick (1 Hz default) it samples
    `stack.last_label()` / `stack.active_run()` and stores a SessionTick.
    Alerts are accumulated separately (caller forwards them via `on_alert`).

    When the configured duration elapses (or `stop()` is called early),
    the recorder writes a JSON summary to SESSIONS_DIR.
    """

    def __init__(
        self,
        stack:           EventStack,
        duration_sec:    float                 = SESSION_DEFAULT_LENGTH_SEC,
        tick_sec:        float                 = SESSION_TICK_SEC,
        on_progress:     Optional[Callable[[float, float], None]] = None,
        on_finished:     Optional[Callable[[Path, SessionSummary], None]] = None,
        sessions_dir:    Path                  = SESSIONS_DIR,
        filename_format: str                   = SESSION_FILENAME_FMT,
    ) -> None:
        super().__init__(daemon=True, name="SessionRecorderThread")
        self._stack      = stack
        self._duration   = float(duration_sec)
        self._tick       = float(tick_sec)
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._sessions_dir = sessions_dir
        self._filename_fmt = filename_format

        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._ticks:   List[SessionTick] = []
        self._alerts:  List[Alert]       = []
        self._started_perf: float = 0.0
        self._ended_perf:   float = 0.0
        self._started_iso:  str   = ""
        self._ended_iso:    str   = ""
        self._summary: Optional[SessionSummary] = None
        self._output_path:  Optional[Path] = None
        self._is_running = False

    # ── lifecycle ───────────────────────────────────────────────────
    def stop_early(self) -> None:
        self._stop.set()

    def is_running(self) -> bool:
        return self._is_running

    @property
    def elapsed(self) -> float:
        if self._started_perf == 0.0:
            return 0.0
        ref = self._ended_perf if self._ended_perf > 0 else time.perf_counter()
        return max(0.0, ref - self._started_perf)

    @property
    def total(self) -> float:
        return self._duration

    @property
    def output_path(self) -> Optional[Path]:
        return self._output_path

    # ── alert intake (called from main thread / engine thread) ──────
    def on_alert(self, alert: Alert) -> None:
        with self._lock:
            if self._is_running:
                self._alerts.append(alert)

    # ── thread entry ────────────────────────────────────────────────
    def run(self) -> None:
        self._is_running = True
        self._started_perf = time.perf_counter()
        self._started_iso  = datetime.now().isoformat(timespec="seconds")

        try:
            while not self._stop.is_set():
                elapsed = time.perf_counter() - self._started_perf
                if elapsed >= self._duration:
                    break

                # Sample the stack
                run = self._stack.active_run()
                if run is not None:
                    tick = SessionTick(
                        t=                 elapsed,
                        active_label=      run.label,
                        active_confidence= run.mean_conf,
                        phone_present=     False,  # filled by caller via patch
                    )
                else:
                    tick = SessionTick(
                        t=                 elapsed,
                        active_label=      "",
                        active_confidence= 0.0,
                        phone_present=     False,
                    )
                with self._lock:
                    self._ticks.append(tick)

                if self._on_progress is not None:
                    try:
                        self._on_progress(elapsed, self._duration)
                    except Exception:                  # pragma: no cover
                        pass

                # Sleep to next tick
                self._stop.wait(self._tick)

            self._ended_perf = time.perf_counter()
            self._ended_iso  = datetime.now().isoformat(timespec="seconds")
            self._summary    = self._build_summary()
            self._output_path = self._write_to_disk()
        finally:
            self._is_running = False
            if self._on_finished is not None and self._output_path is not None:
                try:
                    self._on_finished(self._output_path, self._summary)
                except Exception:                      # pragma: no cover
                    pass

    # ── summary ─────────────────────────────────────────────────────
    def _build_summary(self) -> SessionSummary:
        with self._lock:
            ticks   = list(self._ticks)
            alerts  = list(self._alerts)

        sev_counts: Dict[str, int] = {}
        rule_counts: Dict[str, int] = {}
        for a in alerts:
            sev_counts[a.severity] = sev_counts.get(a.severity, 0) + 1
            rule_counts[a.rule_name] = rule_counts.get(a.rule_name, 0) + 1

        # Per-label seconds and run counts come from the EventStack.
        # We use the stack's own internal accounting which is already
        # auto-compacted.
        runs = self._stack.snapshot()
        label_seconds: Dict[str, float] = {}
        label_runs:    Dict[str, int]   = {}
        for r in runs:
            # only count runs that occurred during the session window
            if r.end_t < self._started_perf:
                continue
            a = max(r.start_t, self._started_perf)
            b = min(r.end_t,   self._ended_perf or time.perf_counter())
            if b > a:
                label_seconds[r.label] = label_seconds.get(r.label, 0.0) + (b - a)
                label_runs[r.label]    = label_runs.get(r.label, 0)    + 1

        return SessionSummary(
            started_at         = self._started_iso,
            ended_at           = self._ended_iso,
            duration_sec       = max(0.0, (self._ended_perf or time.perf_counter())
                                          - self._started_perf),
            total_alerts       = len(alerts),
            alerts_by_severity = sev_counts,
            alerts_by_rule     = rule_counts,
            label_seconds      = label_seconds,
            label_runs         = label_runs,
            n_ticks            = len(ticks),
        )

    def _write_to_disk(self) -> Path:
        ts = datetime.now()
        path = self._sessions_dir / ts.strftime(self._filename_fmt)
        with self._lock:
            payload = {
                "summary": asdict(self._summary) if self._summary else {},
                "ticks":   [asdict(t) for t in self._ticks],
                "alerts":  [{
                    "rule":     a.rule_name,
                    "severity": a.severity,
                    "message":  a.message,
                    "fired_t":  a.fired_t,
                    "summary":  a.matched_summary,
                } for a in self._alerts],
            }
        path.write_text(json.dumps(payload, indent=2))
        return path
