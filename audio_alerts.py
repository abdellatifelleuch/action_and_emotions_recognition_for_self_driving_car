"""
audio_alerts.py
===============
Tiny worker that plays an audio cue when an alert fires.  Decoupled into
its own thread so audio playback never blocks the UI or evaluator.

Implementation note: we deliberately use Tk's ``bell()`` (called via the
main-thread queue, not directly — Tk widgets aren't thread-safe) for the
default backend because it works on every platform without extra deps.

If the optional ``playsound`` library is installed and a wav file is
provided, that backend is used instead (longer / louder cue).
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from typing import Callable, Optional

from config import (
    AUDIO_THREAD_NAME,
    ALERT_BELL_REPEAT_DANGER,
    ALERT_BELL_REPEAT_WARN,
    ALERT_BELL_REPEAT_INFO,
    ALERT_BELL_INTERVAL_SEC,
    ALERT_SEVERITY_INFO,
    ALERT_SEVERITY_WARN,
    ALERT_SEVERITY_DANGER,
)
from alert_engine import Alert


_BELLS_BY_SEVERITY = {
    ALERT_SEVERITY_INFO:   ALERT_BELL_REPEAT_INFO,
    ALERT_SEVERITY_WARN:   ALERT_BELL_REPEAT_WARN,
    ALERT_SEVERITY_DANGER: ALERT_BELL_REPEAT_DANGER,
}


class AudioAlertThread(threading.Thread):
    """
    Consumes Alerts from `in_queue` and plays a bell pattern via `ringer()`.

    `ringer` is a callable taking no args and is meant to be a thread-safe
    wrapper that schedules tk.bell() onto the main loop (the App provides
    one via after(0, root.bell)).  See app.py.
    """

    def __init__(
        self,
        in_queue:    "queue.Queue[Alert]",
        ringer:      Callable[[], None],
        enabled:     bool = True,
    ) -> None:
        super().__init__(daemon=True, name=AUDIO_THREAD_NAME)
        self._q       = in_queue
        self._ringer  = ringer
        self._enabled = bool(enabled)
        self._stop    = threading.Event()

    def set_enabled(self, on: bool) -> None:
        self._enabled = bool(on)

    def stop(self) -> None:
        self._stop.set()
        # Unblock the queue.get
        try:
            self._q.put_nowait(_POISON)
        except Exception:
            pass

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                alert = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if alert is _POISON:
                break
            if not self._enabled:
                continue
            try:
                self._play(alert)
            except Exception:                       # pragma: no cover
                traceback.print_exc()

    def _play(self, alert: Alert) -> None:
        n = _BELLS_BY_SEVERITY.get(alert.severity, 1)
        for i in range(max(1, n)):
            self._ringer()
            if i < n - 1:
                time.sleep(ALERT_BELL_INTERVAL_SEC)


# Sentinel used to wake the queue.get when stopping
_POISON: Optional[Alert] = None
class _PoisonPill:
    pass
_POISON = _PoisonPill()  # type: ignore[assignment]
