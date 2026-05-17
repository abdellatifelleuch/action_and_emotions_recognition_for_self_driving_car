"""
collector.py
============
A small state machine that the live-camera thread consults every frame
to decide whether it should be saving sequences to disk.

The camera thread (in app.py) feeds it `feed_features(...)` per frame.
The GUI starts a recording session with `start(label, num_sequences)`
and reads `state` / `progress` to update the UI.

States
------
    "idle"       – nothing to do; pass through
    "countdown"  – showing N-second pre-roll for the next sequence
    "recording"  – appending features to the current sequence buffer
    "saving"     – brief blocking moment while np.save runs
    "done"       – the entire batch finished; reset to idle on next call
"""

from __future__ import annotations
import time
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from config import DATA_DIR, SEQUENCE_LENGTH, FEATURE_DIM, COUNTDOWN_SEC


class Recorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    # ── public state (read-only from outside) ───────────────────────
    @property
    def state(self) -> str:                 return self._state
    @property
    def label(self) -> str:                 return self._label
    @property
    def seq_index(self) -> int:             return self._seq_idx
    @property
    def num_sequences(self) -> int:         return self._n_sequences
    @property
    def frames_recorded(self) -> int:       return len(self._buffer)
    @property
    def countdown_remaining(self) -> int:
        if self._state != "countdown":
            return 0
        return max(0, int(self._countdown_deadline - time.perf_counter()) + 1)
    @property
    def is_active(self) -> bool:            return self._state != "idle"

    # ── start / stop ────────────────────────────────────────────────
    def start(self, label: str, num_sequences: int) -> None:
        label = label.strip().lower().replace(" ", "_")
        if not label:
            raise ValueError("Label is empty.")
        if num_sequences < 1:
            raise ValueError("Need at least 1 sequence.")
        with self._lock:
            self._label         = label
            self._n_sequences   = num_sequences
            self._seq_idx       = 0
            (DATA_DIR / label).mkdir(parents=True, exist_ok=True)
            # find next free index so we don't overwrite previous data
            existing = sorted((DATA_DIR / label).glob("seq_*.npy"))
            self._next_save_idx = len(existing)
            self._buffer        = []
            self._enter_countdown()

    def cancel(self) -> None:
        with self._lock:
            self.reset()

    # ── per-frame feed ──────────────────────────────────────────────
    def feed_features(self, features: np.ndarray, detected: bool) -> Optional[Path]:
        """
        Called every frame.  Returns the path of the just-saved .npy file
        when a sequence is completed, otherwise None.
        """
        if self._state == "idle" or self._state == "done":
            return None

        with self._lock:

            # Countdown → recording transition.  We deliberately fall
            # through to the recording branch on the same frame so we
            # don't lose a frame at the boundary (otherwise we end up
            # 1 frame short and can't reach SEQUENCE_LENGTH).
            if self._state == "countdown":
                if time.perf_counter() < self._countdown_deadline:
                    return None
                self._state  = "recording"
                self._buffer = []

            if self._state == "recording":
                # Skip frames where the pose was lost so the saved sequence
                # is always SEQUENCE_LENGTH valid frames long.
                if detected and features.shape[0] == FEATURE_DIM:
                    self._buffer.append(features.astype(np.float32))

                if len(self._buffer) >= SEQUENCE_LENGTH:
                    return self._save_current_sequence()

            return None

    # ── internals ───────────────────────────────────────────────────
    def reset(self) -> None:
        self._state                 = "idle"
        self._label                 = ""
        self._n_sequences           = 0
        self._seq_idx               = 0
        self._next_save_idx         = 0
        self._buffer: list[np.ndarray] = []
        self._countdown_deadline    = 0.0

    def _enter_countdown(self) -> None:
        self._state              = "countdown"
        self._countdown_deadline = time.perf_counter() + COUNTDOWN_SEC

    def _save_current_sequence(self) -> Path:
        arr  = np.array(self._buffer[:SEQUENCE_LENGTH], dtype=np.float32)
        path = DATA_DIR / self._label / f"seq_{self._next_save_idx:03d}.npy"
        np.save(path, arr)
        self._next_save_idx += 1
        self._seq_idx        += 1

        if self._seq_idx >= self._n_sequences:
            self._state = "done"
        else:
            self._enter_countdown()
        return path
