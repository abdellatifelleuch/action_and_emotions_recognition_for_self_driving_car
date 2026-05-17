"""
object_detector.py
==================
Wraps the MediaPipe **ObjectDetector** task (EfficientDet-Lite0, COCO-80) for
the sole purpose of spotting phones in the camera frame.  Runs in its own
worker thread so it never blocks the pose / face landmarker pipeline.

Public API
----------
    PhoneDetectorThread(frame_provider) – worker thread; start()/stop()
    PhoneState                          – immutable snapshot of the latest
                                          detection (queryable from anywhere)

A "frame_provider" is anything with a callable `.latest_rgb()` returning
(rgb_ndarray, timestamp_ms) or (None, None) when no frame is yet available.
That keeps this module decoupled from the camera implementation.

The detector runs at ~10 Hz (configurable via PHONE_DETECT_INTERVAL_MS) which
is plenty for monitoring scenarios — phones don't move at video frame rate.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

# MediaPipe is imported lazily inside the thread so the module can be imported
# without crashing during unit tests on machines without mediapipe.
try:                              # pragma: no cover – import-time check
    import mediapipe as _mp_probe         # noqa: F401
    _MP_AVAILABLE = True
except Exception:                 # pragma: no cover
    _MP_AVAILABLE = False

from config import (
    OBJECT_DETECTOR_MODEL,
    PHONE_CLASS_NAMES,
    PHONE_DETECTION_THRESHOLD,
    PHONE_MAX_RESULTS,
    PHONE_DETECT_INTERVAL_MS,
    PHONE_PRESENCE_TTL_SEC,
)


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PhoneDetection:
    """One detected phone instance for a single frame."""
    score:   float
    # bbox in IMAGE-NORMALISED coords [0, 1] so it's resolution-agnostic
    x_norm:  float
    y_norm:  float
    w_norm:  float
    h_norm:  float
    label:   str = "cell phone"


@dataclass
class PhoneState:
    """
    Snapshot of phone presence the rest of the program reads.
    Mutated by `PhoneDetectorThread`; read with the lock held by callers.
    """
    detected:        bool                  = False
    detections:      List[PhoneDetection]  = field(default_factory=list)
    last_seen_t:     float                 = 0.0      # perf_counter() seconds
    last_eval_t:     float                 = 0.0      # last time detector ran
    confidence:      float                 = 0.0      # max score across boxes
    error_message:   Optional[str]         = None     # set if detector is dead

    def is_present(self, ttl_sec: float = PHONE_PRESENCE_TTL_SEC) -> bool:
        """
        True if a phone has been seen within the last `ttl_sec` seconds.
        We add a TTL so brief detection misses don't flicker the badge.
        """
        if self.last_seen_t <= 0.0:
            return False
        return (time.perf_counter() - self.last_seen_t) <= ttl_sec


# ─────────────────────────────────────────────────────────────────────────────
# Detector thread
# ─────────────────────────────────────────────────────────────────────────────
FrameProvider = Callable[[], Tuple[Optional[np.ndarray], Optional[int]]]


class PhoneDetectorThread(threading.Thread):
    """
    Independent worker that polls `frame_provider` for the most recent RGB
    frame and runs the MediaPipe ObjectDetector at PHONE_DETECT_INTERVAL_MS.

    The latest result is published into `state` (read under `state_lock`).
    """

    def __init__(self, frame_provider: FrameProvider) -> None:
        super().__init__(daemon=True, name="PhoneDetectorThread")
        self._frame_provider = frame_provider
        self._stop = threading.Event()

        # public state, locked
        self.state_lock = threading.Lock()
        self.state      = PhoneState()

        self._last_run_t   = 0.0       # perf_counter() of last detector call
        self._last_frame_id = -1       # to skip identical frames quickly

    # ── lifecycle ───────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop.set()

    # ── snapshot helper (no need to hold the lock externally) ───────
    def snapshot(self) -> PhoneState:
        with self.state_lock:
            # PhoneState is mutable; copy the relevant fields out cheaply
            return PhoneState(
                detected      = self.state.detected,
                detections    = list(self.state.detections),
                last_seen_t   = self.state.last_seen_t,
                last_eval_t   = self.state.last_eval_t,
                confidence    = self.state.confidence,
                error_message = self.state.error_message,
            )

    # ── thread entry ────────────────────────────────────────────────
    def run(self) -> None:
        if not _MP_AVAILABLE:
            self._set_error("mediapipe not installed")
            return
        if not OBJECT_DETECTOR_MODEL.exists():
            self._set_error(
                f"Object detector model missing: {OBJECT_DETECTOR_MODEL.name}"
            )
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.ObjectDetectorOptions(
                base_options       = mp_python.BaseOptions(
                    model_asset_path=str(OBJECT_DETECTOR_MODEL),
                ),
                running_mode       = mp_vision.RunningMode.VIDEO,
                score_threshold    = PHONE_DETECTION_THRESHOLD,
                max_results        = PHONE_MAX_RESULTS,
                # category_allowlist works with the raw COCO label strings
                category_allowlist = list(PHONE_CLASS_NAMES),
            )

            with mp_vision.ObjectDetector.create_from_options(options) as det:
                self._loop(det, mp)

        except Exception as exc:                        # pragma: no cover
            self._set_error(f"PhoneDetectorThread crashed: {exc!r}")

    # ── main loop ───────────────────────────────────────────────────
    def _loop(self, detector, mp_module) -> None:
        # Throttle detector calls to PHONE_DETECT_INTERVAL_MS so we don't
        # eat the GPU/CPU budget the LSTM needs.
        interval = PHONE_DETECT_INTERVAL_MS / 1000.0

        while not self._stop.is_set():
            now = time.perf_counter()
            if (now - self._last_run_t) < interval:
                # sleep just enough to wake near the next slot
                time.sleep(max(0.001, interval - (now - self._last_run_t)))
                continue

            rgb, ts_ms = self._frame_provider()
            if rgb is None or ts_ms is None:
                time.sleep(0.01)
                continue

            self._last_run_t = now

            try:
                mp_img = mp_module.Image(
                    image_format=mp_module.ImageFormat.SRGB, data=rgb,
                )
                result = detector.detect_for_video(mp_img, ts_ms)
            except Exception as exc:                    # pragma: no cover
                self._set_error(f"detect_for_video failed: {exc!r}")
                time.sleep(0.2)
                continue

            self._publish(result, now)

    # ── result publishing ───────────────────────────────────────────
    def _publish(self, result, now: float) -> None:
        detections: List[PhoneDetection] = []

        # `result.detections` is a list of mp_tasks_components_containers.
        # Each detection has `.bounding_box` (x, y, width, height in image
        # PIXELS, despite the docs occasionally saying otherwise) and a list
        # of `.categories`.  We normalise pixels → [0, 1] using the cached
        # frame size below.
        rgb, _ = self._frame_provider()
        if rgb is None:
            return
        h, w = rgb.shape[:2]
        if w == 0 or h == 0:
            return

        for det in result.detections:
            # find the highest-score matching category
            best_score = 0.0
            best_label = ""
            for cat in det.categories:
                name = (cat.category_name or "").strip().lower()
                if any(name == p.lower() for p in PHONE_CLASS_NAMES):
                    if cat.score > best_score:
                        best_score = float(cat.score)
                        best_label = name
            if best_score < PHONE_DETECTION_THRESHOLD:
                continue

            bb = det.bounding_box
            detections.append(PhoneDetection(
                score   = best_score,
                x_norm  = max(0.0, min(1.0, bb.origin_x / w)),
                y_norm  = max(0.0, min(1.0, bb.origin_y / h)),
                w_norm  = max(0.0, min(1.0, bb.width    / w)),
                h_norm  = max(0.0, min(1.0, bb.height   / h)),
                label   = best_label,
            ))

        with self.state_lock:
            self.state.last_eval_t = now
            self.state.detections   = detections
            self.state.detected     = bool(detections)
            self.state.error_message = None
            if detections:
                self.state.last_seen_t = now
                self.state.confidence  = max(d.score for d in detections)
            else:
                # leave last_seen_t / confidence alone so the TTL window works

                # but decay confidence toward 0 once the TTL has expired
                if (now - self.state.last_seen_t) > PHONE_PRESENCE_TTL_SEC:
                    self.state.confidence = 0.0

    # ── error helper ────────────────────────────────────────────────
    def _set_error(self, msg: str) -> None:
        with self.state_lock:
            self.state.error_message = msg
            self.state.detected = False
            self.state.confidence = 0.0
