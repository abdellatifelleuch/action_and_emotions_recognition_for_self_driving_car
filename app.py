"""
app.py
======
Main Tkinter application for the Driver-Monitoring System.

This is the integration layer.  It owns the UI and wires together the
following independent worker modules, each running on its own thread:

    CameraThread        – grabs webcam frames, runs MediaPipe Holistic,
                          runs the LSTM classifier, applies the fusion
                          rules, pushes into the EventStack.
    PhoneDetectorThread – runs MediaPipe ObjectDetector on the latest
                          camera frame to detect a phone.  Publishes a
                          PhoneState that CameraThread reads each tick.
    AlertEngineThread   – periodically evaluates the persisted alert
                          rules against the EventStack and emits Alert
                          objects to a queue consumed by:
        * the UI banner (main thread, via .after polling)
        * the AudioAlertThread.
    AudioAlertThread    – consumes Alert objects and rings the Tk bell
                          a severity-dependent number of times.
    SessionRecorder     – optional 10-minute monitoring session that
                          samples the EventStack at 1 Hz, attaches every
                          fired Alert, and writes a JSON summary on exit.
    TrainingThread      – existing one-shot trainer, unchanged.
    DownloadThread      – existing first-run model fetcher, extended to
                          also pull the object detector .tflite.

UI layout (1500x880)
--------------------
   ┌──────────────────────────────────────────────────────────────────┐
   │ Header: prediction · confidence bar · PHONE badge · status       │
   ├──────────────────────────────────────────────────────────────────┤
   │ Alert banner (hidden until rule fires; flashes on danger)        │
   ├─────────────────────────────────┬────────────────────────────────┤
   │   Webcam (with skeleton +       │   Notebook tabs:               │
   │   face mesh + phone bbox)       │   · 3-D POSE                   │
   │                                 │   · EVENT STACK                │
   │                                 │   · ALERT LOG                  │
   ├─────────────────────────────────┴────────────────────────────────┤
   │ Session row: progress + start/stop · audio toggle · rules btn    │
   ├──────────────────────────────────────────────────────────────────┤
   │ Controls: + Add movement | Train Now | Reset Data | classes      │
   └──────────────────────────────────────────────────────────────────┘

The first time the program runs (no model and no per-class data yet),
the bootstrap wizard pops up and offers to record the default driver
monitoring actions automatically.
"""

from __future__ import annotations
import json
import queue
import shutil
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import ttk, messagebox

# ── existing modules ────────────────────────────────────────────────────────
from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    SEQUENCE_LENGTH, FEATURE_DIM,
    MODEL_PATH, LABELS_PATH, DATA_DIR,
    POSE_LANDMARKER_MODEL, FACE_LANDMARKER_MODEL, OBJECT_DETECTOR_MODEL,
    POSE_LANDMARKER_URL, FACE_LANDMARKER_URL, OBJECT_DETECTOR_URL,
    DEFAULT_SEQUENCES,
    PRED_SMOOTH, CONF_THRESHOLD,
    ONE_EURO_FREQ, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA, ONE_EURO_D_CUTOFF,
    BG_COLOR, PANEL_COLOR, ACCENT_COLOR, TEXT_COLOR, DIM_TEXT,

    # phone / fusion
    PHONE_PRESENCE_TTL_SEC, PHONE_BBOX_COLOR_BGR, PHONE_BBOX_THICKNESS,
    PHONE_BADGE_TEXT,
    NOT_FOCUSED_LABELS, SYNTH_PHONE_LABEL, FUSION_PHONE_BOOST,

    # event stack
    STACK_WINDOW_SEC, STACK_MIN_PUSH_INTERVAL_S, STACK_RUN_BREAK_GAP_SEC,
    STACK_MIN_RUN_DURATION, STACK_MAX_RUNS,

    # alerts
    ALERT_EVAL_INTERVAL_SEC, ALERT_BANNER_HOLD_SEC, ALERT_LOG_MAX_ENTRIES,
    ALERT_AUDIO_ENABLED_DEFAULT,
    ALERT_SEVERITY_INFO, ALERT_SEVERITY_WARN, ALERT_SEVERITY_DANGER,

    # session
    SESSION_DEFAULT_LENGTH_SEC, SESSION_TICK_SEC, SESSIONS_DIR,
    SESSION_FILENAME_FMT,

    # bootstrap
    BOOTSTRAP_MIN_PER_LABEL,
)
from landmarks import HolisticTracker, extract_features, LandmarkBundle
from skeleton import (
    BODY_BONES, NOSE, LEFT_SHOULDER, RIGHT_SHOULDER,
    FACE_KEY_INDICES, FACEMESH_CONTOURS,
)
from smoothing import OneEuroVec, EMAProb
from model import build_from_checkpoint
from viewer3d import Viewer3D
from collector import Recorder
from trainer import train_action_model, discover_classes

# ── new modules ─────────────────────────────────────────────────────────────
from object_detector import PhoneDetectorThread, PhoneState, PhoneDetection
from fusion import FusionEngine, FusedPrediction
from event_stack import EventStack, Run
from alert_engine import (
    AlertEngine, AlertEngineThread, AlertRule, Alert, AlertLog,
    default_rules, load_rules, save_rules,
)
from audio_alerts import AudioAlertThread
from bootstrap import needs_bootstrap, existing_counts, BootstrapDialog
from session import SessionRecorder, SessionSummary
from dialogs import (
    AlertRulesDialog, SessionStartDialog, SessionSummaryDialog,
)


# ─────────────────────────────────────────────────────────────────────────────
# Camera + inference thread
# ─────────────────────────────────────────────────────────────────────────────
class CameraThread(threading.Thread):
    """
    Producer thread that owns the webcam, MediaPipe Holistic and the LSTM
    classifier.  It also:
      * publishes the latest RGB frame for the PhoneDetectorThread to
        sample (under `latest_lock`),
      * reads phone state via a callback,
      * applies the FusionEngine to relabel "not_focused + phone" as
        "using_phone",
      * pushes every fused prediction into the shared EventStack.
    """

    def __init__(
        self,
        out_queue:        "queue.Queue[dict]",
        recorder:         Recorder,
        event_stack:      EventStack,
        fusion_engine:    FusionEngine,
        phone_state_fn,   # () -> PhoneState
    ) -> None:
        super().__init__(daemon=True, name="CameraThread")
        self.out_queue       = out_queue
        self.recorder        = recorder
        self._event_stack    = event_stack
        self._fusion         = fusion_engine
        self._phone_state_fn = phone_state_fn

        self._stop = threading.Event()

        # latest frame published to the PhoneDetectorThread
        self.latest_lock: threading.Lock = threading.Lock()
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_ts_ms: int = 0

        self._model_lock = threading.Lock()
        self._model:  Optional[torch.nn.Module] = None
        self._labels: Dict[int, str] = {}
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._pose_filter = OneEuroVec(
            ONE_EURO_FREQ, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA, ONE_EURO_D_CUTOFF,
        )
        self._face_filter = OneEuroVec(
            ONE_EURO_FREQ, ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA, ONE_EURO_D_CUTOFF,
        )
        self._prob_smoother = EMAProb(PRED_SMOOTH)

        self._buffer: Deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)

    # ── public API (called from GUI thread) ──────────────────────────
    def stop(self) -> None:
        self._stop.set()

    def set_model(self, model: Optional[torch.nn.Module],
                  labels: Dict[int, str]) -> None:
        with self._model_lock:
            self._model  = model
            self._labels = dict(labels)
        self._buffer.clear()
        self._prob_smoother.reset()

    def latest_frame(self) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Snapshot of the latest RGB frame, used by PhoneDetectorThread."""
        with self.latest_lock:
            if self._latest_rgb is None:
                return None, None
            return self._latest_rgb.copy(), self._latest_ts_ms

    # ── thread entry ─────────────────────────────────────────────────
    def run(self) -> None:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not cap.isOpened():
            self._push_error(f"Cannot open webcam at index {CAMERA_INDEX}.")
            return

        t0 = time.perf_counter()

        try:
            with HolisticTracker() as tracker:
                while not self._stop.is_set():
                    ok, frame_bgr = cap.read()
                    if not ok:
                        time.sleep(0.01)
                        continue

                    frame_bgr = cv2.flip(frame_bgr, 1)
                    rgb       = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    ts_ms     = int((time.perf_counter() - t0) * 1000)

                    # publish for the phone detector
                    with self.latest_lock:
                        self._latest_rgb   = rgb
                        self._latest_ts_ms = ts_ms

                    bundle = tracker.process(rgb, ts_ms)
                    feats  = extract_features(bundle)

                    pose_world_smooth = None
                    face_world_smooth = None
                    if bundle.detected:
                        pose_world_smooth = self._pose_filter(
                            bundle.pose_world[:, :3]
                        )
                        if bundle.face_world_full is not None:
                            face_world_smooth = self._face_filter(
                                bundle.face_world_full
                            )
                    else:
                        self._pose_filter.reset()
                        self._face_filter.reset()

                    # recording state machine
                    saved_path: Optional[Path] = None
                    if self.recorder.is_active:
                        saved_path = self.recorder.feed_features(
                            feats, bundle.detected,
                        )

                    # inference (suspended while recording, to keep GPU free)
                    base_label, base_conf = "", 0.0
                    n_classes = 0
                    probs_vec: Optional[np.ndarray] = None
                    if not self.recorder.is_active and bundle.detected:
                        with self._model_lock:
                            mdl = self._model
                            lbl = self._labels
                        if mdl is not None and lbl:
                            self._buffer.append(feats)
                            n_classes = len(lbl)
                            if len(self._buffer) == SEQUENCE_LENGTH:
                                base_label, base_conf, probs_vec = self._infer(
                                    mdl, lbl,
                                )
                    elif self.recorder.is_active:
                        self._buffer.clear()
                        self._prob_smoother.reset()

                    # ── fusion + push to EventStack ─────────────────
                    phone_state = self._phone_state_fn()
                    fused = self._fusion.fuse(
                        base_label or None, base_conf, phone_state,
                    )
                    if (not self.recorder.is_active
                            and base_label
                            and base_conf >= 0.0):
                        # only push when we have a real base prediction
                        self._event_stack.push(
                            fused.label, fused.confidence,
                        )

                    # ── 2-D overlay ────────────────────────────────
                    self._draw_overlay(
                        frame_bgr, bundle, fused, n_classes, phone_state,
                    )

                    self._push({
                        "frame_bgr":   frame_bgr,
                        "pose_world":  pose_world_smooth,
                        "face_world":  face_world_smooth,
                        "detected":    bundle.detected,
                        "fused_label": fused.label,
                        "fused_conf":  float(fused.confidence),
                        "base_label":  fused.base_label or "",
                        "base_conf":   float(fused.base_confidence),
                        "phone_seen":  bool(fused.phone_present),
                        "phone_score": float(fused.phone_score),
                        "synth":       bool(fused.was_synthesized),
                        "probs":       probs_vec,
                        "buf_len":     len(self._buffer),
                        "saved_path":  str(saved_path) if saved_path else None,
                        "rec_state":   {
                            "state":  self.recorder.state,
                            "label":  self.recorder.label,
                            "seq":    self.recorder.seq_index,
                            "total":  self.recorder.num_sequences,
                            "frames": self.recorder.frames_recorded,
                            "count":  self.recorder.countdown_remaining,
                        },
                    })
        finally:
            cap.release()

    # ── helpers ──────────────────────────────────────────────────────
    @torch.inference_mode()
    def _infer(
        self,
        model:  torch.nn.Module,
        labels: Dict[int, str],
    ) -> Tuple[str, float, np.ndarray]:
        seq = np.asarray(self._buffer, dtype=np.float32)
        x   = torch.from_numpy(seq).unsqueeze(0).to(self._device)
        logits = model(x)
        probs  = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        probs  = self._prob_smoother(probs)
        idx    = int(probs.argmax())
        return labels.get(idx, "?"), float(probs[idx]), probs

    # ── drawing ──────────────────────────────────────────────────────
    def _draw_overlay(
        self,
        frame:       np.ndarray,
        bundle:      LandmarkBundle,
        fused:       FusedPrediction,
        n_classes:   int,
        phone_state: PhoneState,
    ) -> None:
        h, w = frame.shape[:2]

        if bundle.detected:
            self._draw_pose_2d(frame, bundle.pose_2d)
            if bundle.face_2d is not None:
                self._draw_face_mesh_2d(frame, bundle.face_2d)

        # phone bounding boxes (drawn on every frame the detector caught them)
        if phone_state.detected:
            for det in phone_state.detections:
                x1 = int(det.x_norm * w)
                y1 = int(det.y_norm * h)
                x2 = int((det.x_norm + det.w_norm) * w)
                y2 = int((det.y_norm + det.h_norm) * h)
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    PHONE_BBOX_COLOR_BGR, PHONE_BBOX_THICKNESS,
                )
                tag = f"{PHONE_BADGE_TEXT}  {det.score*100:.0f}%"
                cv2.putText(
                    frame, tag, (x1, max(y1 - 8, 14)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    PHONE_BBOX_COLOR_BGR, 1, cv2.LINE_AA,
                )

        if self.recorder.is_active:
            self._draw_recording_overlay(frame)
            return

        if not fused.label or n_classes == 0:
            cv2.putText(
                frame, "No model loaded — record a movement to begin",
                (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (160, 160, 160), 1, cv2.LINE_AA,
            )
            return

        # prediction strip
        strip = frame.copy()
        cv2.rectangle(strip, (0, 0), (w, 70), (15, 15, 15), -1)
        cv2.addWeighted(strip, 0.55, frame, 0.45, 0, frame)

        active = fused.confidence >= CONF_THRESHOLD
        col    = (235, 200, 0) if active else (90, 90, 90)
        if fused.was_synthesized:
            col = (0, 165, 255)   # orange to flag the synth label
        text   = fused.label.upper() if active else "low confidence"
        cv2.putText(frame, text, (14, 44),
                    cv2.FONT_HERSHEY_DUPLEX, 1.05, col, 2, cv2.LINE_AA)
        pct = f"{fused.confidence * 100:.0f}%"
        tw  = cv2.getTextSize(pct, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
        cv2.putText(frame, pct, (w - tw - 12, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        bar_w = int((w - 24) * fused.confidence)
        cv2.rectangle(frame, (12, 56), (12 + bar_w, 64), col, -1)
        cv2.rectangle(frame, (12, 56), (w - 12, 64), (130, 130, 130), 1)

    @staticmethod
    def _draw_pose_2d(frame: np.ndarray, pose_2d: np.ndarray) -> None:
        h, w = frame.shape[:2]
        pts  = (pose_2d[:, :2] * np.array([w, h])).astype(int)
        for i, j in BODY_BONES:
            cv2.line(frame, tuple(pts[i]), tuple(pts[j]),
                     (255, 130, 30), 3, cv2.LINE_AA)
        mid = ((pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER]) // 2)
        cv2.line(frame, tuple(mid), tuple(pts[NOSE]),
                 (255, 130, 30), 3, cv2.LINE_AA)
        for p in pts[[NOSE, *{i for b in BODY_BONES for i in b}]]:
            cv2.circle(frame, tuple(p), 4, (60, 230, 230), -1, cv2.LINE_AA)

    @staticmethod
    def _draw_face_mesh_2d(frame: np.ndarray, face_2d: np.ndarray) -> None:
        h, w = frame.shape[:2]
        pts  = (face_2d[:, :2] * np.array([w, h])).astype(int)
        for a, b in FACEMESH_CONTOURS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]),
                         (180, 180, 100), 1, cv2.LINE_AA)
        for k in FACE_KEY_INDICES:
            if k < len(pts):
                cv2.circle(frame, tuple(pts[k]), 2, (60, 220, 60), -1, cv2.LINE_AA)

    def _draw_recording_overlay(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        s    = self.recorder
        strip = frame.copy()
        cv2.rectangle(strip, (0, 0), (w, 80), (10, 10, 10), -1)
        cv2.addWeighted(strip, 0.7, frame, 0.3, 0, frame)

        if s.state == "countdown":
            cv2.putText(frame, f"GET READY  ({s.label.upper()})",
                        (14, 32), cv2.FONT_HERSHEY_DUPLEX, 0.75,
                        (235, 235, 235), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Sequence  {s.seq_index + 1} / {s.num_sequences}   "
                               f"starts in  {s.countdown_remaining}s",
                        (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (180, 180, 180), 1, cv2.LINE_AA)
        elif s.state == "recording":
            cv2.circle(frame, (24, 26), 8, (50, 50, 235), -1)
            cv2.putText(frame, f"RECORDING   {s.label.upper()}   "
                               f"[{s.seq_index + 1} / {s.num_sequences}]",
                        (44, 32), cv2.FONT_HERSHEY_DUPLEX, 0.75,
                        (90, 90, 235), 2, cv2.LINE_AA)
            bar_w = int((w - 28) * (s.frames_recorded / SEQUENCE_LENGTH))
            cv2.rectangle(frame, (14, 56), (14 + bar_w, 70), (90, 90, 235), -1)
            cv2.rectangle(frame, (14, 56), (w - 14, 70), (90, 90, 90), 1)

    def _push(self, payload: dict) -> None:
        try:
            self.out_queue.put_nowait(payload)
        except queue.Full:
            try: self.out_queue.get_nowait()
            except queue.Empty: pass
            try: self.out_queue.put_nowait(payload)
            except queue.Full: pass

    def _push_error(self, message: str) -> None:
        try: self.out_queue.put_nowait({"error": message})
        except queue.Full: pass


# ─────────────────────────────────────────────────────────────────────────────
# First-run model auto-downloader
# ─────────────────────────────────────────────────────────────────────────────
def _missing_models() -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    if not POSE_LANDMARKER_MODEL.exists():
        out.append((POSE_LANDMARKER_MODEL, POSE_LANDMARKER_URL))
    if not FACE_LANDMARKER_MODEL.exists():
        out.append((FACE_LANDMARKER_MODEL, FACE_LANDMARKER_URL))
    if not OBJECT_DETECTOR_MODEL.exists():
        out.append((OBJECT_DETECTOR_MODEL, OBJECT_DETECTOR_URL))
    return out


class DownloadDialog(tk.Toplevel):
    """Modal: shows a progress bar while urllib downloads model files."""

    DOWNLOAD_CHUNK_BYTES = 64 * 1024
    URL_TIMEOUT_SEC      = 30
    POLL_INTERVAL_MS     = 120

    def __init__(self, parent: tk.Tk, items: List[Tuple[Path, str]]) -> None:
        super().__init__(parent)
        self.title("Downloading MediaPipe models")
        self.configure(bg=PANEL_COLOR)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.success = False

        self._items  = items
        self._cancel = threading.Event()

        ttk.Label(self, text="First-run setup",
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 13, "bold")).pack(padx=22, pady=(18, 4))

        names = ", ".join(p.name for p, _ in items)
        ttk.Label(self,
                  text=f"Downloading required model file(s):\n{names}\n"
                       f"This happens only once.  About 25 MB total.",
                  background=PANEL_COLOR, foreground=TEXT_COLOR,
                  wraplength=460, justify="left").pack(padx=22, pady=4)

        self._status_var = tk.StringVar(value="Connecting…")
        ttk.Label(self, textvariable=self._status_var,
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9)).pack(padx=22, pady=(8, 4))

        self._pb = ttk.Progressbar(self, mode="determinate",
                                    length=460, maximum=100)
        self._pb.pack(padx=22, pady=4)

        ttk.Button(self, text="Cancel", command=self._on_cancel).pack(pady=14)

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        w, h   = self.winfo_width(), self.winfo_height()
        self.geometry(f"+{px + (pw - w) // 2}+{py + (ph - h) // 3}")

        self._error: Optional[str] = None
        self._thread = threading.Thread(
            target=self._download_all, daemon=True, name="DownloadThread",
        )
        self._thread.start()
        self.after(80, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

    def _on_cancel(self) -> None:
        self._cancel.set()
        self._status_var.set("Cancelling …")

    def _download_all(self) -> None:
        try:
            for i, (path, url) in enumerate(self._items, 1):
                if self._cancel.is_set():
                    self._error = "Cancelled."
                    return
                self._status_var.set(f"[{i}/{len(self._items)}] {path.name}")
                self._download_one(path, url)
        except Exception as e:
            self._error = str(e)

    def _download_one(self, path: Path, url: str) -> None:
        tmp = path.with_suffix(path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=self.URL_TIMEOUT_SEC) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            done  = 0
            with open(tmp, "wb") as f:
                while True:
                    if self._cancel.is_set():
                        raise RuntimeError("Cancelled.")
                    chunk = resp.read(self.DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        self._pb.configure(value=done * 100 / total)
        tmp.replace(path)

    def _poll(self) -> None:
        if self._thread.is_alive():
            self.after(self.POLL_INTERVAL_MS, self._poll)
            return
        if self._error:
            messagebox.showerror(
                "Download failed",
                f"Could not download model files:\n\n{self._error}\n\n"
                "Download manually and place next to run.py:\n\n"
                f"• {POSE_LANDMARKER_URL}\n"
                f"• {FACE_LANDMARKER_URL}\n"
                f"• {OBJECT_DETECTOR_URL}",
                parent=self,
            )
            self.success = False
        else:
            self.success = True
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Add-Movement modal dialog  (unchanged contract; used by manual + bootstrap)
# ─────────────────────────────────────────────────────────────────────────────
class AddMovementDialog(tk.Toplevel):

    def __init__(self, parent: tk.Tk,
                 prefill_label:  Optional[str] = None,
                 prefill_count:  Optional[int] = None,
                 hint:           Optional[str] = None) -> None:
        super().__init__(parent)
        self.title("Add a new movement")
        self.configure(bg=PANEL_COLOR)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result: Optional[Tuple[str, int]] = None

        pad = {"padx": 18, "pady": 8}
        tk.Label(self, text="Movement / action label:",
                 bg=PANEL_COLOR, fg=TEXT_COLOR).grid(row=0, column=0,
                                                     sticky="w", **pad)
        self._entry = ttk.Entry(self, width=28)
        if prefill_label:
            self._entry.insert(0, prefill_label)
        self._entry.grid(row=0, column=1, **pad)
        self._entry.focus_set()

        tk.Label(self, text="How many sequences (videos) to record?",
                 bg=PANEL_COLOR, fg=TEXT_COLOR).grid(row=1, column=0,
                                                     sticky="w", **pad)
        self._spin = ttk.Spinbox(self, from_=1, to=300, width=6)
        self._spin.set(prefill_count if prefill_count else DEFAULT_SEQUENCES)
        self._spin.grid(row=1, column=1, sticky="w", **pad)

        info = hint or (
            f"Each sequence = {SEQUENCE_LENGTH} frames "
            f"(~{SEQUENCE_LENGTH / 30:.0f}s).  "
            f"After recording, the model will retrain automatically."
        )
        tk.Label(self, text=info,
                 bg=PANEL_COLOR, fg=DIM_TEXT,
                 wraplength=460, justify="left").grid(
            row=2, column=0, columnspan=2, **pad,
        )

        btnbar = tk.Frame(self, bg=PANEL_COLOR)
        btnbar.grid(row=3, column=0, columnspan=2, pady=(2, 14))
        ttk.Button(btnbar, text="Cancel", command=self._cancel,
                   width=12).pack(side="left", padx=6)
        ttk.Button(btnbar, text="Start recording", command=self._ok,
                   style="Accent.TButton", width=18).pack(side="left", padx=6)

        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self._cancel())

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        w, h   = self.winfo_width(), self.winfo_height()
        self.geometry(f"+{px + (pw - w) // 2}+{py + (ph - h) // 3}")

    def _ok(self) -> None:
        label = self._entry.get().strip().lower().replace(" ", "_")
        if not label or not all(c.isalnum() or c == "_" for c in label):
            messagebox.showerror(
                "Invalid label",
                "Label must be non-empty and contain only letters, "
                "digits or underscores.",
                parent=self,
            )
            return
        try:
            n = int(self._spin.get())
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid count", "Sequence count must be ≥ 1.",
                                 parent=self)
            return
        self.result = (label, n)
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────────────
class App(tk.Tk):
    """
    Tk root window.  Owns every thread, queue, and the EventStack /
    AlertEngine / SessionRecorder lifecycle.
    """

    # ── periodic timing ─────────────────────────────────────────────
    CAMERA_TICK_MS   = 15
    TRAINING_TICK_MS = 80
    ALERT_TICK_MS    = 100
    SESSION_TICK_MS  = 250
    EVENT_VIEW_TICK_MS = 500

    # ── geometry ────────────────────────────────────────────────────
    DEFAULT_GEOMETRY = "1500x880"
    MIN_WIDTH        = 1180
    MIN_HEIGHT       = 760

    # banner colours per severity
    BANNER_COLORS = {
        ALERT_SEVERITY_INFO:   ("#1e3a5f", "#9ecbff"),
        ALERT_SEVERITY_WARN:   ("#5a4612", "#ffd766"),
        ALERT_SEVERITY_DANGER: ("#5a1414", "#ff7373"),
    }
    BANNER_FLASH_INTERVAL_MS = 350

    def __init__(self) -> None:
        super().__init__()
        self.title("Driver Monitoring System  ·  Pose + Face + Phone")
        self.geometry(self.DEFAULT_GEOMETRY)
        self.configure(bg=BG_COLOR)
        self.minsize(self.MIN_WIDTH, self.MIN_HEIGHT)

        self._configure_style()

        # ── state ──────────────────────────────────────────────────
        self._frame_queue:    "queue.Queue[dict]"           = queue.Queue(maxsize=1)
        self._training_queue: "queue.Queue[Tuple[str, dict]]" = queue.Queue()
        self._alert_queue:    "queue.Queue[Alert]"          = queue.Queue()
        self._audio_queue:    "queue.Queue[Alert]"          = queue.Queue()

        self._recorder = Recorder()

        # event stack + fusion + alert engine + log
        self._event_stack = EventStack(
            window_sec        = STACK_WINDOW_SEC,
            run_gap_sec       = STACK_RUN_BREAK_GAP_SEC,
            min_push_interval = STACK_MIN_PUSH_INTERVAL_S,
            min_run_duration  = STACK_MIN_RUN_DURATION,
            max_runs          = STACK_MAX_RUNS,
        )
        self._fusion = FusionEngine(
            not_focused_labels = NOT_FOCUSED_LABELS,
            synth_label        = SYNTH_PHONE_LABEL,
            phone_boost        = FUSION_PHONE_BOOST,
            ttl_sec            = PHONE_PRESENCE_TTL_SEC,
        )
        rules = load_rules()
        if not rules:
            rules = default_rules()
            save_rules(rules)
        self._alert_engine = AlertEngine(self._event_stack, rules=rules)
        self._alert_log    = AlertLog(max_entries=ALERT_LOG_MAX_ENTRIES)

        # threads
        self._cam_thread:     Optional[CameraThread]       = None
        self._phone_thread:   Optional[PhoneDetectorThread] = None
        self._alert_thread:   Optional[AlertEngineThread]  = None
        self._audio_thread:   Optional[AudioAlertThread]   = None
        self._session:        Optional[SessionRecorder]    = None
        self._train_thread:   Optional[threading.Thread]   = None
        self._train_cancel = threading.Event()

        # bootstrap plan: list of (label, count) queued from the wizard
        self._bootstrap_plan: List[Tuple[str, int]] = []
        self._bootstrap_active: bool = False

        self._photo_ref:  Optional[ImageTk.PhotoImage] = None
        self._labels:     Dict[int, str]               = {}

        # banner state machine
        self._banner_alert: Optional[Alert] = None
        self._banner_until: float           = 0.0
        self._banner_flash_state: bool      = False

        # build UI then start everything
        self._build_ui()

        if not self._ensure_models():
            self.after(100, self.destroy)
            return

        # PhoneDetectorThread depends on the camera thread for frames,
        # so wire them up in this order:
        self._start_camera()
        self._start_phone_detector()
        self._start_alert_engine()
        self._start_audio_thread()

        self._try_load_model()

        # bootstrap wizard (first run only)
        self.after(200, self._maybe_run_bootstrap)

        # tickers
        self.after(self.CAMERA_TICK_MS,    self._tick_camera)
        self.after(self.TRAINING_TICK_MS,  self._tick_training)
        self.after(self.ALERT_TICK_MS,     self._tick_alerts)
        self.after(self.SESSION_TICK_MS,   self._tick_session)
        self.after(self.EVENT_VIEW_TICK_MS, self._tick_event_view)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ───────────────────────────────────────────────────────────────────
    # styling
    # ───────────────────────────────────────────────────────────────────
    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".",   background=BG_COLOR, foreground=TEXT_COLOR,
                        bordercolor=PANEL_COLOR, lightcolor=PANEL_COLOR,
                        darkcolor=PANEL_COLOR, troughcolor=PANEL_COLOR,
                        fieldbackground=PANEL_COLOR, focuscolor=ACCENT_COLOR)
        style.configure("TFrame",  background=BG_COLOR)
        style.configure("Panel.TFrame", background=PANEL_COLOR)
        style.configure("TLabel",  background=BG_COLOR, foreground=TEXT_COLOR)
        style.configure("Dim.TLabel", background=BG_COLOR, foreground=DIM_TEXT)
        style.configure("Title.TLabel", background=BG_COLOR,
                        foreground=ACCENT_COLOR, font=("Segoe UI", 14, "bold"))
        style.configure("Pred.TLabel",  background=BG_COLOR,
                        foreground=ACCENT_COLOR, font=("Segoe UI", 22, "bold"))
        style.configure("Phone.TLabel", background=PANEL_COLOR,
                        foreground="#ffb649",
                        font=("Segoe UI", 11, "bold"))
        style.configure("PhoneOff.TLabel", background=PANEL_COLOR,
                        foreground="#444444",
                        font=("Segoe UI", 11, "bold"))
        style.configure("TButton", background=PANEL_COLOR, foreground=TEXT_COLOR,
                        padding=(14, 9), borderwidth=0,
                        font=("Segoe UI", 10))
        style.map("TButton",
                  background=[("active", "#1d1d1d"), ("pressed", "#252525")],
                  foreground=[("disabled", "#555555")])
        style.configure("Accent.TButton", background=ACCENT_COLOR,
                        foreground="#001018", padding=(16, 10),
                        font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton",
                  background=[("active", "#33ecff"), ("pressed", "#0aa")])
        style.configure("Danger.TButton", background="#3a1313",
                        foreground="#ff8a8a", padding=(14, 9),
                        font=("Segoe UI", 10))
        style.map("Danger.TButton",
                  background=[("active", "#522020"), ("pressed", "#621c1c")])
        style.configure("Horizontal.TProgressbar",
                        background=ACCENT_COLOR, troughcolor=PANEL_COLOR,
                        bordercolor=PANEL_COLOR, lightcolor=ACCENT_COLOR,
                        darkcolor=ACCENT_COLOR, thickness=14)
        style.configure("TEntry", fieldbackground=PANEL_COLOR,
                        foreground=TEXT_COLOR, insertcolor=ACCENT_COLOR)
        style.configure("TSpinbox", fieldbackground=PANEL_COLOR,
                        foreground=TEXT_COLOR, arrowcolor=TEXT_COLOR)
        style.configure("TNotebook", background=BG_COLOR, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=PANEL_COLOR, foreground=DIM_TEXT,
                        padding=(14, 6), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", "#1d1d1d")],
                  foreground=[("selected", ACCENT_COLOR)])
        style.configure("Treeview",
                        background=PANEL_COLOR, fieldbackground=PANEL_COLOR,
                        foreground=TEXT_COLOR, borderwidth=0,
                        font=("Segoe UI", 9))
        style.configure("Treeview.Heading",
                        background="#1d1d1d", foreground=ACCENT_COLOR,
                        font=("Segoe UI", 9, "bold"))

    # ───────────────────────────────────────────────────────────────────
    # layout
    # ───────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        # PACK ORDER: fixed-height widgets first (top + bottom rows), the
        # body (cam + tabs) last so it expands into whatever is left.

        # ── 1) header (top) ──────────────────────────────────────────
        header = ttk.Frame(self, style="Panel.TFrame")
        header.pack(side="top", fill="x", padx=10, pady=(10, 4))

        self._pred_var = tk.StringVar(value="—")
        self._pred_lbl = ttk.Label(header, textvariable=self._pred_var,
                                   style="Pred.TLabel", background=PANEL_COLOR)
        self._pred_lbl.pack(side="left", padx=18, pady=10)

        self._conf_canvas = tk.Canvas(header, height=18, bg=PANEL_COLOR,
                                       highlightthickness=0)
        self._conf_canvas.pack(side="left", fill="x", expand=True,
                                padx=(0, 18), pady=12)
        self._conf_bar = self._conf_canvas.create_rectangle(
            0, 0, 0, 18, fill=ACCENT_COLOR, width=0,
        )

        self._phone_var = tk.StringVar(value="     ")
        self._phone_lbl = ttk.Label(header, textvariable=self._phone_var,
                                     style="PhoneOff.TLabel")
        self._phone_lbl.pack(side="right", padx=10)

        self._status_var = tk.StringVar(value="Initialising …")
        ttk.Label(header, textvariable=self._status_var,
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9)).pack(side="right", padx=18)

        # ── 2) banner (top, just below header; hidden until alert) ────
        self._banner = tk.Frame(self, bg=PANEL_COLOR, height=44)
        # NOTE: only pack the banner when it has content — pack/forget
        # is handled by `_show_banner` / `_hide_banner`.
        self._banner_text = tk.StringVar(value="")
        self._banner_label = tk.Label(
            self._banner, textvariable=self._banner_text,
            bg=PANEL_COLOR, fg="#ffffff",
            font=("Segoe UI", 13, "bold"),
            anchor="center",
        )
        self._banner_label.pack(fill="both", expand=True, padx=12, pady=8)

        # ── 3) controls row (bottom-most) — packed BEFORE body ────────
        ctrl = ttk.Frame(self, style="Panel.TFrame")
        ctrl.pack(side="bottom", fill="x", padx=10, pady=(6, 10))

        self._add_btn = ttk.Button(ctrl, text="+   Add movement",
                                    style="Accent.TButton",
                                    command=self._on_add_movement)
        self._add_btn.pack(side="left", padx=(14, 6), pady=12)

        self._train_btn = ttk.Button(ctrl, text="Retrain model",
                                      command=self._on_retrain)
        self._train_btn.pack(side="left", padx=6, pady=12)

        self._cancel_btn = ttk.Button(ctrl, text="Cancel training",
                                       command=self._on_cancel_training,
                                       state="disabled")
        self._cancel_btn.pack(side="left", padx=6, pady=12)

        ttk.Button(ctrl, text="Reset all data",
                    style="Danger.TButton",
                    command=self._on_reset).pack(side="right", padx=14, pady=12)

        self.bind_all("<Control-n>", lambda _e: self._on_add_movement())
        self.bind_all("<Control-N>", lambda _e: self._on_add_movement())

        # ── 4) progress row (bottom, above ctrl) ────────────────────
        prog_row = ttk.Frame(self, style="Panel.TFrame")
        prog_row.pack(side="bottom", fill="x", padx=10, pady=(0, 0))

        self._train_status_var = tk.StringVar(value="")
        ttk.Label(prog_row, textvariable=self._train_status_var,
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9)).pack(side="left", padx=14, pady=4)

        self._progress = ttk.Progressbar(prog_row, mode="determinate",
                                          style="Horizontal.TProgressbar",
                                          length=420)
        self._progress.pack(side="right", padx=14, pady=6)

        self._classes_var = tk.StringVar(value="No classes recorded yet.")
        ttk.Label(prog_row, textvariable=self._classes_var,
                  background=PANEL_COLOR, foreground=TEXT_COLOR,
                  font=("Segoe UI", 9)).pack(side="left", padx=14, pady=4)

        # ── 5) session row (bottom, above progress row) ─────────────
        sess_row = ttk.Frame(self, style="Panel.TFrame")
        sess_row.pack(side="bottom", fill="x", padx=10, pady=(0, 4))

        self._session_btn = ttk.Button(
            sess_row, text="▶  Start 10-min session",
            command=self._on_session_toggle,
            style="Accent.TButton",
        )
        self._session_btn.pack(side="left", padx=(14, 6), pady=8)

        self._session_var = tk.StringVar(value="No active session.")
        ttk.Label(sess_row, textvariable=self._session_var,
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9)).pack(side="left", padx=14, pady=8)

        self._session_pb = ttk.Progressbar(sess_row, mode="determinate",
                                            style="Horizontal.TProgressbar",
                                            length=320, maximum=100)
        self._session_pb.pack(side="left", padx=14, pady=8)

        ttk.Button(sess_row, text="Edit alert rules",
                    command=self._on_edit_rules).pack(side="right", padx=(6, 14), pady=8)

        self._audio_var = tk.BooleanVar(value=ALERT_AUDIO_ENABLED_DEFAULT)
        ttk.Checkbutton(sess_row, text="Audio alerts",
                         variable=self._audio_var,
                         command=self._on_audio_toggle).pack(
            side="right", padx=6, pady=8,
        )

        # ── 6) body (centre, expand=True) — packed LAST ──────────────
        body = ttk.Frame(self)
        body.pack(side="top", fill="both", expand=True, padx=10, pady=4)
        self._body_frame = body

        cam_panel = ttk.Frame(body, style="Panel.TFrame")
        cam_panel.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self._cam_label = tk.Label(cam_panel, bg=PANEL_COLOR, bd=0)
        self._cam_label.pack(fill="both", expand=True, padx=8, pady=8)

        # right side notebook (3-D viewer / event stack / alert log)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(5, 0))

        self._nb = ttk.Notebook(right)
        self._nb.pack(fill="both", expand=True)

        # 3-D viewer tab
        view_panel = ttk.Frame(self._nb, style="Panel.TFrame")
        ttk.Label(view_panel, text="3-D POSE  ·  WORLD COORDS",
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(8, 0))
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self._viewer   = Viewer3D()
        self._canvas3d = FigureCanvasTkAgg(self._viewer.figure, master=view_panel)
        self._canvas3d.get_tk_widget().pack(fill="both", expand=True,
                                             padx=8, pady=4)
        self._canvas3d.draw()
        self._nb.add(view_panel, text="3-D Pose")

        # event stack tab
        stack_panel = ttk.Frame(self._nb, style="Panel.TFrame")
        ttk.Label(stack_panel,
                  text="EVENT STACK  ·  Sliding 10-min window  ·  "
                       "consecutive same-label runs auto-merged",
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(8, 0))

        cols = ("label", "start", "duration", "samples", "mean_conf", "max_conf")
        self._event_tree = ttk.Treeview(
            stack_panel, columns=cols, show="headings", height=18,
        )
        for c, w_, anc in [
            ("label",     220, "w"),
            ("start",     150, "w"),
            ("duration",   90, "e"),
            ("samples",    80, "e"),
            ("mean_conf", 110, "e"),
            ("max_conf",  110, "e"),
        ]:
            self._event_tree.heading(c, text=c.replace("_", " ").upper())
            self._event_tree.column(c, width=w_, anchor=anc)
        self._event_tree.pack(fill="both", expand=True, padx=8, pady=8)
        self._nb.add(stack_panel, text="Event Stack")

        # alert log tab
        alert_panel = ttk.Frame(self._nb, style="Panel.TFrame")
        ttk.Label(alert_panel,
                  text="ALERT LOG  ·  Most recent first",
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(8, 0))

        cols = ("time", "severity", "rule", "summary")
        self._alert_tree = ttk.Treeview(
            alert_panel, columns=cols, show="headings", height=18,
        )
        for c, w_, anc in [
            ("time",      90, "w"),
            ("severity",  80, "w"),
            ("rule",     180, "w"),
            ("summary",  340, "w"),
        ]:
            self._alert_tree.heading(c, text=c.upper())
            self._alert_tree.column(c, width=w_, anchor=anc)

        # severity tags for row colouring
        self._alert_tree.tag_configure(ALERT_SEVERITY_INFO,   foreground="#9ecbff")
        self._alert_tree.tag_configure(ALERT_SEVERITY_WARN,   foreground="#ffd766")
        self._alert_tree.tag_configure(ALERT_SEVERITY_DANGER, foreground="#ff7373")
        self._alert_tree.pack(fill="both", expand=True, padx=8, pady=8)
        self._nb.add(alert_panel, text="Alert Log")

    # ───────────────────────────────────────────────────────────────────
    # bootstrap
    # ───────────────────────────────────────────────────────────────────
    def _maybe_run_bootstrap(self) -> None:
        """Show the wizard if no model and no data exists yet."""
        if not needs_bootstrap():
            return
        # only run once per session
        if self._bootstrap_active:
            return
        dlg = BootstrapDialog(self)
        self.wait_window(dlg)
        plan = dlg.result
        if not plan:
            return
        self._bootstrap_plan   = list(plan)
        self._bootstrap_active = True
        self._consume_bootstrap_step()

    def _consume_bootstrap_step(self) -> None:
        """Pop the next (label, count) from the queue and start recording it."""
        if not self._bootstrap_plan:
            self._bootstrap_active = False
            # Trigger training only if we have at least 2 classes, each
            # with at least the minimum number of clips.
            cls = discover_classes(min_sequences=BOOTSTRAP_MIN_PER_LABEL)
            if len(cls) >= 2:
                self._status_var.set(
                    f"Bootstrap finished — {len(cls)} class(es), training…"
                )
                self._launch_training()
            else:
                self._status_var.set(
                    "Bootstrap finished.  "
                    "Record at least 2 classes to enable training."
                )
            return

        label, n = self._bootstrap_plan.pop(0)
        try:
            self._recorder.start(label, n)
        except Exception as e:
            messagebox.showerror("Could not start recording", str(e))
            self._bootstrap_plan.clear()
            self._bootstrap_active = False
            return
        self._add_btn.configure(state="disabled")
        self._train_btn.configure(state="disabled")
        remaining = len(self._bootstrap_plan)
        self._status_var.set(
            f"[bootstrap] Recording '{label}' — {n} clips "
            f"({remaining} action(s) remaining after this one)…"
        )

    # ───────────────────────────────────────────────────────────────────
    # ensure models exist
    # ───────────────────────────────────────────────────────────────────
    def _ensure_models(self) -> bool:
        items = _missing_models()
        if not items:
            return True
        names = ", ".join(p.name for p, _ in items)
        if not messagebox.askyesno(
            "Download MediaPipe models?",
            f"Required model file(s) are missing:\n\n  {names}\n\n"
            f"Download now?  (~25 MB total, one-time only.)",
        ):
            messagebox.showinfo(
                "Cannot start without models",
                "Place the following file(s) next to run.py and start again:\n\n"
                f"• {POSE_LANDMARKER_URL}\n"
                f"• {FACE_LANDMARKER_URL}\n"
                f"• {OBJECT_DETECTOR_URL}",
            )
            return False
        dlg = DownloadDialog(self, items)
        self.wait_window(dlg)
        return dlg.success

    # ───────────────────────────────────────────────────────────────────
    # thread lifecycle
    # ───────────────────────────────────────────────────────────────────
    def _start_camera(self) -> None:
        self._cam_thread = CameraThread(
            out_queue       = self._frame_queue,
            recorder        = self._recorder,
            event_stack     = self._event_stack,
            fusion_engine   = self._fusion,
            phone_state_fn  = self._current_phone_state,
        )
        self._cam_thread.start()

    def _start_phone_detector(self) -> None:
        if self._cam_thread is None:
            return
        self._phone_thread = PhoneDetectorThread(
            frame_provider = self._cam_thread.latest_frame,
        )
        self._phone_thread.start()

    def _current_phone_state(self) -> PhoneState:
        if self._phone_thread is None:
            return PhoneState()
        return self._phone_thread.snapshot()

    def _start_alert_engine(self) -> None:
        self._alert_thread = AlertEngineThread(
            engine          = self._alert_engine,
            out_queue       = self._alert_queue,
            audio_callback  = self._enqueue_audio_alert,
            interval_sec    = ALERT_EVAL_INTERVAL_SEC,
        )
        self._alert_thread.start()

    def _enqueue_audio_alert(self, alert: Alert) -> None:
        # called from the AlertEngineThread; route to audio queue
        try:
            self._audio_queue.put_nowait(alert)
        except queue.Full:
            pass

    def _start_audio_thread(self) -> None:
        # Tk's bell() must not be called from a worker thread.  Wrap it
        # in a `.after(0, …)` shim that re-enters the main loop.
        def ringer() -> None:
            try:
                self.after(0, self.bell)
            except tk.TclError:
                pass

        self._audio_thread = AudioAlertThread(
            in_queue = self._audio_queue,
            ringer   = ringer,
            enabled  = ALERT_AUDIO_ENABLED_DEFAULT,
        )
        self._audio_thread.start()

    # ───────────────────────────────────────────────────────────────────
    # model load
    # ───────────────────────────────────────────────────────────────────
    def _try_load_model(self) -> None:
        if not (MODEL_PATH.exists() and LABELS_PATH.exists()):
            self._status_var.set(
                "No trained model yet — click '+ Add movement' to begin."
            )
            self._refresh_classes_label()
            return
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt   = torch.load(MODEL_PATH, map_location=device, weights_only=False)
            if ckpt.get("input_dim") != FEATURE_DIM:
                self._status_var.set(
                    f"Saved model has {ckpt.get('input_dim')}-d input but "
                    f"current pipeline produces {FEATURE_DIM}-d features. "
                    "Recollect data and retrain."
                )
                return
            model   = build_from_checkpoint(ckpt, device)
            actions = ckpt["actions"]
            labels  = {i: a for i, a in enumerate(actions)}
            self._labels = labels
            if self._cam_thread is not None:
                self._cam_thread.set_model(model, labels)
            acc = ckpt.get("val_acc", 0.0) * 100
            self._status_var.set(
                f"Model loaded ({len(labels)} classes, val_acc={acc:.1f}%)."
            )
        except Exception as e:
            self._status_var.set(f"Could not load model: {e}")
        self._refresh_classes_label()

    # ───────────────────────────────────────────────────────────────────
    # tickers
    # ───────────────────────────────────────────────────────────────────
    def _tick_camera(self) -> None:
        try:
            payload = self._frame_queue.get_nowait()
        except queue.Empty:
            self.after(self.CAMERA_TICK_MS, self._tick_camera)
            return

        if "error" in payload:
            messagebox.showerror("Camera error", payload["error"])
            return

        bgr = payload["frame_bgr"]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        target_w = max(self._cam_label.winfo_width(), 480)
        target_h = max(self._cam_label.winfo_height(), 360)
        img.thumbnail((target_w, target_h), Image.LANCZOS)
        self._photo_ref = ImageTk.PhotoImage(img)
        self._cam_label.configure(image=self._photo_ref)

        if payload["pose_world"] is not None:
            self._viewer.update(payload["pose_world"], payload["face_world"])
        else:
            self._viewer.clear()
        self._canvas3d.draw_idle()

        self._update_header(payload)

        rs = payload["rec_state"]
        if rs["state"] == "done" and self._recorder.state == "done":
            label = rs["label"]
            self._recorder.reset()
            if self._bootstrap_active:
                self._refresh_classes_label()
                self._consume_bootstrap_step()
            else:
                self._status_var.set(
                    f"Recording complete for '{label}'.  Starting retraining…"
                )
                self._refresh_classes_label()
                self._launch_training()

        self.after(self.CAMERA_TICK_MS, self._tick_camera)

    def _update_header(self, payload: dict) -> None:
        # phone badge
        if payload.get("phone_seen"):
            self._phone_var.set(f" {PHONE_BADGE_TEXT} ")
            self._phone_lbl.configure(style="Phone.TLabel")
        else:
            self._phone_var.set("       ")
            self._phone_lbl.configure(style="PhoneOff.TLabel")

        rec = payload["rec_state"]
        if rec["state"] == "countdown":
            self._pred_var.set(f"Get ready …  {rec['count']}")
            self._pred_lbl.configure(foreground="#ffd54f")
            self._set_conf_bar(0.0, "#ffd54f")
            self._status_var.set(
                f"Recording '{rec['label']}'  ·  seq {rec['seq']+1}/{rec['total']}"
            )
            return
        if rec["state"] == "recording":
            frac = rec["frames"] / SEQUENCE_LENGTH
            self._pred_var.set(f"REC  {rec['label']}")
            self._pred_lbl.configure(foreground="#ff5252")
            self._set_conf_bar(frac, "#ff5252")
            self._status_var.set(
                f"Recording '{rec['label']}'  ·  seq {rec['seq']+1}/{rec['total']}  "
                f"·  frame {rec['frames']}/{SEQUENCE_LENGTH}"
            )
            return

        if not self._labels:
            self._pred_var.set("—")
            self._pred_lbl.configure(foreground=DIM_TEXT)
            self._set_conf_bar(0.0)
            return

        if payload["buf_len"] < SEQUENCE_LENGTH:
            self._pred_var.set(f"buffering  {payload['buf_len']}/{SEQUENCE_LENGTH}")
            self._pred_lbl.configure(foreground=DIM_TEXT)
            self._set_conf_bar(payload["buf_len"] / SEQUENCE_LENGTH, "#666666")
            return

        label = payload["fused_label"]
        conf  = payload["fused_conf"]
        synth = payload["synth"]
        if conf >= CONF_THRESHOLD:
            arrow = "▸▸" if synth else "▸"
            self._pred_var.set(f"{arrow}  {label.upper()}   {conf*100:.0f}%")
            color = "#ffb649" if synth else ACCENT_COLOR
            self._pred_lbl.configure(foreground=color)
            self._set_conf_bar(conf, color)
        else:
            self._pred_var.set(f"▸  {label}   {conf*100:.0f}%")
            self._pred_lbl.configure(foreground=DIM_TEXT)
            self._set_conf_bar(conf, "#555555")

    def _set_conf_bar(self, frac: float, color: str = ACCENT_COLOR) -> None:
        frac = max(0.0, min(1.0, frac))
        w    = self._conf_canvas.winfo_width()
        h    = self._conf_canvas.winfo_height() or 18
        self._conf_canvas.coords(self._conf_bar, 0, 0, int(w * frac), h)
        self._conf_canvas.itemconfigure(self._conf_bar, fill=color)

    # ── alerts tick ──────────────────────────────────────────────────
    def _tick_alerts(self) -> None:
        try:
            while True:
                a = self._alert_queue.get_nowait()
                self._on_alert_fired(a)
        except queue.Empty:
            pass
        self._update_banner()
        self.after(self.ALERT_TICK_MS, self._tick_alerts)

    def _on_alert_fired(self, a: Alert) -> None:
        self._alert_log.append(a)

        # forward to active session if any
        if self._session is not None and self._session.is_running():
            self._session.on_alert(a)

        # Treeview row
        time_s = time.strftime("%H:%M:%S", time.localtime(a.fired_t))
        row = self._alert_tree.insert(
            "", 0,
            values=(time_s, a.severity.upper(), a.rule_name, a.matched_summary),
            tags=(a.severity,),
        )
        # cap length
        children = self._alert_tree.get_children()
        if len(children) > ALERT_LOG_MAX_ENTRIES:
            for extra in children[ALERT_LOG_MAX_ENTRIES:]:
                self._alert_tree.delete(extra)

        # banner
        self._show_banner(a)

    def _show_banner(self, a: Alert) -> None:
        self._banner_alert = a
        self._banner_until = time.perf_counter() + ALERT_BANNER_HOLD_SEC
        bg, fg = self.BANNER_COLORS.get(a.severity, ("#222222", "#ffffff"))
        self._banner.configure(bg=bg)
        self._banner_label.configure(bg=bg, fg=fg)
        self._banner_text.set(
            f"[{a.severity.upper()}]   {a.rule_name}   ·   {a.message}"
        )
        try:
            self._banner.pack_forget()
            self._banner.pack(
                side="top", fill="x", padx=10, pady=(0, 4),
                before=self._body_frame,
            )
        except tk.TclError:
            pass

    def _hide_banner(self) -> None:
        self._banner_alert = None
        self._banner.pack_forget()

    def _update_banner(self) -> None:
        if self._banner_alert is None:
            return
        now = time.perf_counter()
        if now >= self._banner_until:
            self._hide_banner()
            return
        # flash for danger
        if self._banner_alert.severity == ALERT_SEVERITY_DANGER:
            self._banner_flash_state = not self._banner_flash_state
            bg, fg = self.BANNER_COLORS[ALERT_SEVERITY_DANGER]
            if self._banner_flash_state:
                self._banner.configure(bg="#a02020")
                self._banner_label.configure(bg="#a02020", fg="#ffffff")
            else:
                self._banner.configure(bg=bg)
                self._banner_label.configure(bg=bg, fg=fg)

    # ── session tick ─────────────────────────────────────────────────
    def _tick_session(self) -> None:
        if self._session is not None and self._session.is_running():
            elapsed = self._session.elapsed()
            total   = self._session.total()
            pct     = (elapsed / total * 100.0) if total > 0 else 0.0
            self._session_pb.configure(value=pct)
            mm, ss = divmod(int(elapsed), 60)
            tm, ts = divmod(int(total), 60)
            self._session_var.set(
                f"Session running  ·  {mm:02d}:{ss:02d} / {tm:02d}:{ts:02d}"
            )
        self.after(self.SESSION_TICK_MS, self._tick_session)

    # ── event view tick (rebuild Treeview occasionally) ─────────────
    def _tick_event_view(self) -> None:
        try:
            self._refresh_event_tree()
        except tk.TclError:
            return
        self.after(self.EVENT_VIEW_TICK_MS, self._tick_event_view)

    def _refresh_event_tree(self) -> None:
        # Only rebuild when the tab is visible to keep CPU low.
        try:
            current = self._nb.index(self._nb.select())
        except tk.TclError:
            return
        if current != 1:   # 0 = 3-D pose, 1 = stack, 2 = alerts
            return
        snap = self._event_stack.snapshot()
        self._event_tree.delete(*self._event_tree.get_children())
        # show most-recent first
        for r in reversed(snap):
            dur = r.end_t - r.start_t
            mean_conf = (r.sum_conf / r.n_samples) if r.n_samples else 0.0
            ts = time.strftime("%H:%M:%S",
                               time.localtime(time.time() - (time.perf_counter() - r.start_t)))
            self._event_tree.insert(
                "", "end",
                values=(
                    r.label, ts,
                    f"{dur:.1f}s",
                    str(r.n_samples),
                    f"{mean_conf*100:.0f}%",
                    f"{r.max_conf*100:.0f}%",
                ),
            )

    # ───────────────────────────────────────────────────────────────────
    # add movement / training
    # ───────────────────────────────────────────────────────────────────
    def _on_add_movement(self) -> None:
        if self._train_thread and self._train_thread.is_alive():
            messagebox.showinfo("Busy", "Training is in progress — please wait.")
            return
        if self._recorder.is_active:
            messagebox.showinfo("Busy", "A recording session is already running.")
            return

        dlg = AddMovementDialog(self)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        label, n = dlg.result
        try:
            self._recorder.start(label, n)
        except Exception as e:
            messagebox.showerror("Could not start recording", str(e))
            return
        self._add_btn.configure(state="disabled")
        self._train_btn.configure(state="disabled")
        self._status_var.set(f"Recording '{label}' — {n} sequences …")

    def _on_retrain(self) -> None:
        if self._train_thread and self._train_thread.is_alive():
            return
        if self._recorder.is_active:
            messagebox.showinfo("Busy", "Finish the current recording first.")
            return
        classes = discover_classes(min_sequences=1)
        if len(classes) < 2:
            messagebox.showerror(
                "Not enough data",
                "Record at least two different movements before training.",
            )
            return
        self._launch_training()

    def _launch_training(self) -> None:
        self._train_cancel.clear()
        self._add_btn.configure(state="disabled")
        self._train_btn.configure(state="disabled")
        self._cancel_btn.configure(state="normal")
        self._progress.configure(mode="indeterminate")
        self._progress.start(60)
        self._train_status_var.set("Preparing training …")

        def cb(stage: str, info: dict) -> None:
            self._training_queue.put((stage, info))

        def cancel_check() -> bool:
            return self._train_cancel.is_set()

        def worker() -> None:
            train_action_model(progress=cb, cancel=cancel_check)

        self._train_thread = threading.Thread(
            target=worker, daemon=True, name="TrainingThread",
        )
        self._train_thread.start()

    def _on_cancel_training(self) -> None:
        if self._train_thread and self._train_thread.is_alive():
            self._train_cancel.set()
            self._train_status_var.set("Cancelling …")

    def _tick_training(self) -> None:
        try:
            while True:
                stage, info = self._training_queue.get_nowait()
                self._handle_training_event(stage, info)
        except queue.Empty:
            pass
        self.after(self.TRAINING_TICK_MS, self._tick_training)

    def _handle_training_event(self, stage: str, info: dict) -> None:
        if stage == "init":
            self._progress.stop()
            self._progress.configure(mode="determinate", maximum=100, value=0)
            self._train_status_var.set(
                f"Training on {info['device'].upper()}  ·  "
                f"{info['n_train']}+{info['n_val']} samples  ·  "
                f"{len(info['classes'])} classes  ·  "
                f"{info['n_params']:,} params"
            )
        elif stage == "epoch":
            pct = info["epoch"] / max(info["total"], 1) * 100
            self._progress.configure(value=pct)
            tag = "  ← best" if info["is_best"] else ""
            self._train_status_var.set(
                f"Epoch {info['epoch']}/{info['total']}  ·  "
                f"train_acc={info['train_acc']*100:.1f}%  ·  "
                f"val_acc={info['val_acc']*100:.1f}%{tag}"
            )
        elif stage == "done":
            self._progress.stop()
            self._progress.configure(value=100)
            self._train_status_var.set(
                f"Training complete  ·  "
                f"best val_acc = {info['best_val_acc']*100:.1f}%  ·  "
                f"checkpoint saved."
            )
            self._add_btn.configure(state="normal")
            self._train_btn.configure(state="normal")
            self._cancel_btn.configure(state="disabled")
            self._train_thread = None
            self._try_load_model()
        elif stage == "error":
            self._progress.stop()
            self._train_status_var.set("Training failed.")
            self._add_btn.configure(state="normal")
            self._train_btn.configure(state="normal")
            self._cancel_btn.configure(state="disabled")
            self._train_thread = None
            messagebox.showerror("Training error", info["message"])

    # ───────────────────────────────────────────────────────────────────
    # session controls
    # ───────────────────────────────────────────────────────────────────
    def _on_session_toggle(self) -> None:
        # Treat a non-None session as "running" — the running flag is
        # only set inside the worker thread's run() loop, so there's a
        # short window after start() where a button click would
        # otherwise spawn a second session.
        if self._session is not None:
            if not messagebox.askyesno(
                "Stop session?",
                "Stop the active monitoring session and save its summary now?",
            ):
                return
            self._session.stop_early()
            return

        dlg = SessionStartDialog(self)
        self.wait_window(dlg)
        secs = getattr(dlg, "result", None)
        if not secs:
            return
        self._launch_session(float(secs))

    def _launch_session(self, duration_sec: float) -> None:
        # event stack keeps a 10-min sliding window; clear it so the
        # session captures only what happens during it.
        self._event_stack.clear()
        self._alert_engine.reset_cooldowns()

        def on_finished(path: Path, summary: SessionSummary) -> None:
            # we are on the SessionRecorder thread; jump back to UI thread
            self.after(0, self._session_finished, path, summary)

        self._session = SessionRecorder(
            stack          = self._event_stack,
            duration_sec   = duration_sec,
            tick_sec       = SESSION_TICK_SEC,
            on_finished    = on_finished,
            sessions_dir   = SESSIONS_DIR,
            filename_format= SESSION_FILENAME_FMT,
        )
        self._session.start()
        self._session_btn.configure(text="◼  Stop session")
        self._session_var.set("Session starting…")

    def _session_finished(self, path: Optional[Path],
                          summary: SessionSummary) -> None:
        self._session = None
        self._session_btn.configure(text="▶  Start 10-min session")
        self._session_pb.configure(value=0)
        self._session_var.set(
            f"Session complete  ·  saved to {path.name if path else '?'}"
        )
        SessionSummaryDialog(self, summary, str(path) if path else None)

    # ───────────────────────────────────────────────────────────────────
    # alert rules editor
    # ───────────────────────────────────────────────────────────────────
    def _on_edit_rules(self) -> None:
        labels = sorted({lab for lab in self._labels.values()} |
                        set(NOT_FOCUSED_LABELS) |
                        {SYNTH_PHONE_LABEL})
        AlertRulesDialog(self, self._alert_engine, labels_hint=labels)

    def _on_audio_toggle(self) -> None:
        if self._audio_thread is not None:
            self._audio_thread.set_enabled(self._audio_var.get())

    # ───────────────────────────────────────────────────────────────────
    # reset / classes label
    # ───────────────────────────────────────────────────────────────────
    def _on_reset(self) -> None:
        if not messagebox.askyesno(
            "Erase all recorded data?",
            "This deletes every .npy in 'action_data/' and the trained model.\n"
            "You will need to record movements again from scratch.\n\nProceed?",
        ):
            return
        if self._train_thread and self._train_thread.is_alive():
            self._train_cancel.set()
        if DATA_DIR.exists():
            shutil.rmtree(DATA_DIR, ignore_errors=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for p in (MODEL_PATH, LABELS_PATH):
            if p.exists():
                p.unlink()
        self._labels = {}
        if self._cam_thread is not None:
            self._cam_thread.set_model(None, {})
        self._event_stack.clear()
        self._alert_engine.reset_cooldowns()
        self._refresh_classes_label()
        self._status_var.set("All data erased.")

    def _refresh_classes_label(self) -> None:
        cls = discover_classes()
        if not cls:
            self._classes_var.set("No classes recorded yet.")
            return
        counts = []
        for c in cls:
            n = len(list((DATA_DIR / c).glob("seq_*.npy")))
            counts.append(f"{c} ({n})")
        self._classes_var.set("Classes: " + "   ".join(counts))

    # ───────────────────────────────────────────────────────────────────
    # close
    # ───────────────────────────────────────────────────────────────────
    def _on_close(self) -> None:
        if self._train_thread and self._train_thread.is_alive():
            if not messagebox.askyesno(
                "Quit?",
                "Training is still running. Cancel it and exit?",
            ):
                return
            self._train_cancel.set()

        if self._session is not None and self._session.is_running():
            self._session.stop_early()
            self._session.join(timeout=2.0)
            self._session = None

        # stop worker threads in reverse-dependency order
        if self._audio_thread is not None:
            self._audio_thread.stop()
            self._audio_thread.join(timeout=1.0)
        if self._alert_thread is not None:
            self._alert_thread.stop()
            self._alert_thread.join(timeout=1.0)
        if self._phone_thread is not None:
            self._phone_thread.stop()
            self._phone_thread.join(timeout=2.0)
        if self._cam_thread is not None:
            self._cam_thread.stop()
            self._cam_thread.join(timeout=2.0)

        self.destroy()


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
