"""
landmarks.py
============
Wraps the two MediaPipe Tasks-API detectors needed for action recognition:

    PoseLandmarker  (pose_landmarker_full.task)
        · 33 image-space landmarks
        · 33 world-space landmarks (meters, hip-centred)

    FaceLandmarker  (face_landmarker.task)
        · 478 image-space landmarks  (FaceMesh-V2)
        · 52  blendshape coefficients (expression scores)

We use the Tasks Python API exclusively — `mp.solutions.face_mesh` was
removed from mediapipe 0.10+ (the legacy module no longer ships with the
wheel), so the code below uses ONLY `mediapipe.tasks.python.vision`.

Output of `process(rgb, ts_ms)` is a `LandmarkBundle` dataclass; the
caller never gets None — always inspect `.detected` to know whether a
pose was found.

The 244-dim feature vector for the LSTM is built by `extract_features`:

    132  pose  (33 × x, y, z, visibility)
     60  face  (20 key landmarks × x, y, z)
     52  blendshapes
    ───
    244
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    POSE_LANDMARKER_MODEL, FACE_LANDMARKER_MODEL,
    FEATURE_DIM, NUM_FACE_LANDMARKS, NUM_BLENDSHAPES,
)
from skeleton import FACE_KEY_INDICES, NOSE


# ─────────────────────────────────────────────────────────────────────────────
# Output container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class LandmarkBundle:
    detected:        bool = False
    # 2-D image-normalised pose: (33, 3)  x, y, visibility
    pose_2d:         Optional[np.ndarray] = None
    # 3-D world pose:            (33, 4)  x, y, z, visibility   [meters]
    pose_world:      Optional[np.ndarray] = None
    # 2-D face mesh image-norm:  (478, 3) x, y, z
    face_2d:         Optional[np.ndarray] = None
    # Face full mesh lifted to world coords for the 3-D viewer:  (478, 3)
    face_world_full: Optional[np.ndarray] = None
    # Face KEY landmarks lifted to world coords:                 (20, 3)
    face_world_key:  Optional[np.ndarray] = None
    # Blendshape scores in canonical order (see skeleton.BLENDSHAPE_NAMES)
    blendshapes:     Optional[np.ndarray] = None  # shape (52,)


# ─────────────────────────────────────────────────────────────────────────────
# Tracker — owns both Tasks landmarkers
# ─────────────────────────────────────────────────────────────────────────────
class HolisticTracker:
    """
    Combined pose + face landmarker.  Use as a context manager so
    internal MediaPipe sessions are released cleanly on exit:

        with HolisticTracker() as tracker:
            bundle = tracker.process(rgb_image, timestamp_ms)
    """

    # Empirical scale that maps face-mesh image-normalised coords
    # (≈ 0.2 wide for a typical face) into roughly real-world meters
    # around the head.  0.5 m / unit gives a face that visually
    # matches the body skeleton.
    _FACE_WORLD_SCALE = 0.5

    def __init__(self) -> None:
        if not POSE_LANDMARKER_MODEL.exists():
            raise FileNotFoundError(
                f"Pose model not found: {POSE_LANDMARKER_MODEL}\n"
                "Download from:\n"
                "  https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_full/float16/latest/"
                "pose_landmarker_full.task"
            )
        if not FACE_LANDMARKER_MODEL.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {FACE_LANDMARKER_MODEL}\n"
                "Download from:\n"
                "  https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/latest/"
                "face_landmarker.task"
            )

        # ── PoseLandmarker options ──────────────────────────────────
        self._pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options                  = mp_python.BaseOptions(
                model_asset_path=str(POSE_LANDMARKER_MODEL)
            ),
            running_mode                  = mp_vision.RunningMode.VIDEO,
            num_poses                     = 1,
            min_pose_detection_confidence = 0.5,
            min_pose_presence_confidence  = 0.5,
            min_tracking_confidence       = 0.5,
            output_segmentation_masks     = False,
        )
        self._pose: Optional[mp_vision.PoseLandmarker] = None

        # ── FaceLandmarker options (Tasks API, V2) ──────────────────
        self._face_opts = mp_vision.FaceLandmarkerOptions(
            base_options                  = mp_python.BaseOptions(
                model_asset_path=str(FACE_LANDMARKER_MODEL)
            ),
            running_mode                          = mp_vision.RunningMode.VIDEO,
            num_faces                             = 1,
            min_face_detection_confidence         = 0.5,
            min_face_presence_confidence          = 0.5,
            min_tracking_confidence                = 0.5,
            output_face_blendshapes               = True,
            output_facial_transformation_matrixes = False,
        )
        self._face: Optional[mp_vision.FaceLandmarker] = None

    # ── context manager ─────────────────────────────────────────────
    def __enter__(self) -> "HolisticTracker":
        self._pose = mp_vision.PoseLandmarker.create_from_options(self._pose_opts)
        self._face = mp_vision.FaceLandmarker.create_from_options(self._face_opts)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._face is not None:
            self._face.close()
            self._face = None

    # ── main inference ──────────────────────────────────────────────
    def process(self, rgb: np.ndarray, ts_ms: int) -> LandmarkBundle:
        """
        Run both landmarkers on a single frame.

        `rgb` must be a contiguous uint8 array in RGB order (NOT BGR).
        `ts_ms` is the monotonically-increasing frame timestamp in ms.
        """
        bundle = LandmarkBundle()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # ── pose ────────────────────────────────────────────────────
        pose_result = self._pose.detect_for_video(mp_img, ts_ms)

        if not (pose_result.pose_landmarks and pose_result.pose_world_landmarks):
            return bundle  # detected = False, all fields None

        lm2d = pose_result.pose_landmarks[0]
        lm3d = pose_result.pose_world_landmarks[0]

        bundle.pose_2d = np.array(
            [[p.x, p.y, p.visibility] for p in lm2d], dtype=np.float32,
        )
        bundle.pose_world = np.array(
            [[p.x, p.y, p.z, p.visibility] for p in lm3d], dtype=np.float32,
        )
        bundle.detected = True

        # ── face landmarker ─────────────────────────────────────────
        face_result = self._face.detect_for_video(mp_img, ts_ms)

        if face_result.face_landmarks:
            face = face_result.face_landmarks[0]
            bundle.face_2d = np.array(
                [[p.x, p.y, p.z] for p in face], dtype=np.float32,
            )
            (bundle.face_world_full,
             bundle.face_world_key) = self._lift_face_to_world(
                bundle.face_2d, bundle.pose_world,
            )

        if face_result.face_blendshapes:
            cats = face_result.face_blendshapes[0]
            bundle.blendshapes = np.array(
                [c.score for c in cats], dtype=np.float32,
            )

        return bundle

    # ── face → world transform ───────────────────────────────────────
    def _lift_face_to_world(
        self,
        face_2d:    np.ndarray,   # (478, 3)
        pose_world: np.ndarray,   # (33, 4)
    ):
        """
        Move FaceMesh from image-normalised coords into the same metric
        world as the pose, anchored at the pose's NOSE landmark.
        """
        face_nose_2d = face_2d[1]                    # FaceMesh nose tip (idx 1)
        pose_nose_3d = pose_world[NOSE, :3]          # pose nose in meters

        delta = (face_2d - face_nose_2d) * self._FACE_WORLD_SCALE
        face_world = np.empty_like(delta)
        face_world[:, 0] = pose_nose_3d[0] + delta[:, 0]
        face_world[:, 1] = pose_nose_3d[1] + delta[:, 1]
        face_world[:, 2] = pose_nose_3d[2] + delta[:, 2]

        face_key = face_world[FACE_KEY_INDICES]
        return face_world, face_key


# ─────────────────────────────────────────────────────────────────────────────
# Feature vector for the LSTM
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(bundle: LandmarkBundle) -> np.ndarray:
    """
    Build the 244-d input vector.

      [pose_x, pose_y, pose_z, vis] × 33   = 132
      [face_x, face_y, face_z]      × 20   =  60
      [blendshape_score]            × 52   =  52
      ──────────────────────────────────── = 244

    If pose isn't detected this frame we return zeros so the downstream
    LSTM never sees NaNs.  If only the face mesh / blendshapes are
    missing, those slots are filled with the pose-nose / zeros so the
    feature vector has a stable layout.
    """
    if not bundle.detected:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # Pose --------------------------------------------------------------
    pose_part = bundle.pose_world.reshape(-1).astype(np.float32)        # (132,)
    if pose_part.shape[0] < 132:
        pose_part = np.pad(pose_part, (0, 132 - pose_part.shape[0]))
    pose_part = pose_part[:132]

    # Face landmarks subset --------------------------------------------
    if bundle.face_world_key is not None:
        face_part = bundle.face_world_key.reshape(-1).astype(np.float32)  # (60,)
    else:
        nose = bundle.pose_world[NOSE, :3].astype(np.float32)
        face_part = np.tile(nose, NUM_FACE_LANDMARKS)
    if face_part.shape[0] < 60:
        face_part = np.pad(face_part, (0, 60 - face_part.shape[0]))
    face_part = face_part[:60]

    # Blendshapes ------------------------------------------------------
    if bundle.blendshapes is not None:
        bs_part = bundle.blendshapes.astype(np.float32)
    else:
        bs_part = np.zeros(NUM_BLENDSHAPES, dtype=np.float32)
    if bs_part.shape[0] < NUM_BLENDSHAPES:
        bs_part = np.pad(bs_part, (0, NUM_BLENDSHAPES - bs_part.shape[0]))
    bs_part = bs_part[:NUM_BLENDSHAPES]

    feat = np.concatenate([pose_part, face_part, bs_part]).astype(np.float32)
    assert feat.shape[0] == FEATURE_DIM
    return feat
