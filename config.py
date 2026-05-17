"""
config.py
=========
Single source of truth for paths, hyper-parameters and feature layout.

Every magic number in the codebase is hoisted up here as a NAMED CONSTANT
so behaviour can be tweaked from one place without grepping through code.

Sections:
    1.  paths
    2.  remote URLs (auto-download)
    3.  camera & frame
    4.  feature vector layout (LSTM input)
    5.  LSTM architecture
    6.  training
    7.  recording
    8.  prediction smoothing
    9.  one-euro filter
    10. UI styling
    11. object detection (phone)
    12. fusion (action + phone -> using_phone)
    13. event stack (sliding 10-minute memory)
    14. alert engine (rule-based driver warnings)
    15. session recorder (10-minute monitoring sessions)
    16. bootstrap (first-launch default dataset)
    17. audio alerts
"""

from pathlib import Path


# ── 1. paths ────────────────────────────────────────────────────────────────
BASE_DIR              = Path(__file__).resolve().parent
POSE_LANDMARKER_MODEL = BASE_DIR / "pose_landmarker_full.task"
FACE_LANDMARKER_MODEL = BASE_DIR / "face_landmarker.task"
OBJECT_DETECTOR_MODEL = BASE_DIR / "efficientdet_lite0.tflite"

DATA_DIR              = BASE_DIR / "action_data"
MODEL_PATH            = BASE_DIR / "action_lstm.pt"
LABELS_PATH           = BASE_DIR / "action_labels.json"

# Persistent state files for the new subsystems
ALERT_RULES_PATH      = BASE_DIR / "alert_rules.json"
APP_STATE_PATH        = BASE_DIR / "app_state.json"
SESSIONS_DIR          = BASE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


# ── 2. remote URLs (auto-download on first run) ─────────────────────────────
POSE_LANDMARKER_URL   = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)
FACE_LANDMARKER_URL   = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/"
    "face_landmarker.task"
)
OBJECT_DETECTOR_URL   = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite0/float16/latest/"
    "efficientdet_lite0.tflite"
)


# ── 3. camera & frame ──────────────────────────────────────────────────────
# Set to an int (0, 1, …) for a local USB / web-cam, or to an IP-cam URL.
# Default is 0 (the first local camera) so the app runs anywhere out of the box.
# To use a phone IP-cam, replace with e.g.
#CAMERA_INDEX = "http://10.27.114.155:8080/video?force_mjpeg=1"
CAMERA_INDEX            = 0
#CAMERA_INDEX            = r"C:\Users\LOQ\Desktop\vid.mp4"
FRAME_WIDTH             = 640
FRAME_HEIGHT            = 480
CAMERA_OPEN_RETRY_COUNT = 3      # how many times to retry opening the cam
CAMERA_OPEN_RETRY_SLEEP = 0.5    # seconds between retries
CAMERA_READ_FAIL_SLEEP  = 0.01   # short nap when cap.read() returns False
CAMERA_FPS_HINT         = 30     # used for timestamp generation only


# ── 4. feature vector layout ────────────────────────────────────────────────
SEQUENCE_LENGTH         = 60     # frames per recorded clip (~2s at 30fps)
DEFAULT_SEQUENCES       = 30     # default # of clips per new movement

NUM_POSE_LANDMARKS      = 33
POSE_FEATURES_PER_LM    = 4      # x, y, z, visibility
POSE_FEATURE_DIM        = NUM_POSE_LANDMARKS * POSE_FEATURES_PER_LM    # 132

NUM_FACE_LANDMARKS      = 20
FACE_FEATURES_PER_LM    = 3      # x, y, z
FACE_LM_FEATURE_DIM     = NUM_FACE_LANDMARKS * FACE_FEATURES_PER_LM    # 60

NUM_BLENDSHAPES         = 52
BLENDSHAPES_FEATURE_DIM = NUM_BLENDSHAPES                              # 52

FEATURE_DIM = (POSE_FEATURE_DIM
               + FACE_LM_FEATURE_DIM
               + BLENDSHAPES_FEATURE_DIM)                              # 244


# ── 5. LSTM architecture ────────────────────────────────────────────────────
LSTM_HIDDEN          = 128
LSTM_LAYERS          = 2
DROPOUT              = 0.30
LSTM_HEAD_HIDDEN     = 64        # MLP head intermediate width


# ── 6. training ─────────────────────────────────────────────────────────────
EPOCHS               = 80
BATCH_SIZE           = 16
LR                   = 1e-3
WEIGHT_DECAY         = 1e-4
VAL_SPLIT            = 0.15
PATIENCE             = 12        # early-stopping patience (epochs)
LR_PATIENCE          = 6         # ReduceLROnPlateau patience (epochs)
LR_REDUCE_FACTOR     = 0.5
GRAD_CLIP_NORM       = 1.0
SEED                 = 42


# ── 7. recording ────────────────────────────────────────────────────────────
COUNTDOWN_SEC        = 3         # get-ready before each clip
RECORDING_FPS        = 30        # nominal; used for clip-duration display


# ── 8. prediction smoothing ─────────────────────────────────────────────────
PRED_SMOOTH          = 0.60      # EMA weight on softmax probabilities
CONF_THRESHOLD       = 0.50      # min confidence to consider a label "active"


# ── 9. one-euro filter (per-landmark coordinate smoothing) ──────────────────
ONE_EURO_FREQ        = 30.0
ONE_EURO_MIN_CUTOFF  = 1.0
ONE_EURO_BETA        = 0.07
ONE_EURO_D_CUTOFF    = 1.0


# ── 10. UI styling ──────────────────────────────────────────────────────────
BG_COLOR             = "#0a0a0a"
PANEL_COLOR          = "#111111"
ACCENT_COLOR         = "#00e5ff"
SECONDARY_COLOR      = "#4fc3f7"
FACE_DOT_COLOR       = "#ffb74d"
GRID_COLOR           = "#1f1f1f"
TEXT_COLOR           = "#dddddd"
DIM_TEXT             = "#888888"

# alert-banner colours by severity
ALERT_INFO_COLOR     = "#4fc3f7"
ALERT_WARN_COLOR     = "#ffb300"
ALERT_DANGER_COLOR   = "#ff5252"
ALERT_BG_DANGER      = "#3a1313"
ALERT_BG_WARN        = "#3a3010"

# UI tick rates (milliseconds)
UI_TICK_CAMERA_MS    = 15
UI_TICK_TRAINING_MS  = 80
UI_TICK_ALERT_MS     = 120
UI_TICK_STACK_MS     = 250


# ── 11. object detection (phone) ────────────────────────────────────────────
# We use the MediaPipe ObjectDetector task (EfficientDet-Lite0, COCO classes).
# COCO has a "cell phone" class which is what we want for distracted-driving.
PHONE_CLASS_NAMES         = ("cell phone",)   # accepted COCO label strings
PHONE_DETECTION_THRESHOLD = 0.40              # min score to count as a phone
PHONE_MAX_RESULTS         = 3                 # top-K detections per frame
PHONE_DETECT_INTERVAL_MS  = 100               # don't run object det every frame
PHONE_PRESENCE_TTL_SEC    = 1.5               # how long a phone "stays seen"
PHONE_BBOX_COLOR_BGR      = (0, 165, 255)     # orange in BGR (cv2)
PHONE_BBOX_THICKNESS      = 3
PHONE_BADGE_TEXT          = "PHONE"


# ── 12. fusion (action + phone -> using_phone) ──────────────────────────────
# The fusion engine relabels the prediction stream:
#   if  predicted_action in NOT_FOCUSED_LABELS  AND  phone_visible
#   then final_label = SYNTH_PHONE_LABEL with conf = min(action_conf+boost, 1)
NOT_FOCUSED_LABELS        = ("not_focused", "distracted", "looking_away")
SYNTH_PHONE_LABEL         = "using_phone"
FUSION_PHONE_BOOST        = 0.05   # additive boost so synth label tends
                                   # to clear CONF_THRESHOLD comfortably


# ── 13. event stack (sliding 10-minute memory) ──────────────────────────────
# The stack stores every (label, conf, t) the system produces.  Consecutive
# same-label events are merged into a single "run" for cheap querying.
# A run older than STACK_WINDOW_SEC is automatically evicted.
STACK_WINDOW_SEC          = 600.0    # 10 minutes
STACK_MIN_PUSH_INTERVAL_S = 0.10     # drop pushes faster than 10 Hz
STACK_RUN_BREAK_GAP_SEC   = 0.75     # gap (s) that closes an active run
STACK_MIN_RUN_DURATION    = 0.20     # ignore micro-runs (< 200 ms)
STACK_MAX_RUNS            = 4096     # hard cap to prevent unbounded growth


# ── 14. alert engine ────────────────────────────────────────────────────────
ALERT_EVAL_INTERVAL_SEC     = 0.50   # how often the rule evaluator wakes
ALERT_RULE_DEFAULT_COOLDOWN = 15.0   # seconds between repeat firings
ALERT_RULE_DEFAULT_WINDOW   = 30.0   # rule looks back this many seconds
ALERT_BANNER_HOLD_SEC       = 6.0    # banner stays visible at least this long
ALERT_LOG_MAX_ENTRIES       = 200    # ring-buffered alert history
ALERT_AUDIO_ENABLED_DEFAULT = True
ALERT_BELL_REPEAT_DANGER    = 4
ALERT_BELL_REPEAT_WARN      = 2
ALERT_BELL_REPEAT_INFO      = 1
ALERT_BELL_INTERVAL_SEC     = 0.18

# Severity tiers
ALERT_SEVERITY_INFO    = "info"
ALERT_SEVERITY_WARN    = "warn"
ALERT_SEVERITY_DANGER  = "danger"
ALERT_SEVERITIES       = (ALERT_SEVERITY_INFO,
                          ALERT_SEVERITY_WARN,
                          ALERT_SEVERITY_DANGER)


# ── 15. session recorder ────────────────────────────────────────────────────
SESSION_DEFAULT_LENGTH_SEC = 600.0    # 10 minutes
SESSION_TICK_SEC           = 1.0      # one summary row per second
SESSION_FILENAME_FMT       = "session_%Y%m%d_%H%M%S.json"


# ── 16. bootstrap (first-launch default dataset) ────────────────────────────
# When the program is launched for the FIRST time (no recorded data yet),
# the bootstrap wizard offers to record samples for these driver-monitoring
# core actions.  Each entry: (label, human-friendly hint, default # clips)
BOOTSTRAP_DEFAULT_ACTIONS = [
    ("focused",      "Eyes forward, calm face, hands as if on the wheel.", 20),
    ("not_focused",  "Look away (left/right/down), head turned off-axis.", 20),
    ("yawning",      "Open your mouth wide as if yawning.",                15),
    ("drowsy",       "Eyes half-closed, head nodding slightly.",           15),
]
BOOTSTRAP_MIN_PER_LABEL = 8       # below this, training won't run reliably


# ── 17. audio alerts ────────────────────────────────────────────────────────
AUDIO_BELL_USE_TK    = True       # use Tk's bell() (cross-platform)
AUDIO_THREAD_NAME    = "AudioAlertThread"
