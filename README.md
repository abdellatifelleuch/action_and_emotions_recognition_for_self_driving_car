# Driver Monitoring System
### Pose + FaceLandmarker + Object Detection + LSTM action recognition

A multi-threaded Tkinter application that watches a driver through a
webcam, classifies their behaviour every frame using an LSTM trained
on MediaPipe Holistic features, fuses that prediction with a
real-time phone-detection signal, accumulates a sliding 10-minute
event history, and fires user-configurable alerts when dangerous
combinations occur (e.g. *phone + drowsy + yawning at the same
time*).

It is built on top of an existing action-recognition base — the
classifier, recorder and trainer modules are unchanged. The
driver-monitoring layer is everything new.

---

## What it does

* Tracks pose and face with **MediaPipe Tasks API** at full webcam frame rate.
* Detects a **phone** in the frame with the MediaPipe ObjectDetector
  (EfficientDet-Lite0, COCO classes), running in its own thread at a
  throttled 10 Hz.
* Runs an **LSTM action classifier** on a 244-dim feature vector
  (132 pose + 60 face landmarks + 52 blendshape coefficients) with a
  60-frame sliding window.
* **Fuses** the two streams: when the action classifier says
  *not_focused / distracted / looking_away* AND a phone is currently
  visible, the prediction is relabelled `using_phone` with a slight
  confidence boost.
* Maintains an **EventStack**: every prediction goes into a 10-minute
  sliding window where consecutive same-label runs are merged
  automatically. The Treeview tab shows the timeline live.
* Evaluates **alert rules** (AND-list of `label / min-confidence /
  min-duration` conditions, with per-rule cooldown and severity tier)
  every 500 ms. Default rules ship out of the box; the in-app editor
  lets you add, edit, or delete them.
* When a rule fires, a **flashing banner** appears, an entry is added
  to the alert log, and the Tk bell rings (severity-dependent
  repetition count).
* You can record a **10-minute monitoring session**: it samples the
  EventStack at 1 Hz, attaches every fired alert, and writes a JSON
  summary to `sessions/`.
* On first launch (no model and no recorded data yet), a **bootstrap
  wizard** offers to record the four default driver-monitoring
  actions (`focused`, `not_focused`, `yawning`, `drowsy`) and
  auto-trains a model from them.

---

## File layout

| file                  | role                                                             |
|-----------------------|------------------------------------------------------------------|
| `run.py`              | entry point — `python run.py`                                    |
| `app.py`              | main window, threading orchestration, banner / session UI        |
| `config.py`           | every constant in one place — paths, dims, thresholds, defaults  |
| `landmarks.py`        | MediaPipe Holistic wrapper, builds the 244-dim feature vector    |
| `skeleton.py`         | landmark indices, body bones, face-mesh contour edges            |
| `smoothing.py`        | One-Euro filter for fluent motion + EMA on probabilities         |
| `viewer3d.py`         | Matplotlib 3-D scene                                             |
| `model.py`            | the `ActionLSTM` definition                                      |
| `collector.py`        | recorder state machine (countdown → record → save)               |
| `trainer.py`          | dataset loader + training loop with progress callbacks           |
| **`object_detector.py`** | independent thread, MediaPipe ObjectDetector, publishes PhoneState |
| **`fusion.py`**       | pure rules: action + phone → `using_phone` synth label           |
| **`event_stack.py`**  | 10-min sliding window with auto-compacted same-label runs        |
| **`alert_engine.py`** | rule dataclasses, persistent JSON, evaluator + worker thread     |
| **`audio_alerts.py`** | consumer thread that rings the Tk bell per alert severity        |
| **`session.py`**      | 10-min monitoring session recorder; writes JSON summary to disk  |
| **`bootstrap.py`**    | first-launch wizard that proposes default actions to record      |
| **`dialogs.py`**      | rule editor, session start, session summary modal Tk dialogs     |

External assets (auto-downloaded on first run, ≈ 25 MB total):

```
pose_landmarker_full.task         ← MediaPipe Pose
face_landmarker.task              ← MediaPipe FaceLandmarker
efficientdet_lite0.tflite         ← MediaPipe ObjectDetector (COCO)

action_data/                      ← recorded clips (created automatically)
action_lstm.pt                    ← LSTM checkpoint after training
action_labels.json                ← class index map
alert_rules.json                  ← persistent alert rules
sessions/                         ← per-session JSON summaries
```

---

## Threads

| thread name           | runs                                                              |
|-----------------------|-------------------------------------------------------------------|
| Tk main               | UI, banner flashing, periodic ticks                               |
| **CameraThread**      | webcam grab, MediaPipe Holistic, LSTM inference, fusion, push to event stack |
| **PhoneDetectorThread** | snapshots latest RGB frame from CameraThread, runs object detector |
| **AlertEngineThread** | evaluates every rule against the event stack at 2 Hz              |
| **AudioAlertThread**  | consumes alert queue, rings the Tk bell                           |
| **SessionRecorder**   | (optional) samples the stack at 1 Hz for a fixed duration         |
| TrainingThread        | one-shot worker, spawned when retraining                          |
| DownloadThread        | one-shot worker, fetches model files on first run                 |

---

## First run

```bash
python run.py
```

1. The app checks for the three required model files. If any are
   missing it offers to download them (≈ 25 MB total) — click **Yes**.
2. If `action_data/` is empty and no model exists yet, the **Bootstrap
   wizard** opens. Tick the actions you want to record (default: all
   four), set how many clips per action, click **Start**.
3. The recorder cycles through the actions one by one (countdown →
   record → save). When the queue is empty, training kicks off
   automatically.
4. After training, the LSTM hot-swaps in and live monitoring begins.

If you'd rather skip the wizard and add actions manually, click **+
Add movement** any time.

---

## Alert rules

Default rules shipped in `alert_engine.default_rules()`:

| name                  | severity | window | conditions                                                    |
|-----------------------|----------|--------|---------------------------------------------------------------|
| Phone + drowsy        | danger   | 30 s   | `using_phone ≥ 90% × 5 s` AND `not_focused ≥ 90% × 5 s` AND `yawning ≥ 90% × 3 s` |
| Sustained phone use   | danger   | 20 s   | `using_phone ≥ 85% × 6 s` AND `not_focused ≥ 85% × 6 s`       |
| Drowsiness            | warn     | 60 s   | `yawning ≥ 80% × 3 s` AND `drowsy ≥ 70% × 4 s`                |
| Distracted            | warn     | 15 s   | `not_focused ≥ 85% × 4 s`                                     |

Every rule has its own cooldown (10–30 s) so it doesn't spam.

Click **Edit alert rules** at the bottom of the main window to add or
remove rules. The dialog supports any label that appears in the model
or the bootstrap defaults.

---

## Sessions

Click **▶ Start 10-min session** to begin a fixed-duration monitoring
session. The progress bar fills, the event stack is reset, and every
fired alert is attached to the session record. When it finishes (or
you hit Stop), a summary dialog appears showing:

* how many seconds were spent on each label,
* total alert count broken down by severity and by rule,
* the path to the JSON file in `sessions/`.

---

## Feature vector

Every frame is encoded as a **244-dim vector**:

| component                                       | dim |
|-------------------------------------------------|----:|
| Pose world coords (33 × x, y, z, visibility)    | 132 |
| Face mesh subset (20 key landmarks × x, y, z)   |  60 |
| Blendshape scores (52 expression coefficients)  |  52 |
| **TOTAL**                                       | **244** |

---

## Tweaking

Every magic number is in `config.py`, grouped into 17 numbered
sections. Examples:

* Change `CAMERA_INDEX` to a string URL (e.g.
  `'http://10.0.0.5:8080/video?force_mjpeg=1'`) to use an IP webcam.
* Bump `PHONE_DETECT_INTERVAL_MS` to lower CPU at the cost of
  phone-detection latency.
* Tune `STACK_WINDOW_SEC` to widen/narrow the alert evaluation window.
* Edit `BOOTSTRAP_DEFAULT_ACTIONS` to change the first-run wizard.

---

## Notes

* GPU is used automatically if `torch.cuda.is_available()`.
* The alert engine is read-only against the event stack — there are
  no tight coupling points between threads other than the stack's
  internal lock and the alert queue.
* All worker threads stop cleanly on window close.
* Smoothing applies only to the 3-D viewer; the LSTM sees raw
  features.
