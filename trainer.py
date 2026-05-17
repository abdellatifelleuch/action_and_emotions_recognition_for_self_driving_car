"""
trainer.py
==========
Loads sequences saved by collector.py and trains the ActionLSTM.

`train_action_model(...)` is callable from any thread.  It accepts an
optional `progress` callback so the GUI can show a live progress bar.
The callback signature is:

    progress(stage: str, info: dict) -> None

Stages emitted:
    "init"   info={device, classes, n_train, n_val, n_params}
    "epoch"  info={epoch, total, train_loss, train_acc, val_loss, val_acc}
    "done"   info={best_val_acc, checkpoint_path, labels_path, classes}
    "error"  info={message}
"""

from __future__ import annotations
import json
import random
import traceback
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

from config import (
    DATA_DIR, MODEL_PATH, LABELS_PATH,
    SEQUENCE_LENGTH, FEATURE_DIM,
    LSTM_HIDDEN, LSTM_LAYERS, DROPOUT,
    EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY,
    VAL_SPLIT, PATIENCE, LR_PATIENCE, SEED,
)
from model import ActionLSTM


# ─────────────────────────────────────────────────────────────────────────────
# reproducibility
# ─────────────────────────────────────────────────────────────────────────────
def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# dataset
# ─────────────────────────────────────────────────────────────────────────────
class PoseSequenceDataset(Dataset):
    """Loads .npy sequences from DATA_DIR/<class>/seq_*.npy."""

    def __init__(self, classes: Sequence[str]) -> None:
        self.samples: list[tuple[np.ndarray, int]] = []

        for label_idx, action in enumerate(classes):
            action_dir = DATA_DIR / action
            if not action_dir.is_dir():
                continue
            for f in sorted(action_dir.glob("seq_*.npy")):
                seq = np.load(f)
                if seq.shape == (SEQUENCE_LENGTH, FEATURE_DIM):
                    self.samples.append((seq.astype(np.float32), label_idx))
                else:
                    # shape mismatch ⇒ likely from the old 132-dim collector;
                    # skip without crashing so the user can recollect.
                    pass

        if not self.samples:
            raise RuntimeError(
                "No usable sequences found.\n"
                f"Expected shape per .npy file: ({SEQUENCE_LENGTH}, {FEATURE_DIM}).\n"
                "If you have older 132-dim recordings, delete action_data/ and "
                "record again — face mesh has been added to the feature vector."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        seq, label = self.samples[idx]
        return torch.from_numpy(seq), torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# discover classes from disk
# ─────────────────────────────────────────────────────────────────────────────
def discover_classes(min_sequences: int = 1) -> list[str]:
    """Return sorted list of classes that have ≥ min_sequences valid .npy files."""
    if not DATA_DIR.is_dir():
        return []
    out = []
    for d in sorted(DATA_DIR.iterdir()):
        if not d.is_dir():
            continue
        n = sum(
            1 for f in d.glob("seq_*.npy")
            if np.load(f, mmap_mode="r").shape == (SEQUENCE_LENGTH, FEATURE_DIM)
        )
        if n >= min_sequences:
            out.append(d.name)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# main training entry point
# ─────────────────────────────────────────────────────────────────────────────
def train_action_model(
    classes:  Optional[Sequence[str]] = None,
    progress: Optional[Callable[[str, dict], None]] = None,
    epochs:   int = EPOCHS,
    cancel:   Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Train (or retrain) the ActionLSTM on every recorded sequence.

    Returns True on success, False if cancelled or aborted with error.
    """
    cb = progress if progress is not None else (lambda *a, **k: None)

    try:
        if classes is None:
            classes = discover_classes(min_sequences=1)
        classes = list(classes)
        if len(classes) < 2:
            cb("error", {"message":
                "Need at least 2 classes with recorded data before training."})
            return False

        _set_seed()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # dataset split ───────────────────────────────────────────────
        full_ds = PoseSequenceDataset(classes)
        n_val   = max(1, int(len(full_ds) * VAL_SPLIT))
        n_train = len(full_ds) - n_val
        train_ds, val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(SEED),
        )
        pin = device.type == "cuda"
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                  shuffle=True,  num_workers=0, pin_memory=pin)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=0, pin_memory=pin)

        # model ───────────────────────────────────────────────────────
        n_classes = len(classes)
        model = ActionLSTM(
            input_dim   = FEATURE_DIM,
            hidden_dim  = LSTM_HIDDEN,
            num_layers  = LSTM_LAYERS,
            num_classes = n_classes,
            dropout     = DROPOUT,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        cb("init", {
            "device":   str(device),
            "classes":  classes,
            "n_train":  len(train_ds),
            "n_val":    len(val_ds),
            "n_params": n_params,
        })

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=LR_PATIENCE,
        )

        best_val_acc = 0.0
        bad_epochs   = 0

        for epoch in range(1, epochs + 1):
            if cancel is not None and cancel():
                cb("error", {"message": "Training cancelled."})
                return False

            # -- train phase --
            model.train()
            t_loss = t_correct = t_total = 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad()
                logits = model(x)
                loss   = criterion(logits, y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                t_loss    += loss.item() * x.size(0)
                t_correct += (logits.argmax(1) == y).sum().item()
                t_total   += x.size(0)
            train_loss = t_loss / t_total
            train_acc  = t_correct / t_total

            # -- val phase --
            model.eval()
            v_loss = v_correct = v_total = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(x)
                    loss   = criterion(logits, y)
                    v_loss    += loss.item() * x.size(0)
                    v_correct += (logits.argmax(1) == y).sum().item()
                    v_total   += x.size(0)
            val_loss = v_loss / v_total
            val_acc  = v_correct / v_total

            scheduler.step(val_acc)

            cb("epoch", {
                "epoch":      epoch,
                "total":      epochs,
                "train_loss": train_loss,
                "train_acc":  train_acc,
                "val_loss":   val_loss,
                "val_acc":    val_acc,
                "is_best":    val_acc > best_val_acc,
            })

            # checkpoint best ─────────────────────────────────────────
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                bad_epochs   = 0
                torch.save({
                    "state_dict":      model.state_dict(),
                    "input_dim":       FEATURE_DIM,
                    "hidden_dim":      LSTM_HIDDEN,
                    "num_layers":      LSTM_LAYERS,
                    "num_classes":     n_classes,
                    "dropout":         DROPOUT,
                    "sequence_length": SEQUENCE_LENGTH,
                    "actions":         classes,
                    "epoch":           epoch,
                    "val_acc":         best_val_acc,
                    "pytorch_version": torch.__version__,
                }, MODEL_PATH)
            else:
                bad_epochs += 1
                if bad_epochs >= PATIENCE:
                    break

        # write label map ─────────────────────────────────────────────
        label_map = {i: a for i, a in enumerate(classes)}
        LABELS_PATH.write_text(json.dumps(label_map, indent=2))

        cb("done", {
            "best_val_acc":    best_val_acc,
            "checkpoint_path": str(MODEL_PATH),
            "labels_path":     str(LABELS_PATH),
            "classes":         classes,
        })
        return True

    except Exception as e:                     # pragma: no cover - GUI path
        cb("error", {"message": f"{e}\n\n{traceback.format_exc()}"})
        return False
