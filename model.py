"""
model.py
========
Single source of truth for the ActionLSTM architecture.
Imported by trainer.py (training) and app.py (inference).
"""

from __future__ import annotations
import torch
import torch.nn as nn


class ActionLSTM(nn.Module):
    """
    Stacked LSTM → LayerNorm → MLP head → logits.

    Input  : (batch, T, F)
    Output : (batch, num_classes) raw logits — apply CrossEntropyLoss in
             training, softmax for inference.
    """

    def __init__(
        self,
        input_dim:   int,
        hidden_dim:  int,
        num_layers:  int,
        num_classes: int,
        dropout:     float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = input_dim,
            hidden_size   = hidden_dim,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = False,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout    = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)         # (B, T, H)
        last   = out[:, -1, :]        # last time-step
        last   = self.layer_norm(last)
        last   = self.dropout(last)
        return self.head(last)        # (B, num_classes) logits


def build_from_checkpoint(ckpt: dict, device: torch.device) -> ActionLSTM:
    """Reconstruct an ActionLSTM from the meta saved in `ckpt`."""
    model = ActionLSTM(
        input_dim   = ckpt["input_dim"],
        hidden_dim  = ckpt["hidden_dim"],
        num_layers  = ckpt["num_layers"],
        num_classes = ckpt["num_classes"],
        dropout     = ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
