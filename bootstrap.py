"""
bootstrap.py
============
First-launch helper: when the user runs the app for the first time and
``action_data/`` is empty (or missing the core driver-monitoring labels),
we offer a guided "build the starter dataset" wizard.

The user explicitly asked for this:

    "from the first time i launch the program to build the dataset just
    for the first time to collect data for some meaningful actions"

The list of "meaningful actions" lives in
``config.BOOTSTRAP_DEFAULT_ACTIONS`` so it's editable in one place.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import tkinter as tk
from tkinter import ttk

from config import (
    DATA_DIR,
    BOOTSTRAP_DEFAULT_ACTIONS,
    BOOTSTRAP_MIN_PER_LABEL,
    BG_COLOR, PANEL_COLOR, ACCENT_COLOR, TEXT_COLOR, DIM_TEXT,
    SEQUENCE_LENGTH, RECORDING_FPS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-logic helpers
# ─────────────────────────────────────────────────────────────────────────────
def needs_bootstrap() -> bool:
    """
    True if any of the BOOTSTRAP_DEFAULT_ACTIONS is missing entirely from
    DATA_DIR — that's a strong signal this is the first run.
    """
    if not DATA_DIR.exists():
        return True
    have = {d.name for d in DATA_DIR.iterdir() if d.is_dir()}
    needed = {label for label, _hint, _n in BOOTSTRAP_DEFAULT_ACTIONS}
    return not needed.issubset(have)


def existing_counts() -> dict[str, int]:
    """How many .npy clips already exist for each default label."""
    out = {label: 0 for label, _, _ in BOOTSTRAP_DEFAULT_ACTIONS}
    if not DATA_DIR.exists():
        return out
    for label, _, _ in BOOTSTRAP_DEFAULT_ACTIONS:
        d = DATA_DIR / label
        if d.is_dir():
            out[label] = sum(1 for _ in d.glob("seq_*.npy"))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap wizard dialog
# ─────────────────────────────────────────────────────────────────────────────
class BootstrapDialog(tk.Toplevel):
    """
    Modal dialog explaining the wizard and letting the user confirm /
    deselect any default action and tweak its sequence count.

    Returns (via `self.result`) a list of (label, count) tuples to record,
    in order.  `None` if the user declines.
    """

    def __init__(self, parent: tk.Tk) -> None:
        super().__init__(parent)
        self.title("First-run setup — build starter dataset")
        self.configure(bg=PANEL_COLOR)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.result: Optional[List[Tuple[str, int]]] = None
        self._row_widgets: list[tuple[tk.IntVar, ttk.Spinbox, str]] = []

        self._build()

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        w, h   = self.winfo_width(), self.winfo_height()
        self.geometry(f"+{px + max(0, (pw - w) // 2)}+{py + max(0, (ph - h) // 4)}")

    # ── UI ──────────────────────────────────────────────────────────
    def _build(self) -> None:
        ttk.Label(self, text="Welcome — let's collect your starter dataset.",
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 13, "bold")).pack(padx=22, pady=(18, 6))

        explanation = (
            "The driver-monitor needs a few seconds of footage per behaviour\n"
            "before it can tell them apart.  Tick the actions you want to\n"
            "record now (you can always add more later).\n"
            "\n"
            f"Each clip is {SEQUENCE_LENGTH} frames "
            f"(~{SEQUENCE_LENGTH / RECORDING_FPS:.0f}s).  Recording starts after a 3-s countdown."
        )
        ttk.Label(self, text=explanation,
                  background=PANEL_COLOR, foreground=TEXT_COLOR,
                  justify="left").pack(padx=22, pady=4, anchor="w")

        existing = existing_counts()

        table = ttk.Frame(self, style="Panel.TFrame")
        table.pack(padx=22, pady=10, fill="x")

        # column headers
        for c, txt in enumerate(("", "Action", "Hint", "# clips", "Already")):
            tk.Label(table, text=txt, bg=PANEL_COLOR, fg=ACCENT_COLOR,
                     font=("Segoe UI", 9, "bold"))\
              .grid(row=0, column=c, sticky="w", padx=6, pady=(0, 6))

        for r, (label, hint, n_default) in enumerate(BOOTSTRAP_DEFAULT_ACTIONS, 1):
            var = tk.IntVar(value=1 if existing.get(label, 0) < BOOTSTRAP_MIN_PER_LABEL else 0)
            cb = ttk.Checkbutton(table, variable=var)
            cb.grid(row=r, column=0, padx=6, pady=4, sticky="w")

            tk.Label(table, text=label, bg=PANEL_COLOR, fg=TEXT_COLOR,
                     font=("Segoe UI", 10, "bold"))\
              .grid(row=r, column=1, padx=6, pady=4, sticky="w")

            tk.Label(table, text=hint, bg=PANEL_COLOR, fg=DIM_TEXT,
                     font=("Segoe UI", 9))\
              .grid(row=r, column=2, padx=6, pady=4, sticky="w")

            spin = ttk.Spinbox(table, from_=BOOTSTRAP_MIN_PER_LABEL, to=200, width=5)
            spin.set(n_default)
            spin.grid(row=r, column=3, padx=6, pady=4)

            already = existing.get(label, 0)
            tk.Label(table, text=f"{already}", bg=PANEL_COLOR,
                     fg=DIM_TEXT, font=("Segoe UI", 9))\
              .grid(row=r, column=4, padx=6, pady=4, sticky="w")

            self._row_widgets.append((var, spin, label))

        ttk.Label(self,
                  text="You can add custom labels at any time after this.",
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9, "italic")).pack(padx=22, pady=(0, 6))

        bar = tk.Frame(self, bg=PANEL_COLOR)
        bar.pack(pady=(2, 16))
        ttk.Button(bar, text="Skip for now", command=self._skip,
                   width=14).pack(side="left", padx=8)
        ttk.Button(bar, text="Start recording", command=self._ok,
                   style="Accent.TButton", width=18).pack(side="left", padx=8)

        self.protocol("WM_DELETE_WINDOW", self._skip)

    # ── handlers ────────────────────────────────────────────────────
    def _ok(self) -> None:
        chosen: List[Tuple[str, int]] = []
        for var, spin, label in self._row_widgets:
            if not var.get():
                continue
            try:
                n = int(spin.get())
                if n < BOOTSTRAP_MIN_PER_LABEL:
                    n = BOOTSTRAP_MIN_PER_LABEL
            except ValueError:
                n = BOOTSTRAP_MIN_PER_LABEL
            chosen.append((label, n))
        self.result = chosen
        self.destroy()

    def _skip(self) -> None:
        self.result = None
        self.destroy()
