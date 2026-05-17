"""
dialogs.py
==========
Tk dialogs that didn't exist in the original codebase:

    AlertRulesDialog    – CRUD-style editor for the alert rule "stack"
    RuleEditDialog      – inner editor used by AlertRulesDialog
    SessionSummaryDialog – pretty-printed summary after a session ends
    SessionStartDialog   – pick session length, optional notes

The Add-movement dialog stays in app.py for backward compatibility.
"""

from __future__ import annotations

from typing import List, Optional

import tkinter as tk
from tkinter import ttk, messagebox

from config import (
    PANEL_COLOR, ACCENT_COLOR, TEXT_COLOR, DIM_TEXT,
    ALERT_SEVERITIES, ALERT_RULE_DEFAULT_COOLDOWN, ALERT_RULE_DEFAULT_WINDOW,
    SESSION_DEFAULT_LENGTH_SEC,
)
from alert_engine import AlertRule, RuleCondition
from session import SessionSummary


# ─────────────────────────────────────────────────────────────────────────────
# Rule editor
# ─────────────────────────────────────────────────────────────────────────────
class RuleEditDialog(tk.Toplevel):
    """Edit (or create) a single AlertRule.  Returns the new rule via .result."""

    def __init__(
        self,
        parent:  tk.Tk,
        rule:    Optional[AlertRule]   = None,
        labels_hint: List[str]         = (),
    ) -> None:
        super().__init__(parent)
        self.title("Alert rule" if rule is None else f"Edit rule — {rule.name}")
        self.configure(bg=PANEL_COLOR)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result: Optional[AlertRule] = None
        self._labels_hint = list(labels_hint)

        if rule is None:
            rule = AlertRule(
                name="new_rule",
                conditions=[RuleCondition(label="not_focused",
                                          min_confidence=0.9,
                                          min_duration_sec=3.0)],
                window_sec=ALERT_RULE_DEFAULT_WINDOW,
                cooldown_sec=ALERT_RULE_DEFAULT_COOLDOWN,
            )
        self._rule = AlertRule(
            name=rule.name, severity=rule.severity, message=rule.message,
            conditions=[RuleCondition(c.label, c.min_confidence, c.min_duration_sec)
                        for c in rule.conditions],
            window_sec=rule.window_sec, cooldown_sec=rule.cooldown_sec,
            enabled=rule.enabled,
        )

        self._cond_rows: list[tuple[ttk.Entry, ttk.Spinbox, ttk.Spinbox]] = []
        self._build()

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        w, h   = self.winfo_width(), self.winfo_height()
        self.geometry(f"+{px + max(0, (pw - w)//2)}+{py + max(0, (ph - h)//4)}")

    def _build(self) -> None:
        pad = {"padx": 10, "pady": 4}

        # Header
        ttk.Label(self, text="Rule definition",
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 12, "bold")).pack(anchor="w",
                                                       padx=14, pady=(14, 4))

        meta = ttk.Frame(self, style="Panel.TFrame")
        meta.pack(fill="x", padx=14, pady=4)

        # Name
        tk.Label(meta, text="Name:", bg=PANEL_COLOR, fg=TEXT_COLOR)\
            .grid(row=0, column=0, sticky="w", **pad)
        self._name_entry = ttk.Entry(meta, width=32)
        self._name_entry.insert(0, self._rule.name)
        self._name_entry.grid(row=0, column=1, sticky="w", **pad)

        # Severity
        tk.Label(meta, text="Severity:", bg=PANEL_COLOR, fg=TEXT_COLOR)\
            .grid(row=0, column=2, sticky="w", **pad)
        self._sev_var = tk.StringVar(value=self._rule.severity)
        self._sev_menu = ttk.OptionMenu(meta, self._sev_var,
                                         self._rule.severity, *ALERT_SEVERITIES)
        self._sev_menu.grid(row=0, column=3, sticky="w", **pad)

        # Message
        tk.Label(meta, text="Message:", bg=PANEL_COLOR, fg=TEXT_COLOR)\
            .grid(row=1, column=0, sticky="w", **pad)
        self._msg_entry = ttk.Entry(meta, width=60)
        self._msg_entry.insert(0, self._rule.message)
        self._msg_entry.grid(row=1, column=1, columnspan=3, sticky="we", **pad)

        # Window / cooldown
        tk.Label(meta, text="Window (s):", bg=PANEL_COLOR, fg=TEXT_COLOR)\
            .grid(row=2, column=0, sticky="w", **pad)
        self._window_spin = ttk.Spinbox(meta, from_=2.0, to=600.0,
                                         increment=1.0, width=8)
        self._window_spin.set(str(self._rule.window_sec))
        self._window_spin.grid(row=2, column=1, sticky="w", **pad)

        tk.Label(meta, text="Cooldown (s):", bg=PANEL_COLOR, fg=TEXT_COLOR)\
            .grid(row=2, column=2, sticky="w", **pad)
        self._cooldown_spin = ttk.Spinbox(meta, from_=1.0, to=600.0,
                                           increment=1.0, width=8)
        self._cooldown_spin.set(str(self._rule.cooldown_sec))
        self._cooldown_spin.grid(row=2, column=3, sticky="w", **pad)

        # Enabled
        self._enabled_var = tk.IntVar(value=1 if self._rule.enabled else 0)
        ttk.Checkbutton(meta, text="Enabled", variable=self._enabled_var)\
            .grid(row=3, column=0, sticky="w", **pad)

        # Conditions
        ttk.Label(self, text=("Conditions (ALL must be true within the window)"),
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 11, "bold"))\
            .pack(anchor="w", padx=14, pady=(10, 2))
        if self._labels_hint:
            ttk.Label(self,
                      text=("Known labels: " + ", ".join(self._labels_hint)),
                      background=PANEL_COLOR, foreground=DIM_TEXT,
                      font=("Segoe UI", 9, "italic"))\
                .pack(anchor="w", padx=14, pady=(0, 6))

        self._cond_frame = ttk.Frame(self, style="Panel.TFrame")
        self._cond_frame.pack(fill="x", padx=14, pady=4)
        self._render_conditions()

        # Add condition button
        ttk.Button(self, text="+ add condition",
                   command=self._add_cond).pack(padx=14, pady=4, anchor="w")

        # Buttons
        bar = tk.Frame(self, bg=PANEL_COLOR)
        bar.pack(pady=12)
        ttk.Button(bar, text="Cancel", command=self._cancel,
                   width=10).pack(side="left", padx=6)
        ttk.Button(bar, text="Save", command=self._ok,
                   style="Accent.TButton", width=12).pack(side="left", padx=6)

    def _render_conditions(self) -> None:
        for child in list(self._cond_frame.children.values()):
            child.destroy()
        self._cond_rows.clear()

        # Headers
        for c, txt in enumerate(("#", "Label", "Min conf (%)",
                                 "Min duration (s)", "")):
            tk.Label(self._cond_frame, text=txt,
                     bg=PANEL_COLOR, fg=DIM_TEXT,
                     font=("Segoe UI", 9, "bold"))\
              .grid(row=0, column=c, padx=4, pady=4, sticky="w")

        for r, cond in enumerate(self._rule.conditions, start=1):
            tk.Label(self._cond_frame, text=str(r),
                     bg=PANEL_COLOR, fg=TEXT_COLOR)\
              .grid(row=r, column=0, padx=4, pady=2, sticky="w")
            label_entry = ttk.Entry(self._cond_frame, width=22)
            label_entry.insert(0, cond.label)
            label_entry.grid(row=r, column=1, padx=4, pady=2, sticky="w")

            conf_spin = ttk.Spinbox(self._cond_frame, from_=10, to=100,
                                     increment=5, width=6)
            conf_spin.set(int(round(cond.min_confidence * 100)))
            conf_spin.grid(row=r, column=2, padx=4, pady=2, sticky="w")

            dur_spin = ttk.Spinbox(self._cond_frame, from_=0.5, to=60.0,
                                    increment=0.5, width=6)
            dur_spin.set(f"{cond.min_duration_sec:.1f}")
            dur_spin.grid(row=r, column=3, padx=4, pady=2, sticky="w")

            ttk.Button(self._cond_frame, text="✕", width=3,
                       command=lambda i=r-1: self._del_cond(i))\
              .grid(row=r, column=4, padx=4, pady=2, sticky="w")

            self._cond_rows.append((label_entry, conf_spin, dur_spin))

    def _add_cond(self) -> None:
        self._collect_back_into_rule()
        self._rule.conditions.append(
            RuleCondition(label="", min_confidence=0.9, min_duration_sec=3.0)
        )
        self._render_conditions()

    def _del_cond(self, idx: int) -> None:
        self._collect_back_into_rule()
        if 0 <= idx < len(self._rule.conditions):
            self._rule.conditions.pop(idx)
        self._render_conditions()

    def _collect_back_into_rule(self) -> None:
        new_conds: list[RuleCondition] = []
        for label_entry, conf_spin, dur_spin in self._cond_rows:
            label = label_entry.get().strip()
            try:
                conf = float(conf_spin.get()) / 100.0
            except ValueError:
                conf = 0.9
            try:
                dur = float(dur_spin.get())
            except ValueError:
                dur = 3.0
            new_conds.append(RuleCondition(label, conf, dur))
        self._rule.conditions = new_conds

    def _ok(self) -> None:
        self._collect_back_into_rule()
        name = self._name_entry.get().strip()
        if not name:
            messagebox.showerror("Invalid", "Rule name is required.",
                                 parent=self)
            return
        try:
            window = float(self._window_spin.get())
            cooldown = float(self._cooldown_spin.get())
        except ValueError:
            messagebox.showerror("Invalid", "Window and cooldown must be numbers.",
                                 parent=self)
            return
        good_conds = [c for c in self._rule.conditions if c.label.strip()]
        if not good_conds:
            messagebox.showerror("Invalid", "Need at least one condition with a label.",
                                 parent=self)
            return
        self.result = AlertRule(
            name=name,
            severity=self._sev_var.get(),
            message=self._msg_entry.get().strip(),
            conditions=good_conds,
            window_sec=window,
            cooldown_sec=cooldown,
            enabled=bool(self._enabled_var.get()),
        )
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Rules list dialog
# ─────────────────────────────────────────────────────────────────────────────
class AlertRulesDialog(tk.Toplevel):
    """List the current rule stack with add/edit/delete/reset buttons."""

    def __init__(
        self,
        parent:  tk.Tk,
        engine,                   # alert_engine.AlertEngine (forward-ref)
        labels_hint: List[str] = (),
    ) -> None:
        super().__init__(parent)
        self.title("Alert rules — the stack")
        self.configure(bg=PANEL_COLOR)
        self.transient(parent)
        self.grab_set()
        self._engine = engine
        self._labels_hint = list(labels_hint)

        self._tree: ttk.Treeview = self._build()
        self._refresh()

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        self.geometry(f"+{px + 50}+{py + 50}")

    def _build(self) -> ttk.Treeview:
        ttk.Label(self, text="Rules are evaluated continuously. "
                              "Edit / add / disable to define alert behaviour.",
                  background=PANEL_COLOR, foreground=DIM_TEXT,
                  font=("Segoe UI", 9, "italic"))\
            .pack(padx=14, pady=(14, 6), anchor="w")

        cols = ("name", "severity", "window", "cooldown", "conditions", "enabled")
        tree = ttk.Treeview(self, columns=cols, show="headings", height=12)
        widths = (180, 80, 80, 90, 380, 70)
        for c, w in zip(cols, widths):
            tree.heading(c, text=c.title())
            tree.column(c, width=w, anchor="w")
        tree.pack(fill="both", expand=True, padx=14, pady=4)

        bar = tk.Frame(self, bg=PANEL_COLOR)
        bar.pack(fill="x", padx=14, pady=(6, 14))
        ttk.Button(bar, text="+ add", command=self._add).pack(side="left", padx=4)
        ttk.Button(bar, text="edit",  command=self._edit).pack(side="left", padx=4)
        ttk.Button(bar, text="delete", command=self._delete).pack(side="left", padx=4)
        ttk.Button(bar, text="reset to defaults",
                   command=self._reset).pack(side="left", padx=14)
        ttk.Button(bar, text="Close", command=self.destroy,
                   style="Accent.TButton").pack(side="right", padx=4)

        tree.bind("<Double-1>", lambda _e: self._edit())
        return tree

    def _refresh(self) -> None:
        for item in self._tree.get_children():
            self._tree.delete(item)
        for r in self._engine.get_rules():
            cstr = " AND ".join(
                f"{c.label}≥{int(c.min_confidence*100)}%≥{c.min_duration_sec:.1f}s"
                for c in r.conditions
            )
            self._tree.insert("", "end", iid=r.name, values=(
                r.name, r.severity,
                f"{r.window_sec:.0f}s", f"{r.cooldown_sec:.0f}s",
                cstr, "✓" if r.enabled else "✗",
            ))

    def _selected_rule(self) -> Optional[AlertRule]:
        sel = self._tree.selection()
        if not sel:
            return None
        name = sel[0]
        for r in self._engine.get_rules():
            if r.name == name:
                return r
        return None

    def _add(self) -> None:
        dlg = RuleEditDialog(self, None, self._labels_hint)
        self.wait_window(dlg)
        if dlg.result is not None:
            # Avoid name collisions
            existing = {r.name for r in self._engine.get_rules()}
            base = dlg.result.name
            n = 2
            while dlg.result.name in existing:
                dlg.result.name = f"{base}_{n}"
                n += 1
            self._engine.add_rule(dlg.result)
            self._refresh()

    def _edit(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        dlg = RuleEditDialog(self, rule, self._labels_hint)
        self.wait_window(dlg)
        if dlg.result is not None:
            # remove old, add new (handles rename properly)
            self._engine.remove_rule(rule.name)
            self._engine.add_rule(dlg.result)
            self._refresh()

    def _delete(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        if not messagebox.askyesno("Delete rule?", f"Delete '{rule.name}'?",
                                    parent=self):
            return
        self._engine.remove_rule(rule.name)
        self._refresh()

    def _reset(self) -> None:
        if not messagebox.askyesno("Reset rules?",
                                    "Discard all rules and restore defaults?",
                                    parent=self):
            return
        self._engine.reset_to_defaults()
        self._refresh()


# ─────────────────────────────────────────────────────────────────────────────
# Session start dialog
# ─────────────────────────────────────────────────────────────────────────────
class SessionStartDialog(tk.Toplevel):
    """Pick session duration."""

    def __init__(self, parent: tk.Tk) -> None:
        super().__init__(parent)
        self.title("Start monitoring session")
        self.configure(bg=PANEL_COLOR)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result: Optional[float] = None

        ttk.Label(self,
                  text="A session continuously monitors the driver and "
                       "writes a JSON summary at the end.",
                  background=PANEL_COLOR, foreground=TEXT_COLOR,
                  wraplength=380, justify="left")\
            .pack(padx=18, pady=(16, 6))

        row = tk.Frame(self, bg=PANEL_COLOR)
        row.pack(padx=18, pady=10)
        tk.Label(row, text="Duration (minutes):",
                 bg=PANEL_COLOR, fg=TEXT_COLOR).pack(side="left")
        self._spin = ttk.Spinbox(row, from_=1, to=120, increment=1, width=6)
        self._spin.set(int(round(SESSION_DEFAULT_LENGTH_SEC / 60)))
        self._spin.pack(side="left", padx=8)

        bar = tk.Frame(self, bg=PANEL_COLOR)
        bar.pack(pady=(4, 14))
        ttk.Button(bar, text="Cancel", command=self._cancel,
                   width=10).pack(side="left", padx=6)
        ttk.Button(bar, text="Start", command=self._ok,
                   style="Accent.TButton", width=12).pack(side="left", padx=6)

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        self.geometry(f"+{px + 100}+{py + 80}")

    def _ok(self) -> None:
        try:
            mins = max(1, int(self._spin.get()))
        except ValueError:
            mins = int(round(SESSION_DEFAULT_LENGTH_SEC / 60))
        self.result = float(mins * 60)
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Session summary dialog
# ─────────────────────────────────────────────────────────────────────────────
class SessionSummaryDialog(tk.Toplevel):
    """Pretty printout of a SessionSummary after a session ends."""

    def __init__(self, parent: tk.Tk, summary: SessionSummary,
                 file_path: Optional[str] = None) -> None:
        super().__init__(parent)
        self.title("Session summary")
        self.configure(bg=PANEL_COLOR)
        self.resizable(True, True)
        self.transient(parent)

        ttk.Label(self, text="Session summary",
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 13, "bold"))\
            .pack(anchor="w", padx=14, pady=(14, 4))

        meta = (
            f"Started: {summary.started_at}\n"
            f"Ended:   {summary.ended_at}\n"
            f"Duration: {summary.duration_sec:.1f}s\n"
            f"Total alerts: {summary.total_alerts}\n"
        )
        if file_path:
            meta += f"\nSaved to: {file_path}\n"
        ttk.Label(self, text=meta, background=PANEL_COLOR, foreground=TEXT_COLOR,
                  justify="left").pack(anchor="w", padx=14, pady=4)

        # Per-label breakdown
        ttk.Label(self, text="Time per label",
                  background=PANEL_COLOR, foreground=ACCENT_COLOR,
                  font=("Segoe UI", 11, "bold"))\
            .pack(anchor="w", padx=14, pady=(8, 2))
        text = tk.Text(self, height=10, width=60, bg=PANEL_COLOR,
                       fg=TEXT_COLOR, bd=0, highlightthickness=0)
        text.pack(fill="both", expand=True, padx=14, pady=4)

        for label, secs in sorted(summary.label_seconds.items(),
                                   key=lambda kv: -kv[1]):
            n = summary.label_runs.get(label, 0)
            text.insert("end",
                f"  {label:<22} {secs:7.1f}s    runs: {n}\n")

        if summary.alerts_by_severity:
            text.insert("end", "\nAlerts by severity:\n")
            for sev, n in summary.alerts_by_severity.items():
                text.insert("end", f"  {sev:<8} {n}\n")
        if summary.alerts_by_rule:
            text.insert("end", "\nAlerts by rule:\n")
            for r, n in summary.alerts_by_rule.items():
                text.insert("end", f"  {r:<28} {n}\n")
        text.configure(state="disabled")

        ttk.Button(self, text="Close", command=self.destroy,
                   style="Accent.TButton")\
            .pack(pady=(4, 14))

        self.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        self.geometry(f"+{px + 80}+{py + 60}")
