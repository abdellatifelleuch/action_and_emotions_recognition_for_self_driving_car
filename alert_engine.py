"""
alert_engine.py
===============
Rule-based alerting on top of the EventStack.

A "rule" says: "Within the last `window_sec` seconds, IF every one of these
conditions held simultaneously (each condition = label + min_conf + min
cumulative duration), THEN raise an alert with this severity, name, and
message."

This is exactly the user's spec:

    "using_phone 90% AND not_focused 90% AND yawning 90% → alert the driver"

Each rule has a per-rule cooldown so it can't fire constantly.

Rules are persisted to ALERT_RULES_PATH as JSON so the user can edit them
between runs (and the in-app rules editor writes there too).

The evaluator runs in its own thread (`AlertEngineThread`) and pushes
fired `Alert` objects onto an output queue the main UI thread drains.

The "stack" the user mentioned in their message is exactly this rule
list — they can ADD rules to the stack at any time and the system will
start enforcing them immediately.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, List, Optional

from config import (
    ALERT_RULES_PATH,
    ALERT_EVAL_INTERVAL_SEC,
    ALERT_RULE_DEFAULT_COOLDOWN,
    ALERT_RULE_DEFAULT_WINDOW,
    ALERT_LOG_MAX_ENTRIES,
    ALERT_SEVERITY_INFO,
    ALERT_SEVERITY_WARN,
    ALERT_SEVERITY_DANGER,
    ALERT_SEVERITIES,
    SYNTH_PHONE_LABEL,
)
from event_stack import EventStack


# ─────────────────────────────────────────────────────────────────────────────
# Rule + alert dataclasses
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RuleCondition:
    """
    One element of a rule's AND-list.

        label             – label name to match (e.g. "yawning")
        min_confidence    – mean run confidence ≥ this (0-1)
        min_duration_sec  – cumulative seconds within the window
    """
    label:             str
    min_confidence:    float = 0.9
    min_duration_sec:  float = 3.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RuleCondition":
        return cls(
            label            = str(d.get("label", "")),
            min_confidence   = float(d.get("min_confidence", 0.9)),
            min_duration_sec = float(d.get("min_duration_sec", 3.0)),
        )


@dataclass
class AlertRule:
    """
    A complete alert definition.  All `conditions` must be true within
    `window_sec` (an AND-set).  When fired, the rule cools down for
    `cooldown_sec` before it can fire again.
    """
    name:          str
    severity:      str                = ALERT_SEVERITY_WARN
    message:       str                = ""
    conditions:    List[RuleCondition] = field(default_factory=list)
    window_sec:    float              = ALERT_RULE_DEFAULT_WINDOW
    cooldown_sec:  float              = ALERT_RULE_DEFAULT_COOLDOWN
    enabled:       bool               = True

    # runtime-only (never serialised)
    _last_fired_t: float              = field(default=0.0, repr=False)

    def to_dict(self) -> dict:
        return {
            "name":         self.name,
            "severity":     self.severity,
            "message":      self.message,
            "conditions":   [c.to_dict() for c in self.conditions],
            "window_sec":   self.window_sec,
            "cooldown_sec": self.cooldown_sec,
            "enabled":      self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AlertRule":
        sev = str(d.get("severity", ALERT_SEVERITY_WARN)).lower()
        if sev not in ALERT_SEVERITIES:
            sev = ALERT_SEVERITY_WARN
        return cls(
            name         = str(d.get("name", "(unnamed)")),
            severity     = sev,
            message      = str(d.get("message", "")),
            conditions   = [RuleCondition.from_dict(c)
                            for c in d.get("conditions", [])],
            window_sec   = float(d.get("window_sec",   ALERT_RULE_DEFAULT_WINDOW)),
            cooldown_sec = float(d.get("cooldown_sec", ALERT_RULE_DEFAULT_COOLDOWN)),
            enabled      = bool(d.get("enabled", True)),
        )


@dataclass(frozen=True)
class Alert:
    """A fired alert, as delivered to the UI."""
    rule_name:      str
    severity:       str
    message:        str
    fired_t:        float
    matched_summary: str   # human-readable "why this triggered"


# ─────────────────────────────────────────────────────────────────────────────
# Default rules — the spec from the user's prompt
# ─────────────────────────────────────────────────────────────────────────────
def default_rules() -> List[AlertRule]:
    return [
        # Most severe: phone use confirmed AND yawning -> driver is using
        # phone while drowsy.  This is the user's example combination.
        AlertRule(
            name        = "Phone + drowsy",
            severity    = ALERT_SEVERITY_DANGER,
            message     = "Driver is using phone while drowsy. EYES UP NOW.",
            conditions  = [
                RuleCondition(SYNTH_PHONE_LABEL, 0.90, 5.0),
                RuleCondition("not_focused",     0.90, 5.0),
                RuleCondition("yawning",         0.90, 3.0),
            ],
            window_sec   = 30.0,
            cooldown_sec = 12.0,
        ),
        AlertRule(
            name        = "Sustained phone use",
            severity    = ALERT_SEVERITY_DANGER,
            message     = "Phone visible for too long while distracted. PUT IT DOWN.",
            conditions  = [
                RuleCondition(SYNTH_PHONE_LABEL, 0.85, 6.0),
                RuleCondition("not_focused",     0.85, 6.0),
            ],
            window_sec   = 20.0,
            cooldown_sec = 10.0,
        ),
        AlertRule(
            name        = "Drowsiness",
            severity    = ALERT_SEVERITY_WARN,
            message     = "Yawning / drowsy signals — consider a break.",
            conditions  = [
                RuleCondition("yawning", 0.80, 3.0),
                RuleCondition("drowsy",  0.70, 4.0),
            ],
            window_sec   = 60.0,
            cooldown_sec = 30.0,
        ),
        AlertRule(
            name        = "Distracted",
            severity    = ALERT_SEVERITY_WARN,
            message     = "Driver looking away. EYES ON ROAD.",
            conditions  = [
                RuleCondition("not_focused", 0.85, 4.0),
            ],
            window_sec   = 15.0,
            cooldown_sec = 12.0,
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────────────────────────────────────
def load_rules(path: Path = ALERT_RULES_PATH) -> List[AlertRule]:
    if not path.exists():
        rules = default_rules()
        save_rules(rules, path)
        return rules
    try:
        data = json.loads(path.read_text())
        rules = [AlertRule.from_dict(d) for d in data]
        if not rules:
            rules = default_rules()
            save_rules(rules, path)
        return rules
    except Exception:
        # Corrupted file — reset to defaults but back the bad one up.
        bad = path.with_suffix(path.suffix + ".bad")
        try:
            bad.write_bytes(path.read_bytes())
        except Exception:
            pass
        rules = default_rules()
        save_rules(rules, path)
        return rules


def save_rules(rules: List[AlertRule], path: Path = ALERT_RULES_PATH) -> None:
    path.write_text(json.dumps([r.to_dict() for r in rules], indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────
class AlertEngine:
    """
    Pure-logic rule evaluator.  Stateful only in its rule list and in each
    rule's `_last_fired_t` cooldown timestamp.  Thread-safe under
    `self._lock`.
    """

    def __init__(
        self,
        stack: EventStack,
        rules: Optional[List[AlertRule]] = None,
    ) -> None:
        self._stack = stack
        self._lock  = threading.Lock()
        self._rules: List[AlertRule] = list(rules) if rules else load_rules()

    # ── rules CRUD ──────────────────────────────────────────────────
    def get_rules(self) -> List[AlertRule]:
        with self._lock:
            return list(self._rules)

    def set_rules(self, rules: List[AlertRule]) -> None:
        with self._lock:
            self._rules = list(rules)
        save_rules(self._rules)

    def add_rule(self, rule: AlertRule) -> None:
        with self._lock:
            self._rules.append(rule)
        save_rules(self._rules)

    def remove_rule(self, name: str) -> bool:
        with self._lock:
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.name != name]
            removed = len(self._rules) < before
        if removed:
            save_rules(self._rules)
        return removed

    def reset_to_defaults(self) -> None:
        rules = default_rules()
        self.set_rules(rules)

    def reset_cooldowns(self) -> None:
        """Clear every rule's _last_fired_t so the next evaluate() can fire."""
        with self._lock:
            for r in self._rules:
                r._last_fired_t = 0.0

    # ── evaluation ──────────────────────────────────────────────────
    def evaluate(self, now: Optional[float] = None) -> List[Alert]:
        """Run every enabled rule once. Returns the list of newly fired alerts."""
        if now is None:
            now = time.perf_counter()
        fired: List[Alert] = []
        with self._lock:
            rules = list(self._rules)

        for rule in rules:
            if not rule.enabled:
                continue
            # cooldown
            if (now - rule._last_fired_t) < rule.cooldown_sec:
                continue
            ok, summary = self._rule_matches(rule, now=now)
            if not ok:
                continue
            rule._last_fired_t = now
            fired.append(Alert(
                rule_name        = rule.name,
                severity         = rule.severity,
                message          = rule.message or rule.name,
                fired_t          = now,
                matched_summary  = summary,
            ))
        return fired

    def _rule_matches(self, rule: AlertRule,
                       now: float) -> tuple[bool, str]:
        if not rule.conditions:
            return False, "no conditions"
        details = []
        for cond in rule.conditions:
            secs = self._stack.seconds_above(
                cond.label, cond.min_confidence, rule.window_sec, now=now,
            )
            details.append(
                f"{cond.label}≥{cond.min_confidence*100:.0f}%: "
                f"{secs:.1f}s / need {cond.min_duration_sec:.1f}s"
            )
            if secs < cond.min_duration_sec:
                return False, " | ".join(details)
        return True, " | ".join(details)


# ─────────────────────────────────────────────────────────────────────────────
# Engine thread
# ─────────────────────────────────────────────────────────────────────────────
class AlertEngineThread(threading.Thread):
    """
    Wakes every ALERT_EVAL_INTERVAL_SEC, evaluates rules, drops fired alerts
    onto `out_queue`.

    Optionally calls `audio_callback(alert)` for severity-aware audio
    notifications (handled in audio_alerts.py).
    """

    def __init__(
        self,
        engine:         AlertEngine,
        out_queue:      "queue.Queue[Alert]",
        audio_callback: Optional[Callable[[Alert], None]] = None,
        interval_sec:   float = ALERT_EVAL_INTERVAL_SEC,
    ) -> None:
        super().__init__(daemon=True, name="AlertEngineThread")
        self._engine         = engine
        self._out_queue      = out_queue
        self._audio_callback = audio_callback
        self._interval       = float(interval_sec)
        self._stop           = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                fired = self._engine.evaluate()
                for alert in fired:
                    try:
                        self._out_queue.put_nowait(alert)
                    except queue.Full:                 # pragma: no cover
                        pass
                    if self._audio_callback is not None:
                        try:
                            self._audio_callback(alert)
                        except Exception:               # pragma: no cover
                            traceback.print_exc()
            except Exception:                           # pragma: no cover
                traceback.print_exc()
            self._stop.wait(self._interval)


# ─────────────────────────────────────────────────────────────────────────────
# Bounded alert log (for the UI's "Alert log" tab)
# ─────────────────────────────────────────────────────────────────────────────
class AlertLog:
    """Ring-buffered history of fired alerts."""
    def __init__(self, max_entries: int = ALERT_LOG_MAX_ENTRIES) -> None:
        self._max = int(max_entries)
        self._lock = threading.Lock()
        self._items: list[Alert] = []

    def append(self, alert: Alert) -> None:
        with self._lock:
            self._items.append(alert)
            if len(self._items) > self._max:
                # drop oldest in O(1) amortised — list slice is fine for ≤1k items
                drop = len(self._items) - self._max
                self._items = self._items[drop:]

    def snapshot(self) -> list[Alert]:
        with self._lock:
            return list(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
