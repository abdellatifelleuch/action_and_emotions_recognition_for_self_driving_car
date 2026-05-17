"""
fusion.py
=========
The fusion engine takes the LSTM's predicted action together with the
PhoneDetectorThread's snapshot and decides on the FINAL label that the rest
of the system (event stack, alert engine, UI) will see.

Core rule (driver-monitoring):

    if predicted_action ∈ NOT_FOCUSED_LABELS  AND  phone_visible
    →  final_label = "using_phone"

This is what the user asked for: a synthesised "using_phone" label that
appears whenever the human signal "this person is not paying attention"
is corroborated by visual evidence "there's a phone in the frame".

The class is intentionally small and stateless — fusion is a pure function
of (action_pred, phone_state).  It's wrapped in a class only so we can swap
in alternative fusion policies (vote-based, weighted, etc.) without
touching the rest of the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config import (
    NOT_FOCUSED_LABELS,
    SYNTH_PHONE_LABEL,
    FUSION_PHONE_BOOST,
    PHONE_PRESENCE_TTL_SEC,
)
from object_detector import PhoneState


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class FusedPrediction:
    """Final label the rest of the system uses."""
    label:           str
    confidence:      float
    base_label:      str           # what the LSTM said before fusion
    base_confidence: float
    phone_present:   bool
    phone_score:     float
    was_synthesized: bool          # True iff fusion changed the label
    reason:          str           # human-readable provenance


# ─────────────────────────────────────────────────────────────────────────────
# Fusion engine
# ─────────────────────────────────────────────────────────────────────────────
class FusionEngine:
    """
    Default fusion policy.  Takes a base (label, confidence) and a phone
    state, returns a `FusedPrediction`.

    Rules, evaluated top-down:
        1. If no base prediction, pass through.
        2. If base label ∈ NOT_FOCUSED_LABELS AND phone_present →
           synthesise SYNTH_PHONE_LABEL with conf = min(1.0, base+boost).
        3. Otherwise pass through unchanged.
    """

    def __init__(
        self,
        not_focused_labels: tuple[str, ...] = NOT_FOCUSED_LABELS,
        synth_label:        str             = SYNTH_PHONE_LABEL,
        phone_boost:        float           = FUSION_PHONE_BOOST,
        ttl_sec:            float           = PHONE_PRESENCE_TTL_SEC,
    ) -> None:
        self._not_focused = tuple(s.lower() for s in not_focused_labels)
        self._synth_label = synth_label
        self._phone_boost = float(phone_boost)
        self._ttl_sec     = float(ttl_sec)

    def fuse(
        self,
        base_label:      Optional[str],
        base_confidence: float,
        phone_state:     PhoneState,
    ) -> FusedPrediction:
        # Empty / buffering
        if not base_label:
            return FusedPrediction(
                label=             "",
                confidence=        0.0,
                base_label=        "",
                base_confidence=   float(base_confidence),
                phone_present=     bool(phone_state.is_present(self._ttl_sec)),
                phone_score=       float(phone_state.confidence),
                was_synthesized=   False,
                reason=            "no base prediction yet",
            )

        normalized = base_label.strip().lower()
        phone_now  = phone_state.is_present(self._ttl_sec)

        # Rule 2: distracted + phone -> using_phone
        if phone_now and normalized in self._not_focused:
            synth_conf = min(1.0, base_confidence + self._phone_boost)
            return FusedPrediction(
                label=           self._synth_label,
                confidence=      float(synth_conf),
                base_label=      base_label,
                base_confidence= float(base_confidence),
                phone_present=   True,
                phone_score=     float(phone_state.confidence),
                was_synthesized= True,
                reason=          (f"action='{base_label}' "
                                  f"+ phone visible "
                                  f"({phone_state.confidence*100:.0f}%) "
                                  f"→ {self._synth_label}"),
            )

        # Rule 3: pass through
        return FusedPrediction(
            label=           base_label,
            confidence=      float(base_confidence),
            base_label=      base_label,
            base_confidence= float(base_confidence),
            phone_present=   bool(phone_now),
            phone_score=     float(phone_state.confidence),
            was_synthesized= False,
            reason=          "passthrough",
        )

    # Convenience for label-list awareness
    @property
    def synth_label(self) -> str:
        return self._synth_label

    @property
    def not_focused_labels(self) -> tuple[str, ...]:
        return self._not_focused
