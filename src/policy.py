"""
LOA policy: maps (confidence c, context reliability r) → level (0–3).

Levels
------
L0  Direct        — user holds all four decision points
L1  Safeguarded   — user drives; device blocks unsafe force/release
L2  Co-pilot      — device pre-shapes (select = blend); user initiates & closes
L3  Device-led    — device selects grasp and sets force; user starts and may stop

Entry/exit rules
----------------
L0  : c < tau_low  (or fallback)
L1  : always active as a safety layer on top of L0
L2  : c >= tau_low  (and not L3 conditions)
L3  : c >= tau_high AND r >= rho
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


LEVEL_NAMES = {0: "L0_Direct", 1: "L1_Safeguarded", 2: "L2_Copilot", 3: "L3_DeviceLed"}


@dataclass
class WindowLog:
    window_idx:    int
    c:             float
    r:             float
    level:         int
    level_name:    str
    action_source: str   # 'user' | 'blend' | 'autonomy'
    pred_label:    int
    true_label:    int
    correct:       bool
    utility:       float


class LOAPolicy:
    """
    Four-level shared autonomy policy.

    Parameters
    ----------
    tau_low  : confidence threshold to enter L2 (set from calibration curve)
    tau_high : confidence threshold to enter L3
    rho      : context-reliability threshold to enter L3
    reward_correct : utility for a correct grasp action
    cost_wrong     : utility penalty for a wrong device-initiated action
    cost_hold      : utility cost per window the device is waiting (L0)
    """

    def __init__(
        self,
        tau_low:        float = 0.65,
        tau_high:       float = 0.85,
        rho:            float = 0.70,
        reward_correct: float = 1.0,
        cost_wrong:     float = -2.0,
        cost_hold:      float = -0.05,
    ):
        self.tau_low        = tau_low
        self.tau_high       = tau_high
        self.rho            = rho
        self.reward_correct = reward_correct
        self.cost_wrong     = cost_wrong
        self.cost_hold      = cost_hold

    # ── Level assignment ──────────────────────────────────────────────────────

    def assign_level(self, c: float, r: float = 0.0) -> int:
        """Return LOA level for a single window given confidence c and context r."""
        if c >= self.tau_high and r >= self.rho:
            return 3
        elif c >= self.tau_low:
            return 2
        else:
            return 0  # L1 safety layer is always implicitly active

    # ── Simulation ────────────────────────────────────────────────────────────

    def simulate(
        self,
        c_seq:       np.ndarray,
        pred_labels: np.ndarray,
        true_labels: np.ndarray,
        r_seq:       Optional[np.ndarray] = None,
    ) -> List[WindowLog]:
        """
        Run the policy over a test sequence and return a per-window log.

        For simulation purposes:
          L0  → user is assumed correct (oracle user model; conservative baseline)
          L2  → outcome = decoder correctness (device pre-shapes, may err)
          L3  → outcome = decoder correctness (device selects fully)

        Parameters
        ----------
        c_seq       : (n_windows,) confidence scores
        pred_labels : (n_windows,) decoder predictions
        true_labels : (n_windows,) ground-truth labels
        r_seq       : (n_windows,) context reliability; if None, defaults to 0.0 → no L3

        Returns
        -------
        log : list of WindowLog dataclasses, one per window
        """
        n = len(c_seq)
        if r_seq is None:
            r_seq = np.zeros(n)

        log = []
        for i in range(n):
            c, r = float(c_seq[i]), float(r_seq[i])
            level = self.assign_level(c, r)

            if level == 0:
                action_source = "user"
                # Use decoder correctness at L0 — the user relies on their decoded
                # intent with no device assistance (oracle user is the separate baseline).
                correct       = bool(pred_labels[i] == true_labels[i])
            elif level == 2:
                action_source = "blend"
                correct       = bool(pred_labels[i] == true_labels[i])
            else:  # level == 3
                action_source = "autonomy"
                correct       = bool(pred_labels[i] == true_labels[i])

            # Utility
            if correct:
                util = self.reward_correct
            elif action_source == "user":
                util = 0.0                    # user errors not modelled
            else:
                util = self.cost_wrong

            if level == 0:
                util += self.cost_hold        # user pays workload cost at L0

            log.append(WindowLog(
                window_idx    = i,
                c             = c,
                r             = r,
                level         = level,
                level_name    = LEVEL_NAMES[level],
                action_source = action_source,
                pred_label    = int(pred_labels[i]),
                true_label    = int(true_labels[i]),
                correct       = correct,
                utility       = util,
            ))

        return log
