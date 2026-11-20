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
L2  : c >= tau_low AND r >= rho  (and not L3 conditions)      [r gate matches Table I; set r_gate_l2=False
      to recover the earlier c-only L2 rule]
L3  : c >= tau_high AND r >= rho

L2 cost model
-------------
At L2 the device only pre-shapes and the user must confirm and close, so a wrong pre-shape can be caught.
With probability l2_catch the user notices and overrides (outcome = what the user would have done,
plus cost_override); with probability 1 - l2_catch the wrong pre-shape goes through and costs cost_wrong.
The expected value is used (no extra random draws), so runs stay paired and deterministic.
l2_catch=0 recovers the earlier model in which a wrong L2 action always costs cost_wrong.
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
    r_gate_l2      : require r >= rho for L2 as well as L3 (Table I). False = old c-only L2 rule.
    l2_catch       : probability (0-1) that the user catches and overrides a wrong L2 pre-shape.
                     ASSUMPTION, not measured: state it in the paper and sweep it.
    cost_override  : utility cost of an override (interrupting and redoing the action); negative.
    """

    def __init__(
        self,
        tau_low:        float = 0.65,
        tau_high:       float = 0.85,
        rho:            float = 0.70,
        reward_correct: float = 1.0,
        cost_wrong:     float = -2.0,
        cost_hold:      float = -0.05,
        cost_user_wrong: float = -1.0,
        r_gate_l2:      bool  = True,
        l2_catch:       float = 0.5,
        cost_override:  float = -0.05,
    ):
        if not 0.0 <= l2_catch <= 1.0:
            raise ValueError("l2_catch must be in [0, 1]")
        self.tau_low        = tau_low
        self.tau_high       = tau_high
        self.rho            = rho
        self.reward_correct = reward_correct
        self.cost_wrong     = cost_wrong
        self.cost_hold      = cost_hold
        self.cost_user_wrong = cost_user_wrong
        self.r_gate_l2      = r_gate_l2
        self.l2_catch       = l2_catch
        self.cost_override  = cost_override

    # ── Level assignment ──────────────────────────────────────────────────────

    def assign_level(self, c: float, r: float = 0.0) -> int:
        """Return LOA level for a single window given confidence c and context r."""
        r_ok = r >= self.rho
        if c >= self.tau_high and r_ok:
            return 3
        if c >= self.tau_low and (r_ok or not self.r_gate_l2):
            return 2
        return 0  # L1 safety layer is always implicitly active

    # ── Simulation ────────────────────────────────────────────────────────────

    def simulate(
        self,
        c_seq:       np.ndarray,
        pred_labels: np.ndarray,
        true_labels: np.ndarray,
        r_seq:       Optional[np.ndarray] = None,
        user_correct: Optional[np.ndarray] = None,
    ) -> List[WindowLog]:
        """
        Run the policy over a test sequence and return a per-window log.

        For simulation purposes:
          L0  → user is correct unless user_correct[i] is False (user_correct=None -> oracle user)
          L2  → decoder right: correct. Decoder wrong: user catches it with prob l2_catch (then the user's
                own outcome applies, plus cost_override), otherwise the error costs cost_wrong.
                `correct` in the log is decoder correctness; `utility` carries the expected value.
          L3  → outcome = decoder correctness (device selects fully)

        Parameters
        ----------
        c_seq       : (n_windows,) confidence scores
        pred_labels : (n_windows,) decoder predictions
        true_labels : (n_windows,) ground-truth labels
        r_seq       : (n_windows,) context reliability; if None, defaults to 0.0 → no L3, and with
                      r_gate_l2=True also no L2 (every window is L0)
        user_correct: (n_windows,) bool, whether an unassisted user would be right in that window.
                      None = oracle user (always right). A wrong user action costs cost_user_wrong.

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
                correct       = True if user_correct is None else bool(user_correct[i])
                util = self.reward_correct if correct else self.cost_user_wrong
                util += self.cost_hold        # user pays workload cost at L0
            else:
                action_source = "blend" if level == 2 else "autonomy"
                correct       = bool(pred_labels[i] == true_labels[i])
                if correct:
                    util = self.reward_correct
                elif level == 2:
                    user_ok = True if user_correct is None else bool(user_correct[i])
                    user_util = self.reward_correct if user_ok else self.cost_user_wrong
                    util = (self.l2_catch * (user_util + self.cost_override)
                            + (1.0 - self.l2_catch) * self.cost_wrong)
                else:
                    util = self.cost_wrong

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
