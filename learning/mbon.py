"""Layer D Mushroom Body Output Neuron (MBON) readout & explore hook (Task 2.7).

Reads out opponent approach/avoidance valence from sparse Kenyon Cell activity
and evaluates slight left/right horizontal view probes to produce a bounded
`turn_bias` for P1's Task 1.5 `explore.py` MBON hook. Supports a frozen-weight
control (`learning_enabled=False`) for paired Experiment E4 evaluations.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from learning.kenyon import KenyonCellLayer, KenyonState
from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class MBONConfig:
    """Configuration for KC -> MBON readout weights and steering probes."""

    n_kcs: int = 2000
    w_init: float = 1.0
    w_min: float = 0.05
    w_max: float = 2.0
    probe_shift_cols: int = 2    # horizontal column shift for left/right steering probe
    turn_gain: float = 2.0       # scales valence asymmetry into [-1, 1] turn_bias
    learning_enabled: bool = True

    def __post_init__(self) -> None:
        if self.n_kcs < 1:
            raise ValueError("n_kcs must be >= 1")
        if not (0.0 <= self.w_min <= self.w_init <= self.w_max):
            raise ValueError("Require 0.0 <= w_min <= w_init <= w_max")
        if self.probe_shift_cols < 1:
            raise ValueError("probe_shift_cols must be >= 1")


@dataclass(frozen=True)
class MBExploreBias:
    """Steering and valence output sent to P1's explore.py MBON bias hook."""

    turn_bias: float          # [-1, 1] positive = turn left (CCW), negative = turn right (CW)
    approach_score: float     # weighted sum on approach MBON
    avoid_score: float        # weighted sum on avoidance MBON
    net_valence: float        # approach_score - avoid_score
    confidence: float         # [0, 1] magnitude of learned asymmetry
    learning_enabled: bool


def _shift_grid_zero_pad(grid: np.ndarray, shift_cols: int) -> np.ndarray:
    """Horizontally shift an ommatidia grid without wrapping across 60-deg FOV edges."""
    out = np.zeros_like(grid, dtype=np.float64)
    if shift_cols > 0:
        out[:, shift_cols:] = grid[:, :-shift_cols]
    elif shift_cols < 0:
        s = -shift_cols
        out[:, :-s] = grid[:, s:]
    else:
        out[:] = grid
    return out


class MBONReadout:
    """Opponent KC -> MBON readout layer with frozen-weight control toggle."""

    def __init__(self, config: Optional[MBONConfig] = None) -> None:
        self.config = config or MBONConfig()
        self.learning_enabled = self.config.learning_enabled
        self.weights_approach = np.full(
            self.config.n_kcs, self.config.w_init, dtype=np.float64
        )
        self.weights_avoid = np.full(
            self.config.n_kcs, self.config.w_init, dtype=np.float64
        )

    def reset_weights(self) -> None:
        """Restore all KC -> MBON weights to uniform baseline `w_init`."""
        self.weights_approach.fill(self.config.w_init)
        self.weights_avoid.fill(self.config.w_init)

    def set_learning_enabled(self, enabled: bool) -> None:
        """Toggle synaptic plasticity (False = frozen-weight experimental control)."""
        self.learning_enabled = bool(enabled)

    def valence(self, kc_state: KenyonState) -> tuple[float, float, float]:
        """Return `(approach_score, avoid_score, net_valence)` for a KC vector."""
        if not kc_state.has_input:
            return 0.0, 0.0, 0.0
        approach = float(np.dot(kc_state.activity, self.weights_approach))
        avoid = float(np.dot(kc_state.activity, self.weights_avoid))
        return approach, avoid, approach - avoid

    def evaluate(
        self,
        ommatidia: Optional[OmmatidiaFrame],
        kenyon: KenyonCellLayer,
    ) -> tuple[MBExploreBias, KenyonState]:
        """Compute MBON valence and left/right explore steering bias for one frame."""
        kc_center = kenyon.encode(ommatidia)
        if ommatidia is None or not kc_center.has_input:
            return (
                MBExploreBias(
                    turn_bias=0.0,
                    approach_score=0.0,
                    avoid_score=0.0,
                    net_valence=0.0,
                    confidence=0.0,
                    learning_enabled=self.learning_enabled,
                ),
                kc_center,
            )

        approach, avoid, net_val = self.valence(kc_center)

        # Probe slight left-turn (+shift_cols moves features right) vs right-turn views.
        # Higher valence on left-turn probe yields positive turn_bias (steer left);
        # higher valence on right-turn probe yields negative turn_bias (steer right).
        shift = min(self.config.probe_shift_cols, ommatidia.grid.shape[1] // 2)
        left_probe_grid = _shift_grid_zero_pad(ommatidia.grid, +shift)
        right_probe_grid = _shift_grid_zero_pad(ommatidia.grid, -shift)

        _, _, val_left = self.valence(kenyon.encode_vector(left_probe_grid.reshape(-1)))
        _, _, val_right = self.valence(kenyon.encode_vector(right_probe_grid.reshape(-1)))

        asym = val_left - val_right
        turn_bias = float(np.clip(self.config.turn_gain * asym, -1.0, 1.0))
        confidence = float(np.clip(abs(asym) * self.config.turn_gain, 0.0, 1.0))

        return (
            MBExploreBias(
                turn_bias=turn_bias,
                approach_score=approach,
                avoid_score=avoid,
                net_valence=net_val,
                confidence=confidence,
                learning_enabled=self.learning_enabled,
            ),
            kc_center,
        )

    def weight_stats(self) -> dict[str, float]:
        """Return summary statistics of KC -> MBON weights for Experiment E4 logs."""
        w0 = self.config.w_init
        delta_app = self.weights_approach - w0
        delta_avd = self.weights_avoid - w0
        delta_l2 = float(
            np.sqrt(np.sum(delta_app * delta_app) + np.sum(delta_avd * delta_avd))
        )
        modified = (np.abs(delta_app) > 1e-9) | (np.abs(delta_avd) > 1e-9)

        return {
            "approach_l2": float(np.linalg.norm(self.weights_approach)),
            "avoid_l2": float(np.linalg.norm(self.weights_avoid)),
            "approach_mean": float(np.mean(self.weights_approach)),
            "avoid_mean": float(np.mean(self.weights_avoid)),
            "weight_delta_l2": delta_l2,
            "modified_fraction": float(np.mean(modified)),
        }
