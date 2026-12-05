"""Layer D dopamine-gated three-factor plasticity module (Task 2.7).

Implements Drosophila Mushroom Body dopaminergic reinforcement:
  - PAM (reward) triggered on food cue discovery or successful home arrival.
  - PPL1 (punishment) triggered on bumper contact or stall detection.
  - Three-factor update rule: eligibility trace x dopamine modulates KC -> MBON
    weights only when `mbon.learning_enabled` is True, while emitting identical
    `MBStepLog` records for both learning and frozen-weight control runs.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from learning.kenyon import KenyonState
from learning.mbon import MBExploreBias, MBONReadout


@dataclass(frozen=True)
class DopamineConfig:
    """Parameters for eligibility traces and PAM/PPL1 three-factor plasticity."""

    n_kcs: int = 2000
    trace_decay: float = 0.85    # per-step decay factor in [0, 1)
    learning_rate: float = 0.15  # synaptic update step size
    pam_reward: float = 1.0      # PAM magnitude on food/arrival
    ppl1_punishment: float = 1.0 # PPL1 magnitude on bump/stall
    trace_clip: float = 2.0      # caps trace accumulation during stationary stalls

    def __post_init__(self) -> None:
        if self.n_kcs < 1:
            raise ValueError("n_kcs must be >= 1")
        if not 0.0 <= self.trace_decay < 1.0:
            raise ValueError("trace_decay must be in [0.0, 1.0)")
        if self.learning_rate < 0.0 or self.trace_clip <= 0.0:
            raise ValueError("learning_rate must be >= 0 and trace_clip > 0")


@dataclass(frozen=True)
class DopamineSignal:
    """Instantaneous reward (PAM) and punishment (PPL1) neuromodulatory levels."""

    pam: float
    ppl1: float


@dataclass(frozen=True)
class MBStepLog:
    """Uniform per-step log emitted identically for learning and frozen runs."""

    t_ms: int
    kc_active_count: int
    pam: float
    ppl1: float
    approach_score: float
    avoid_score: float
    net_valence: float
    turn_bias: float
    weight_delta_l2: float
    learning_enabled: bool


class DopamineModulator:
    """Three-factor (KC eligibility trace x PAM/PPL1) synaptic plasticity engine."""

    def __init__(self, config: Optional[DopamineConfig] = None) -> None:
        self.config = config or DopamineConfig()
        self.eligibility_trace = np.zeros(self.config.n_kcs, dtype=np.float64)

    def reset_trace(self) -> None:
        """Clear eligibility trace (e.g., at cycle boundaries while keeping weights)."""
        self.eligibility_trace.fill(0.0)

    def compute_dopamine(
        self,
        *,
        food_found: bool = False,
        arrived_home: bool = False,
        bumper: bool = False,
        stalled: bool = False,
    ) -> DopamineSignal:
        """Convert mission/sensor events into PAM reward and PPL1 punishment."""
        pam = self.config.pam_reward if (food_found or arrived_home) else 0.0
        ppl1 = self.config.ppl1_punishment if (bumper or stalled) else 0.0
        return DopamineSignal(pam=pam, ppl1=ppl1)

    def step(
        self,
        kc_state: KenyonState,
        mbon: MBONReadout,
        bias: MBExploreBias,
        *,
        food_found: bool = False,
        arrived_home: bool = False,
        bumper: bool = False,
        stalled: bool = False,
        t_ms: int = 0,
    ) -> MBStepLog:
        """Update eligibility trace, apply 3-factor rule if enabled, and return log."""
        if kc_state.activity.shape[0] != self.config.n_kcs:
            raise ValueError(
                f"KC vector length {kc_state.activity.shape[0]} != config.n_kcs {self.config.n_kcs}"
            )

        # Factor 1 & 2: decay eligibility trace and accumulate current KC activity.
        np.multiply(
            self.eligibility_trace,
            self.config.trace_decay,
            out=self.eligibility_trace,
        )
        if kc_state.has_input:
            np.add(
                self.eligibility_trace,
                kc_state.activity,
                out=self.eligibility_trace,
            )
            np.clip(
                self.eligibility_trace,
                0.0,
                self.config.trace_clip,
                out=self.eligibility_trace,
            )

        # Factor 3: neuromodulatory dopamine signal (PAM / PPL1).
        da = self.compute_dopamine(
            food_found=food_found,
            arrived_home=arrived_home,
            bumper=bumper,
            stalled=stalled,
        )

        if mbon.learning_enabled and (da.pam > 0.0 or da.ppl1 > 0.0):
            lr = self.config.learning_rate
            if da.pam > 0.0:
                # Reward depresses avoidance MBON and modestly potentiates approach.
                mbon.weights_avoid -= lr * da.pam * self.eligibility_trace
                mbon.weights_approach += 0.5 * lr * da.pam * self.eligibility_trace
            if da.ppl1 > 0.0:
                # Punishment depresses approach MBON and strengthens avoidance.
                mbon.weights_approach -= lr * da.ppl1 * self.eligibility_trace
                mbon.weights_avoid += 0.5 * lr * da.ppl1 * self.eligibility_trace

            np.clip(
                mbon.weights_approach,
                mbon.config.w_min,
                mbon.config.w_max,
                out=mbon.weights_approach,
            )
            np.clip(
                mbon.weights_avoid,
                mbon.config.w_min,
                mbon.config.w_max,
                out=mbon.weights_avoid,
            )

        stats = mbon.weight_stats()
        return MBStepLog(
            t_ms=t_ms,
            kc_active_count=kc_state.active_count,
            pam=da.pam,
            ppl1=da.ppl1,
            approach_score=bias.approach_score,
            avoid_score=bias.avoid_score,
            net_valence=bias.net_valence,
            turn_bias=bias.turn_bias,
            weight_delta_l2=stats["weight_delta_l2"],
            learning_enabled=mbon.learning_enabled,
        )
