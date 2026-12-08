"""Stretch Task 2.9: Compact MiniFly / MaleCNS-inspired DNp01 escape reflex subgraph.

Models a reduced descending-neuron (DN) looming-escape circuit that plugs
directly into the Task 2.4 `ReflexAdvisory` slot:
  - Lobula columnar inputs: LPLC2 (bilateral radial expansion) + LC4 (loom speed
    and dark-edge contrast asymmetry).
  - Giant Fiber (DNp01): leaky integrator summing LPLC2 + LC4 excitation minus
    common-mode yaw inhibition to trigger fast braking/escape.
  - Turning DNs (DNa02_L / DNa02_R): bias escape turn away from stronger threat.
  - Explicit `dnp01_ablated` switch for Experiment E6 ablation evaluation.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from perception.flow import FlowEstimate
from perception.looming import ReflexAdvisory
from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class ConnectomeReflexConfig:
    """Synaptic weights and leaky-integrator thresholds for the DN subgraph."""

    w_lplc2_to_dnp01: float = 1.00
    w_lc4_to_dnp01: float = 0.45
    w_yaw_inhib_dnp01: float = 0.75
    dnp01_leak: float = 0.45          # leaky membrane retention in [0, 1)
    dnp01_fire_threshold: float = 0.95
    dnp01_release_threshold: float = 0.45
    v_cap: float = 2.0                # saturating membrane ceiling (prevents spike ringing)
    min_consecutive_hits: int = 2     # consecutive supra-threshold frames to fire DNp01
    reverse_cmd: float = -0.40
    turn_magnitude: float = 0.90
    dnp01_ablated: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.dnp01_leak < 1.0:
            raise ValueError("dnp01_leak must be in [0.0, 1.0)")
        if self.dnp01_release_threshold > self.dnp01_fire_threshold:
            raise ValueError("dnp01_release_threshold must be <= dnp01_fire_threshold")
        if self.v_cap <= 0.0 or self.min_consecutive_hits < 1:
            raise ValueError("v_cap must be > 0 and min_consecutive_hits >= 1")
        if self.reverse_cmd > 0.0 or not 0.0 <= self.turn_magnitude <= 1.0:
            raise ValueError("Invalid reverse_cmd or turn_magnitude bounds")


@dataclass(frozen=True)
class ConnectomeReflexState:
    """Internal neuron activities for telemetry and E6 ablation diagnostics."""

    lplc2_drive: float
    lc4_drive: float
    v_dnp01: float
    dna02_asym: float
    dnp01_active: bool
    dnp01_ablated: bool


class ConnectomeReflex:
    """Compact DNp01 escape-reflex subgraph compatible with the Task 2.4 reflex slot."""

    def __init__(self, config: Optional[ConnectomeReflexConfig] = None) -> None:
        self.config = config or ConnectomeReflexConfig()
        self.dnp01_ablated = self.config.dnp01_ablated
        self._v_dnp01 = 0.0
        self._dnp01_active = False
        self._consec_hits = 0
        self.last_state = ConnectomeReflexState(
            lplc2_drive=0.0,
            lc4_drive=0.0,
            v_dnp01=0.0,
            dna02_asym=0.0,
            dnp01_active=False,
            dnp01_ablated=self.dnp01_ablated,
        )

    def set_ablated(self, ablated: bool) -> None:
        """Toggle DNp01 lesion state (True = DNp01 silenced, False = intact)."""
        self.dnp01_ablated = bool(ablated)
        if self.dnp01_ablated:
            self._dnp01_active = False
            self._v_dnp01 = 0.0
            self._consec_hits = 0

    def reset(self) -> None:
        """Reset leaky DNp01 membrane state."""
        self._v_dnp01 = 0.0
        self._dnp01_active = False
        self._consec_hits = 0

    def step(
        self,
        flow: Optional[FlowEstimate],
        ommatidia: Optional[OmmatidiaFrame] = None,
    ) -> ReflexAdvisory:
        """Advance the DN subgraph by one tick and emit a governor `ReflexAdvisory`."""
        if flow is None or not flow.valid:
            self._v_dnp01 *= self.config.dnp01_leak
            if self._v_dnp01 < self.config.dnp01_release_threshold:
                self._dnp01_active = False
            self.last_state = ConnectomeReflexState(
                lplc2_drive=0.0,
                lc4_drive=0.0,
                v_dnp01=self._v_dnp01,
                dna02_asym=0.0,
                dnp01_active=self._dnp01_active and not self.dnp01_ablated,
                dnp01_ablated=self.dnp01_ablated,
            )
            return ReflexAdvisory(
                triggered=False,
                reverse_cmd=0.0,
                turn_cmd=0.0,
                confidence=0.0,
                lesioned=self.dnp01_ablated,
            )

        u = flow.u
        v = flow.v
        rows, cols = u.shape
        rmid = rows // 2
        cmid = cols // 2

        # 1. LPLC2 population: bilateral radial outward flow (yaw-rejected).
        mean_u_left = float(np.mean(u[:, :cmid]))
        mean_u_right = float(np.mean(u[:, cmid:]))
        left_out = max(0.0, -mean_u_left)
        right_out = max(0.0, mean_u_right)
        top_out = max(0.0, -float(np.mean(v[:rmid, :])))
        bot_out = max(0.0, float(np.mean(v[rmid:, :])))
        lplc2_drive = 2.0 * min(left_out, right_out) + 0.25 * 2.0 * min(top_out, bot_out)

        # 2. LC4 population: high-contrast dark looming edge expansion speed.
        lc4_left = left_out
        lc4_right = right_out
        if ommatidia is not None:
            # Dark occluding walls produce negative z-scored activations in ommatidia.
            dark_left = max(0.0, -float(np.mean(ommatidia.left_hemifield)))
            dark_right = max(0.0, -float(np.mean(ommatidia.right_hemifield)))
            lc4_left *= 1.0 + 0.5 * dark_left
            lc4_right *= 1.0 + 0.5 * dark_right
        lc4_drive = 2.0 * min(lc4_left, lc4_right)

        # 3. Giant Fiber (DNp01) leaky integration with common-mode yaw inhibition.
        yaw_inhib = self.config.w_yaw_inhib_dnp01 * abs(0.5 * (mean_u_left + mean_u_right))
        syn_input = max(
            0.0,
            self.config.w_lplc2_to_dnp01 * lplc2_drive
            + self.config.w_lc4_to_dnp01 * lc4_drive
            - yaw_inhib,
        )

        # DNa02 directional steering asymmetry (positive -> threat stronger on right -> turn left).
        dna02_asym = lc4_right - lc4_left

        if self.dnp01_ablated:
            self._v_dnp01 = 0.0
            self._dnp01_active = False
            self._consec_hits = 0
            self.last_state = ConnectomeReflexState(
                lplc2_drive=lplc2_drive,
                lc4_drive=lc4_drive,
                v_dnp01=0.0,
                dna02_asym=dna02_asym,
                dnp01_active=False,
                dnp01_ablated=True,
            )
            return ReflexAdvisory(
                triggered=False,
                reverse_cmd=0.0,
                turn_cmd=0.0,
                confidence=0.0,
                lesioned=True,
            )

        # Saturating synaptic integration prevents single-frame alias spikes from ringing.
        bounded_drive = min(self.config.v_cap, syn_input)
        self._v_dnp01 = min(
            self.config.v_cap,
            self.config.dnp01_leak * self._v_dnp01 + (1.0 - self.config.dnp01_leak) * bounded_drive,
        )
        if self._dnp01_active:
            if self._v_dnp01 < self.config.dnp01_release_threshold:
                self._dnp01_active = False
                self._consec_hits = 0
        else:
            if self._v_dnp01 >= self.config.dnp01_fire_threshold:
                self._consec_hits += 1
                if self._consec_hits >= self.config.min_consecutive_hits:
                    self._dnp01_active = True
            else:
                self._consec_hits = 0

        self.last_state = ConnectomeReflexState(
            lplc2_drive=lplc2_drive,
            lc4_drive=lc4_drive,
            v_dnp01=self._v_dnp01,
            dna02_asym=dna02_asym,
            dnp01_active=self._dnp01_active,
            dnp01_ablated=False,
        )

        if not self._dnp01_active:
            return ReflexAdvisory(
                triggered=False,
                reverse_cmd=0.0,
                turn_cmd=0.0,
                confidence=0.0,
                lesioned=False,
            )

        turn_sign = 1.0 if dna02_asym >= 0.0 else -1.0
        conf = float(
            np.clip(self._v_dnp01 / (2.0 * self.config.dnp01_fire_threshold), 0.0, 1.0)
        )
        return ReflexAdvisory(
            triggered=True,
            reverse_cmd=self.config.reverse_cmd,
            turn_cmd=turn_sign * self.config.turn_magnitude,
            confidence=conf,
            lesioned=False,
        )
