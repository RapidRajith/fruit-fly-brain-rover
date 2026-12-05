"""Layer A (Fly Eye) looming detector (LPLC2-style) and lesionable reflex API.

Tasks 2.3 & 2.4:
  - LoomingDetector computes bilateral radial expansion across left/right
    hemifields (plus optional vertical expansion) while rejecting pure yaw
    rotation, gated by dual-threshold hysteresis.
  - LoomingReflex converts LoomingState into an advisory reverse/turn request
    for P3's non-neural safety governor, with an explicit lesion switch for
    Experiment E3 ablations.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from perception.flow import FlowEstimate
from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class LoomingConfig:
    """Parameters for LPLC2-style expansion detection with hysteresis."""

    trigger_threshold: float = 1.2     # expansion score (cells/s) to enter looming state
    release_threshold: float = 0.6     # lower threshold to exit looming state (hysteresis)
    min_consecutive_frames: int = 2    # consecutive above-trigger frames before firing
    rotation_suppression: float = 0.35 # penalizes residual common-mode yaw rotation
    vertical_weight: float = 0.25      # contribution of vertical radial expansion

    def __post_init__(self) -> None:
        if self.release_threshold > self.trigger_threshold:
            raise ValueError("release_threshold must be <= trigger_threshold for hysteresis")
        if self.min_consecutive_frames < 1:
            raise ValueError("min_consecutive_frames must be >= 1")


@dataclass(frozen=True)
class LoomingState:
    """Instantaneous looming expansion measurement and latched hysteresis state."""

    score: float
    left_expansion: float
    right_expansion: float
    detected: bool


@dataclass(frozen=True)
class ReflexAdvisory:
    """Advisory avoidance request passed from P2's reflex module to P3's governor."""

    triggered: bool
    reverse_cmd: float  # negative forward command in [-1, 0] when reversing
    turn_cmd: float     # [-1, 1] positive = turn left (CCW), negative = turn right (CW)
    confidence: float   # normalized [0, 1] confidence from expansion score
    lesioned: bool      # True when reflex is disabled via the lesion switch


class LoomingDetector:
    """LPLC2-inspired radial expansion detector with rotation rejection & hysteresis."""

    def __init__(self, config: Optional[LoomingConfig] = None) -> None:
        self.config = config or LoomingConfig()
        self._detected = False
        self._consec_hits = 0

    def reset(self) -> None:
        """Reset hysteresis latch and hit counter."""
        self._detected = False
        self._consec_hits = 0

    def update(
        self,
        flow: Optional[FlowEstimate],
        ommatidia: Optional[OmmatidiaFrame] = None,  # reserved for luminance/dark-edge checks
    ) -> LoomingState:
        """Evaluate looming expansion from the current optic-flow estimate."""
        del ommatidia  # currently pure flow-divergence; kept in signature for E3/extensions
        if flow is None or not flow.valid:
            # Do not falsely trigger on dropped/initial frames; decay hit streak.
            self._consec_hits = 0
            return LoomingState(
                score=0.0,
                left_expansion=0.0,
                right_expansion=0.0,
                detected=self._detected,
            )

        u = flow.u
        v = flow.v
        rows, cols = u.shape
        rmid = rows // 2
        cmid = cols // 2

        # LPLC2 bilateral outward pooling: require genuine leftward motion in the
        # left hemifield AND genuine rightward motion in the right hemifield.
        # Pure yaw rotation shifts both hemifields in the same direction, so
        # min(left_out, right_out) stays ~0 without creating artificial divergence.
        mean_u_left = float(np.mean(u[:, :cmid]))
        mean_u_right = float(np.mean(u[:, cmid:]))
        left_out = max(0.0, -mean_u_left)
        right_out = max(0.0, mean_u_right)
        bilateral_h = 2.0 * min(left_out, right_out)

        # Optional vertical outward component (upper moving up, lower moving down).
        top_out = max(0.0, -float(np.mean(v[:rmid, :])))
        bot_out = max(0.0, float(np.mean(v[rmid:, :])))
        bilateral_v = 2.0 * min(top_out, bot_out)

        # Suppress residual false positives during high-rate yaw turns.
        common_u = 0.5 * (mean_u_left + mean_u_right)
        raw_score = bilateral_h + self.config.vertical_weight * bilateral_v
        score = max(0.0, raw_score - self.config.rotation_suppression * abs(common_u))

        # Dual-threshold hysteresis latch.
        if self._detected:
            if score < self.config.release_threshold:
                self._detected = False
                self._consec_hits = 0
        else:
            if score >= self.config.trigger_threshold:
                self._consec_hits += 1
                if self._consec_hits >= self.config.min_consecutive_frames:
                    self._detected = True
            else:
                self._consec_hits = 0

        # Report un-centered outward magnitudes so reflex knows which side expands more.
        raw_left_out = max(0.0, -float(np.mean(u[:, :cmid])))
        raw_right_out = max(0.0, float(np.mean(u[:, cmid:])))

        return LoomingState(
            score=score,
            left_expansion=raw_left_out,
            right_expansion=raw_right_out,
            detected=self._detected,
        )


class LoomingReflex:
    """Task 2.4 reflex module translating looming alerts to governor advisories.

    Includes an explicit `enabled` lesion switch so Experiment E3 can measure
    collision rate with the visual reflex active vs. lesioned.
    """

    def __init__(
        self,
        detector: Optional[LoomingDetector] = None,
        enabled: bool = True,
        reverse_cmd: float = -0.35,
        turn_magnitude: float = 0.85,
        default_turn_sign: float = 1.0,
    ) -> None:
        if reverse_cmd > 0.0:
            raise ValueError("reverse_cmd must be <= 0.0")
        if not 0.0 <= turn_magnitude <= 1.0:
            raise ValueError("turn_magnitude must be in [0.0, 1.0]")
        self.detector = detector or LoomingDetector()
        self.enabled = enabled
        self.reverse_cmd = reverse_cmd
        self.turn_magnitude = turn_magnitude
        self.default_turn_sign = 1.0 if default_turn_sign >= 0.0 else -1.0

    def set_enabled(self, enabled: bool) -> None:
        """Toggle the reflex lesion switch (True = intact, False = lesioned)."""
        self.enabled = bool(enabled)

    def reset(self) -> None:
        """Reset underlying looming detector state."""
        self.detector.reset()

    def step(
        self,
        flow: Optional[FlowEstimate],
        ommatidia: Optional[OmmatidiaFrame] = None,
    ) -> ReflexAdvisory:
        """Compute advisory avoidance command from optic flow (or no-op if lesioned)."""
        state = self.detector.update(flow, ommatidia)

        if not self.enabled:
            return ReflexAdvisory(
                triggered=False,
                reverse_cmd=0.0,
                turn_cmd=0.0,
                confidence=0.0,
                lesioned=True,
            )

        if not state.detected:
            return ReflexAdvisory(
                triggered=False,
                reverse_cmd=0.0,
                turn_cmd=0.0,
                confidence=0.0,
                lesioned=False,
            )

        # Turn away from whichever hemifield shows stronger expansion.
        diff = state.right_expansion - state.left_expansion
        if abs(diff) > 1e-6:
            turn_sign = 1.0 if diff > 0.0 else -1.0
        else:
            turn_sign = self.default_turn_sign

        thresh = max(self.detector.config.trigger_threshold, 1e-6)
        confidence = float(np.clip(state.score / (2.0 * thresh), 0.0, 1.0))

        return ReflexAdvisory(
            triggered=True,
            reverse_cmd=self.reverse_cmd,
            turn_cmd=turn_sign * self.turn_magnitude,
            confidence=confidence,
            lesioned=False,
        )
