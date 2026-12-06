from dataclasses import dataclass
import math
import random

from navigation.heading import normalize_angle
from navigation.steering import PFLSteering, PFLSteeringConfig, WheelCommand


@dataclass
class ExploreConfig:
    """Configuration for wall/obstacle-aware exploration with MBON bias hook."""
    cruise_speed: float = 0.72             # nominal exploration throttle in [0, 1] (~0.36 m/s)
    cautious_speed: float = 0.36           # throttle when turning near obstacles
    obstacle_threshold_m: float = 0.50     # trigger obstacle/wall avoidance below this range
    critical_range_m: float = 0.22         # turn in place below this range
    turn_commit_steps: int = 8             # minimum steps to hold a turn direction (prevents chatter)
    wander_interval_steps: int = 24        # steps between correlated random-walk heading updates
    wander_sigma_rad: float = 0.35         # standard deviation of exploratory heading perturbations
    mbon_bias_gain_rad: float = 0.45       # angular bias scale (rad) applied per unit MBON signal
    max_stall_steps: int = 20              # consecutive low-motion steps before forced escape turn


class ExplorePolicy:
    """
    Bio-inspired insect exploration policy (correlated random walk + wall avoidance + MBON hook).

    Operates strictly on local range/bumper sensors, estimated compass heading,
    and an optional scalar steering bias from the Mushroom Body Output Neurons (MBON).
    """

    def __init__(
        self,
        config: ExploreConfig | None = None,
        initial_heading_rad: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.config = config or ExploreConfig()
        self._rng = random.Random(seed)
        self._steering = PFLSteering(
            PFLSteeringConfig(
                base_speed=self.config.cruise_speed,
                turn_gain=0.95,
                max_turn_diff=0.75,
                slowdown_radius_m=0.0,
                arrival_radius_m=0.0,
            )
        )

        self.target_heading_rad = normalize_angle(initial_heading_rad)
        self._turn_direction = 1.0
        self._avoid_steps_remaining = 0
        self._steps_since_wander = 0
        self._stall_steps = 0

    def reset(self, heading_rad: float = 0.0) -> None:
        self.target_heading_rad = normalize_angle(heading_rad)
        self._turn_direction = 1.0
        self._avoid_steps_remaining = 0
        self._steps_since_wander = 0
        self._stall_steps = 0

    def step(
        self,
        current_heading_rad: float,
        range_m: float,
        bumper: bool = False,
        mbon_bias: float = 0.0,
        measured_speed_m_s: float | None = None,
    ) -> WheelCommand:
        """
        Compute exploration WheelCommand in [-1.0, 1.0].

        Args:
            current_heading_rad: Estimated compass heading (e.g., EPG decoded) in radians.
            range_m: Forward obstacle/wall distance in meters.
            bumper: True if front contact bumper is triggered.
            mbon_bias: Scalar steering bias from P2's MBON readout in [-1, 1]
                       (positive biases left/CCW, negative biases right/CW).
            measured_speed_m_s: Optional odometry speed used to detect and break stalls.
        """
        cfg = self.config
        clamped_mbon = max(-1.0, min(1.0, mbon_bias))

        # Track physical progress to guarantee zero stalls in corners/traps
        if measured_speed_m_s is not None:
            if measured_speed_m_s < 0.02 and self._avoid_steps_remaining == 0:
                self._stall_steps += 1
            else:
                self._stall_steps = 0

        obstacle_detected = bumper or (range_m < cfg.obstacle_threshold_m)
        stall_triggered = self._stall_steps >= cfg.max_stall_steps

        # 1. Initiate or refresh committed wall/obstacle avoidance turn
        if obstacle_detected or stall_triggered:
            if self._avoid_steps_remaining <= 0:
                if abs(clamped_mbon) > 0.25:
                    self._turn_direction = math.copysign(1.0, clamped_mbon)
                else:
                    self._turn_direction = -self._turn_direction

            self._avoid_steps_remaining = cfg.turn_commit_steps
            self._stall_steps = 0
            turn_delta = self._turn_direction * self._rng.uniform(
                math.radians(85.0), math.radians(145.0)
            )
            self.target_heading_rad = normalize_angle(current_heading_rad + turn_delta)

        # 2. Active committed avoidance maneuver
        if self._avoid_steps_remaining > 0:
            self._avoid_steps_remaining -= 1
            if bumper or range_m < cfg.critical_range_m:
                diff = self._turn_direction * 0.55
                return WheelCommand(left=-diff, right=diff, arrived=False)

            return self._steering.compute(
                desired_heading_rad=self.target_heading_rad,
                current_heading_rad=current_heading_rad,
                speed_scale=cfg.cautious_speed / max(cfg.cruise_speed, 1e-6),
            )

        # 3. Correlated random walk + continuous MBON valence steering bias
        self._steps_since_wander += 1
        if self._steps_since_wander >= cfg.wander_interval_steps:
            self._steps_since_wander = 0
            wander_delta = self._rng.gauss(0.0, cfg.wander_sigma_rad)
            self.target_heading_rad = normalize_angle(
                current_heading_rad + wander_delta
            )

        biased_heading = normalize_angle(
            self.target_heading_rad + clamped_mbon * cfg.mbon_bias_gain_rad
        )

        return self._steering.compute(
            desired_heading_rad=biased_heading,
            current_heading_rad=current_heading_rad,
            speed_scale=1.0,
        )