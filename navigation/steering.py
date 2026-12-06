from dataclasses import dataclass
import math

from navigation.cx import CXOutput
from navigation.heading import normalize_angle


@dataclass
class PFLSteeringConfig:
    """Configuration for PFL3-inspired differential-drive steering."""
    base_speed: float = 0.45           # nominal cruise throttle in [0, 1] (matches 0.3-0.5 m/s target)
    min_approach_speed: float = 0.12   # minimum forward crawl throttle near home
    turn_gain: float = 0.85            # PFL3 lateral opponent gain (rad^-1)
    max_turn_diff: float = 0.75        # maximum differential wheel offset
    slowdown_radius_m: float = 0.60    # begin linear deceleration within this radius
    arrival_radius_m: float = 0.15     # stop threshold (comfortably inside 0.25 m acceptance)
    in_place_turn_threshold_rad: float = math.pi / 3.0  # >60 deg error turns mostly in place


@dataclass
class WheelCommand:
    """Normalized differential-drive command matching CommandPacket left/right [-1, 1]."""
    left: float
    right: float
    arrived: bool = False
    heading_error_rad: float = 0.0


class PFLSteering:
    """
    Bio-inspired PFL3 steering controller.

    Computes the signed angular difference between desired heading (e.g., decoded
    CPU4 home bearing) and current compass heading (decoded EPG bump), producing
    opponent left/right wheel commands in [-1, 1] with smooth deceleration near home.
    """

    def __init__(self, config: PFLSteeringConfig | None = None) -> None:
        self.config = config or PFLSteeringConfig()

    def compute(
        self,
        desired_heading_rad: float,
        current_heading_rad: float,
        distance_to_target_m: float | None = None,
        speed_scale: float = 1.0,
    ) -> WheelCommand:
        """
        Compute left/right wheel commands in [-1.0, 1.0].

        Args:
            desired_heading_rad: Target world-frame bearing in radians.
            current_heading_rad: Current estimated heading (e.g., EPG decoded) in radians.
            distance_to_target_m: Optional distance to target; triggers slowdown & stop near home.
            speed_scale: Multiplier in [0, 1] for cautious modes (e.g., exploration or detours).
        """
        cfg = self.config

        # Arrival check when distance is provided
        if distance_to_target_m is not None and distance_to_target_m <= cfg.arrival_radius_m:
            return WheelCommand(left=0.0, right=0.0, arrived=True, heading_error_rad=0.0)

        # Signed heading error in [-pi, pi): positive = target is to the left (CCW)
        heading_error = normalize_angle(desired_heading_rad - current_heading_rad)

        # PFL3 opponent lateral steering signal:
        # Positive heading_error (turn left/CCW) -> right wheel faster than left wheel.
        raw_turn = cfg.turn_gain * heading_error
        turn_diff = max(-cfg.max_turn_diff, min(cfg.max_turn_diff, raw_turn))

        # Forward drive modulation: attenuate forward throttle during sharp turns
        if abs(heading_error) >= cfg.in_place_turn_threshold_rad:
            alignment_factor = 0.0
        else:
            alignment_factor = math.cos(
                (abs(heading_error) / cfg.in_place_turn_threshold_rad) * (math.pi / 2.0)
            )

        forward = cfg.base_speed * max(0.0, min(1.0, speed_scale)) * alignment_factor

        # Smooth linear slowdown as the rover enters the near-home zone
        if distance_to_target_m is not None and distance_to_target_m < cfg.slowdown_radius_m:
            ratio = max(0.0, distance_to_target_m / cfg.slowdown_radius_m)
            scaled_forward = cfg.min_approach_speed + (forward - cfg.min_approach_speed) * ratio
            forward = min(forward, scaled_forward) if alignment_factor > 0.0 else 0.0

        # Mix forward + opponent turn and clamp cleanly to [-1.0, 1.0]
        left_cmd = max(-1.0, min(1.0, forward - turn_diff))
        right_cmd = max(-1.0, min(1.0, forward + turn_diff))

        return WheelCommand(
            left=left_cmd,
            right=right_cmd,
            arrived=False,
            heading_error_rad=heading_error,
        )

    def home_from_cx(self, cx_out: CXOutput, speed_scale: float = 1.0) -> WheelCommand:
        """Convenience helper steering directly from decoded CentralComplex output."""
        return self.compute(
            desired_heading_rad=cx_out.home_heading_rad,
            current_heading_rad=cx_out.decoded_heading_rad,
            distance_to_target_m=cx_out.home_distance_m,
            speed_scale=speed_scale,
        )