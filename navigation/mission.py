from dataclasses import dataclass
from enum import Enum
import math

from navigation.cx import CentralComplex
from navigation.estimator import EstimatorConfig, StateEstimator, WheelGeometry
from navigation.explore import ExploreConfig, ExplorePolicy
from navigation.heading import normalize_angle
from navigation.steering import PFLSteering, PFLSteeringConfig, WheelCommand


class MissionState(str, Enum):
    EXPLORE = "EXPLORE"
    FORAGE = "FORAGE"
    HOME = "HOME"
    COMPLETE = "COMPLETE"


@dataclass
class MissionConfig:
    """Configuration for the headless multi-cycle foraging mission FSM."""
    target_cycles: int = 3
    low_battery_v: float = 6.6              # forced return-to-home threshold (2S LiPo safe cutoff)
    food_collect_radius_m: float = 0.25     # distance within which detected food is collected
    obstacle_avoid_range_m: float = 0.45    # obstacle bypass trigger during FORAGE / HOME
    avoid_commit_steps: int = 6             # steps to hold lateral bypass during homing
    max_cycle_steps: int = 1200             # safety step budget per cycle


@dataclass
class MissionStepOutput:
    """Output emitted on every FSM control tick."""
    state: MissionState
    command: WheelCommand
    cycle_index: int
    completed_cycles: int
    home_distance_est_m: float
    home_heading_est_rad: float
    low_battery_triggered: bool = False
    food_collected_this_step: bool = False
    cycle_completed_this_step: bool = False


class MissionFSM:
    """
    Headless bio-inspired foraging mission state machine (Task 1.6).

    Integrates:
      - StateEstimator (gyro + wheel encoder odometry)
      - CentralComplex (8-column EPG compass + CPU4 path integrator)
      - ExplorePolicy (wall/obstacle-aware exploration + MBON bias hook)
      - PFLSteering (differential-drive approach & homing)
    """

    def __init__(
        self,
        config: MissionConfig | None = None,
        geometry: WheelGeometry | None = None,
        estimator_config: EstimatorConfig | None = None,
        explore_config: ExploreConfig | None = None,
        steering_config: PFLSteeringConfig | None = None,
        initial_heading_rad: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.config = config or MissionConfig()
        self.estimator = StateEstimator(
            geometry=geometry,
            config=estimator_config,
            initial_heading_rad=initial_heading_rad,
        )
        self.cx = CentralComplex(
            initial_heading_rad=initial_heading_rad,
        )
        self.explore = ExplorePolicy(
            config=explore_config,
            initial_heading_rad=initial_heading_rad,
            seed=seed,
        )
        self.steering = PFLSteering(steering_config)

        self.state = MissionState.EXPLORE
        self.completed_cycles = 0
        self.cycle_steps = 0
        self.low_battery_active = False
        self.food_carrying = False

        self._forage_heading_rad: float | None = None
        self._forage_distance_m: float | None = None
        self._avoid_steps = 0
        self._avoid_dir = 1.0

    def reset_home(self, heading_rad: float | None = None) -> None:
        """
        Zero path-integration memory at the nest and prepare for a new cycle.
        """
        self.cx.reset_home()
        if heading_rad is not None:
            self.cx.reset_heading(heading_rad)
        self.food_carrying = False
        self._forage_heading_rad = None
        self._forage_distance_m = None
        self._avoid_steps = 0
        self.cycle_steps = 0
        current_heading = self.cx.decode().decoded_heading_rad
        self.explore.reset(current_heading)

    def apply_visual_reset(
        self,
        snapshot_home_vector: tuple[float, float],
        snapshot_heading_rad: float | None = None,
        alpha: float = 0.4,
    ) -> None:
        """Hook for P2's familiarity module to correct accumulated CX drift."""
        self.cx.blend_visual_reset(
            snapshot_home_vector=snapshot_home_vector,
            snapshot_heading_rad=snapshot_heading_rad,
            alpha=alpha,
        )

    def _obstacle_bypass_command(
        self,
        current_heading_rad: float,
        range_m: float,
        bumper: bool,
    ) -> WheelCommand | None:
        """Local reactive obstacle bypass used during FORAGE and HOME legs."""
        if bumper or range_m < self.config.obstacle_avoid_range_m:
            if self._avoid_steps <= 0:
                self._avoid_dir = -self._avoid_dir
            self._avoid_steps = self.config.avoid_commit_steps

        if self._avoid_steps > 0:
            self._avoid_steps -= 1
            if bumper or range_m < 0.25:
                diff = self._avoid_dir * 0.55
                return WheelCommand(left=-diff, right=diff, arrived=False)
            bypass_heading = normalize_angle(
                current_heading_rad + self._avoid_dir * math.radians(55.0)
            )
            return self.steering.compute(
                desired_heading_rad=bypass_heading,
                current_heading_rad=current_heading_rad,
                speed_scale=0.55,
            )
        return None

    def step(
        self,
        gyro_z: float,
        left_ticks: int,
        right_ticks: int,
        dt: float,
        range_m: float = 2.0,
        bumper: bool = False,
        battery_v: float = 7.4,
        food_detected: bool = False,
        food_bearing_rad: float | None = None,
        food_distance_m: float | None = None,
        mbon_bias: float = 0.0,
    ) -> MissionStepOutput:
        """
        Advance the mission FSM by one sensorimotor timestep.
        """
        # 1. Update odometry estimator and Central Complex (EPG + CPU4)
        est = self.estimator.update(
            gyro_z=gyro_z,
            left_ticks=left_ticks,
            right_ticks=right_ticks,
            dt=dt,
        )
        cx_out = self.cx.update(est.yaw_rate_rad_s, est.linear_speed_m_s, dt)

        if self.state == MissionState.COMPLETE:
            return MissionStepOutput(
                state=self.state,
                command=WheelCommand(0.0, 0.0, arrived=True),
                cycle_index=self.completed_cycles,
                completed_cycles=self.completed_cycles,
                home_distance_est_m=cx_out.home_distance_m,
                home_heading_est_rad=cx_out.home_heading_rad,
                low_battery_triggered=self.low_battery_active,
            )

        self.cycle_steps += 1
        food_collected_now = False
        cycle_completed_now = False

        # 2. Low-battery failsafe overrides EXPLORE / FORAGE and forces HOME
        if battery_v < self.config.low_battery_v and self.state != MissionState.HOME:
            self.low_battery_active = True
            self.state = MissionState.HOME
            self._avoid_steps = 0

        # 3. State transitions & motor command selection
        if self.state == MissionState.EXPLORE:
            if food_detected:
                if (
                    food_distance_m is None
                    or food_distance_m <= self.config.food_collect_radius_m
                ):
                    # Immediate pickup on contact/proximity -> head HOME
                    self.food_carrying = True
                    food_collected_now = True
                    self.state = MissionState.HOME
                    self._avoid_steps = 0
                else:
                    # Approach detected food cue in FORAGE mode
                    self.state = MissionState.FORAGE
                    self._forage_distance_m = food_distance_m
                    rel_bearing = food_bearing_rad if food_bearing_rad is not None else 0.0
                    self._forage_heading_rad = normalize_angle(
                        cx_out.decoded_heading_rad + rel_bearing
                    )

        if self.state == MissionState.FORAGE:
            if food_detected and food_distance_m is not None:
                self._forage_distance_m = food_distance_m
                if food_bearing_rad is not None:
                    self._forage_heading_rad = normalize_angle(
                        cx_out.decoded_heading_rad + food_bearing_rad
                    )

            if (
                self._forage_distance_m is not None
                and self._forage_distance_m <= self.config.food_collect_radius_m
            ):
                self.food_carrying = True
                food_collected_now = True
                self.state = MissionState.HOME
                self._avoid_steps = 0

        # 4. Generate WheelCommand for active state
        if self.state == MissionState.EXPLORE:
            cmd = self.explore.step(
                current_heading_rad=cx_out.decoded_heading_rad,
                range_m=range_m,
                bumper=bumper,
                mbon_bias=mbon_bias,
                measured_speed_m_s=est.linear_speed_m_s,
            )

        elif self.state == MissionState.FORAGE:
            bypass = self._obstacle_bypass_command(
                cx_out.decoded_heading_rad, range_m, bumper
            )
            if bypass is not None:
                cmd = bypass
            else:
                target_h = (
                    self._forage_heading_rad
                    if self._forage_heading_rad is not None
                    else cx_out.decoded_heading_rad
                )
                cmd = self.steering.compute(
                    desired_heading_rad=target_h,
                    current_heading_rad=cx_out.decoded_heading_rad,
                    distance_to_target_m=self._forage_distance_m,
                    speed_scale=0.80,
                )
                if cmd.arrived:
                    self.food_carrying = True
                    food_collected_now = True
                    self.state = MissionState.HOME
                    cmd = self.steering.home_from_cx(cx_out)

        elif self.state == MissionState.HOME:
            cmd = self.steering.home_from_cx(cx_out)
            if cmd.arrived:
                # Reached nest
                if self.food_carrying:
                    self.completed_cycles += 1
                    cycle_completed_now = True

                self.reset_home()

                if self.low_battery_active or self.completed_cycles >= self.config.target_cycles:
                    self.state = MissionState.COMPLETE
                    cmd = WheelCommand(0.0, 0.0, arrived=True)
                else:
                    self.state = MissionState.EXPLORE
            else:
                bypass = self._obstacle_bypass_command(
                    cx_out.decoded_heading_rad, range_m, bumper
                )
                if bypass is not None:
                    cmd = bypass

        else:
            cmd = WheelCommand(0.0, 0.0, arrived=True)

        return MissionStepOutput(
            state=self.state,
            command=cmd,
            cycle_index=min(self.completed_cycles + 1, self.config.target_cycles),
            completed_cycles=self.completed_cycles,
            home_distance_est_m=cx_out.home_distance_m,
            home_heading_est_rad=cx_out.home_heading_rad,
            low_battery_triggered=self.low_battery_active,
            food_collected_this_step=food_collected_now,
            cycle_completed_this_step=cycle_completed_now,
        )