from dataclasses import dataclass
import math

from navigation.heading import normalize_angle


@dataclass
class WheelGeometry:
    """Physical differential-drive rover geometry."""
    wheel_radius_m: float = 0.0325   # 65 mm diameter standard TT-motor wheel
    wheel_base_m: float = 0.16       # 160 mm track width between left/right wheels
    ticks_per_rev: int = 20          # encoder ticks per wheel revolution

    def __post_init__(self) -> None:
        if self.wheel_radius_m <= 0 or self.wheel_base_m <= 0 or self.ticks_per_rev <= 0:
            raise ValueError("Wheel radius, wheel base, and ticks_per_rev must be positive")

    @property
    def meters_per_tick(self) -> float:
        return (2.0 * math.pi * self.wheel_radius_m) / self.ticks_per_rev


@dataclass
class EstimatorConfig:
    """Calibration and noise-compensation parameters for the state estimator."""
    gyro_bias_rad_s: float = 0.0     # estimated static bias subtracted from gyro_z
    gyro_scale: float = 1.0          # scale factor applied to (gyro_z - gyro_bias)
    slip_factor: float = 1.0         # effective odometry scale (1.0 = no slip, <1.0 = wheel spin)
    max_dt_s: float = 0.5            # guard against huge integration jumps on packet drop


@dataclass
class EstimatedState:
    """Output state produced by the estimator at each step."""
    heading_rad: float
    yaw_rate_rad_s: float
    linear_speed_m_s: float
    left_speed_m_s: float
    right_speed_m_s: float
    wheel_yaw_rate_rad_s: float
    distance_step_m: float


class StateEstimator:
    """Integrates gyro_z for heading and wheel encoder ticks for linear speed."""

    def __init__(
        self,
        geometry: WheelGeometry | None = None,
        config: EstimatorConfig | None = None,
        initial_heading_rad: float = 0.0,
    ) -> None:
        self.geometry = geometry or WheelGeometry()
        self.config = config or EstimatorConfig()
        self.heading_rad = normalize_angle(initial_heading_rad)

        self._prev_left_ticks: int | None = None
        self._prev_right_ticks: int | None = None
        self._prev_t_ms: int | None = None

    def reset(self, initial_heading_rad: float = 0.0) -> None:
        self.heading_rad = normalize_angle(initial_heading_rad)
        self._prev_left_ticks = None
        self._prev_right_ticks = None
        self._prev_t_ms = None

    def update(
        self,
        gyro_z: float,
        left_ticks: int,
        right_ticks: int,
        dt: float | None = None,
        t_ms: int | None = None,
    ) -> EstimatedState:
        """
        Update heading from gyro_z and linear speed from cumulative encoder ticks.

        Provide either explicit `dt` (seconds) or monotonic `t_ms` (milliseconds).
        On the very first packet with `t_ms` and no `dt`, initializes tick baselines
        with zero displacement.
        """
        if dt is None:
            if t_ms is None:
                raise ValueError("Either dt or t_ms must be provided")
            if self._prev_t_ms is None:
                self._prev_t_ms = t_ms
                self._prev_left_ticks = left_ticks
                self._prev_right_ticks = right_ticks
                return EstimatedState(
                    heading_rad=self.heading_rad,
                    yaw_rate_rad_s=0.0,
                    linear_speed_m_s=0.0,
                    left_speed_m_s=0.0,
                    right_speed_m_s=0.0,
                    wheel_yaw_rate_rad_s=0.0,
                    distance_step_m=0.0,
                )
            dt = (t_ms - self._prev_t_ms) / 1000.0
            self._prev_t_ms = t_ms

        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        clamped_dt = min(dt, self.config.max_dt_s)

        # 1. Gyro heading integration with bias & scale calibration
        corrected_yaw_rate = (
            (gyro_z - self.config.gyro_bias_rad_s) * self.config.gyro_scale
        )
        self.heading_rad = normalize_angle(
            self.heading_rad + corrected_yaw_rate * clamped_dt
        )

        # 2. Encoder delta -> wheel linear velocities with slip adjustment
        if self._prev_left_ticks is None or self._prev_right_ticks is None:
            delta_left = left_ticks
            delta_right = right_ticks
        else:
            delta_left = left_ticks - self._prev_left_ticks
            delta_right = right_ticks - self._prev_right_ticks

        self._prev_left_ticks = left_ticks
        self._prev_right_ticks = right_ticks

        m_per_tick = self.geometry.meters_per_tick * self.config.slip_factor
        left_dist = delta_left * m_per_tick
        right_dist = delta_right * m_per_tick

        left_speed = left_dist / clamped_dt
        right_speed = right_dist / clamped_dt
        linear_speed = 0.5 * (left_speed + right_speed)
        wheel_yaw_rate = (right_speed - left_speed) / self.geometry.wheel_base_m
        distance_step = 0.5 * (left_dist + right_dist)

        return EstimatedState(
            heading_rad=self.heading_rad,
            yaw_rate_rad_s=corrected_yaw_rate,
            linear_speed_m_s=linear_speed,
            left_speed_m_s=left_speed,
            right_speed_m_s=right_speed,
            wheel_yaw_rate_rad_s=wheel_yaw_rate,
            distance_step_m=distance_step,
        )