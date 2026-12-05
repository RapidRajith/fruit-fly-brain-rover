import math
import pytest

from navigation.estimator import (
    EstimatorConfig,
    StateEstimator,
    WheelGeometry,
)
from navigation.heading import normalize_angle


def test_straight_line_encoder_integration():
    geom = WheelGeometry(wheel_radius_m=0.05, wheel_base_m=0.20, ticks_per_rev=100)
    est = StateEstimator(geometry=geom)

    # 1 revolution = 2 * pi * 0.05 = 0.314159... m over 1.0 s (10 steps of 0.1 s)
    ticks_per_step = 10
    total_dist = 0.0
    for step in range(1, 11):
        state = est.update(
            gyro_z=0.0,
            left_ticks=step * ticks_per_step,
            right_ticks=step * ticks_per_step,
            dt=0.1,
        )
        total_dist += state.distance_step_m

    expected_dist = 2.0 * math.pi * 0.05
    assert math.isclose(total_dist, expected_dist, rel_tol=1e-6)
    assert math.isclose(state.linear_speed_m_s, expected_dist / 1.0, rel_tol=1e-6)
    assert math.isclose(state.heading_rad, 0.0, abs_tol=1e-9)


def test_analytic_circular_arc():
    """Rover drives a 90-degree left arc of radius R = 1.0 m at v = 0.5 m/s."""
    geom = WheelGeometry(wheel_radius_m=0.04, wheel_base_m=0.20, ticks_per_rev=1000)
    est = StateEstimator(geometry=geom)

    radius = 1.0
    v_center = 0.5
    omega = v_center / radius  # 0.5 rad/s
    duration = (math.pi / 2.0) / omega  # pi seconds for 90 deg turn
    dt = 0.01
    steps = round(duration / dt)

    v_left = omega * (radius - geom.wheel_base_m / 2.0)
    v_right = omega * (radius + geom.wheel_base_m / 2.0)

    left_ticks_float = 0.0
    right_ticks_float = 0.0
    x, y = 0.0, 0.0

    for _ in range(steps):
        left_ticks_float += (v_left * dt) / geom.meters_per_tick
        right_ticks_float += (v_right * dt) / geom.meters_per_tick

        state = est.update(
            gyro_z=omega,
            left_ticks=round(left_ticks_float),
            right_ticks=round(right_ticks_float),
            dt=dt,
        )
        x += state.linear_speed_m_s * math.cos(state.heading_rad) * dt
        y += state.linear_speed_m_s * math.sin(state.heading_rad) * dt

    # Analytic endpoint for 90 deg CCW arc of radius 1.0 m starting at (0,0) heading 0: (1.0, 1.0)
    assert math.isclose(state.heading_rad, math.pi / 2.0, abs_tol=1e-2)
    assert math.isclose(x, 1.0, abs_tol=0.02)
    assert math.isclose(y, 1.0, abs_tol=0.02)


def test_injected_gyro_bias_drift_matches_within_5_percent():
    """Uncalibrated gyro bias causes heading drift matching bias * T within 5%."""
    est = StateEstimator(config=EstimatorConfig(gyro_bias_rad_s=0.0))
    injected_bias = 0.02  # rad/s
    duration = 10.0
    dt = 0.1

    for _ in range(int(duration / dt)):
        state = est.update(gyro_z=injected_bias, left_ticks=0, right_ticks=0, dt=dt)

    expected_drift = normalize_angle(injected_bias * duration)
    assert math.isclose(state.heading_rad, expected_drift, rel_tol=0.05)


def test_calibrated_gyro_bias_and_slip_compensation():
    """Configured bias and slip_factor cancel known sensor errors."""
    geom = WheelGeometry(wheel_radius_m=0.05, wheel_base_m=0.20, ticks_per_rev=100)
    cfg = EstimatorConfig(gyro_bias_rad_s=0.015, gyro_scale=1.0, slip_factor=0.9)
    est = StateEstimator(geometry=geom, config=cfg)

    # Gyro reads 0.015 rad/s while stationary -> should integrate to 0.0 rad
    # Encoders report 100 ticks (1 rev = 0.314159 m) with 10% slip -> 0.9 * 0.314159 m
    state = est.update(gyro_z=0.015, left_ticks=100, right_ticks=100, dt=1.0)

    assert math.isclose(state.heading_rad, 0.0, abs_tol=1e-9)
    assert math.isclose(
        state.distance_step_m,
        0.9 * 2.0 * math.pi * 0.05,
        rel_tol=1e-6,
    )