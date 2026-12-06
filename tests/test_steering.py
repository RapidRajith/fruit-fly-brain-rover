import math
import random
import statistics

from navigation.cx import CentralComplex
from navigation.estimator import EstimatorConfig, StateEstimator, WheelGeometry
from navigation.heading import normalize_angle
from navigation.steering import PFLSteering, PFLSteeringConfig


def test_pfl_left_and_right_turn_symmetry():
    steering = PFLSteering()

    # Target +30 deg to the left (CCW) -> right wheel > left wheel
    left_turn = steering.compute(
        desired_heading_rad=math.radians(30.0),
        current_heading_rad=0.0,
        distance_to_target_m=2.0,
    )
    assert left_turn.right > left_turn.left
    assert -1.0 <= left_turn.left <= 1.0
    assert -1.0 <= left_turn.right <= 1.0

    # Target -30 deg to the right (CW) -> left wheel > right wheel
    right_turn = steering.compute(
        desired_heading_rad=math.radians(-30.0),
        current_heading_rad=0.0,
        distance_to_target_m=2.0,
    )
    assert right_turn.left > right_turn.right
    assert math.isclose(left_turn.left, right_turn.right, rel_tol=1e-6)
    assert math.isclose(left_turn.right, right_turn.left, rel_tol=1e-6)


def test_pfl_slows_near_home_and_stops_at_arrival():
    steering = PFLSteering(
        PFLSteeringConfig(slowdown_radius_m=0.8, arrival_radius_m=0.15)
    )

    far_cmd = steering.compute(0.0, 0.0, distance_to_target_m=2.0)
    near_cmd = steering.compute(0.0, 0.0, distance_to_target_m=0.3)
    arrived_cmd = steering.compute(0.0, 0.0, distance_to_target_m=0.10)

    far_speed = 0.5 * (far_cmd.left + far_cmd.right)
    near_speed = 0.5 * (near_cmd.left + near_cmd.right)

    assert near_speed < far_speed
    assert near_speed > 0.0
    assert arrived_cmd.arrived is True
    assert arrived_cmd.left == 0.0 and arrived_cmd.right == 0.0


def test_cx_plus_pfl_homes_from_20_random_starts_with_noise():
    """
    Task 1.4 Acceptance:
    Rover homes in an obstacle-free arena from 20 random starts using
    StateEstimator + CentralComplex + PFLSteering, achieving median return
    error < 0.25 m under realistic gyro & encoder noise.
    """
    rng = random.Random(2026)
    geom = WheelGeometry(wheel_radius_m=0.0325, wheel_base_m=0.16, ticks_per_rev=40)
    max_wheel_speed = 0.5  # m/s physical wheel speed at command = 1.0
    dt = 0.05

    final_errors = []

    for _ in range(20):
        # Outbound leg: drive to a random start point 3.0 to 6.0 m away from nest (0, 0)
        outbound_angle = rng.uniform(-math.pi, math.pi)
        outbound_dist = rng.uniform(3.0, 6.0)
        target_x = outbound_dist * math.cos(outbound_angle)
        target_y = outbound_dist * math.sin(outbound_angle)

        true_x, true_y, true_theta = 0.0, 0.0, outbound_angle
        left_ticks_f, right_ticks_f = 0.0, 0.0

        # Realistic uncalibrated residual gyro bias (~0.15 deg/s) + white noise + 2% slip
        gyro_bias = rng.uniform(-0.0025, 0.0025)
        estimator = StateEstimator(
            geometry=geom,
            config=EstimatorConfig(slip_factor=0.98),
            initial_heading_rad=outbound_angle,
        )
        cx = CentralComplex(initial_heading_rad=outbound_angle)
        steering = PFLSteering()

        # Phase 1: Outbound transit so CPU4 integrates the real outbound path
        outbound_steps = int(outbound_dist / (0.4 * dt))
        for _ in range(outbound_steps):
            v_l = 0.4
            v_r = 0.4
            true_x += 0.4 * math.cos(true_theta) * dt
            true_y += 0.4 * math.sin(true_theta) * dt

            left_ticks_f += (v_l * dt) / geom.meters_per_tick
            right_ticks_f += (v_r * dt) / geom.meters_per_tick
            noisy_gyro = gyro_bias + rng.gauss(0.0, 0.015)

            est = estimator.update(
                gyro_z=noisy_gyro,
                left_ticks=round(left_ticks_f),
                right_ticks=round(right_ticks_f),
                dt=dt,
            )
            cx.update(est.yaw_rate_rad_s, est.linear_speed_m_s, dt)

        # Phase 2: Homing via CentralComplex + PFLSteering only (no ground truth)
        for _ in range(600):
            cx_out = cx.decode()
            cmd = steering.home_from_cx(cx_out)
            if cmd.arrived:
                break

            v_l = cmd.left * max_wheel_speed
            v_r = cmd.right * max_wheel_speed
            v_lin = 0.5 * (v_l + v_r)
            omega = (v_r - v_l) / geom.wheel_base_m

            true_theta = normalize_angle(true_theta + omega * dt)
            true_x += v_lin * math.cos(true_theta) * dt
            true_y += v_lin * math.sin(true_theta) * dt

            left_ticks_f += (v_l * dt) / geom.meters_per_tick
            right_ticks_f += (v_r * dt) / geom.meters_per_tick
            noisy_gyro = omega + gyro_bias + rng.gauss(0.0, 0.015)

            est = estimator.update(
                gyro_z=noisy_gyro,
                left_ticks=round(left_ticks_f),
                right_ticks=round(right_ticks_f),
                dt=dt,
            )
            cx.update(est.yaw_rate_rad_s, est.linear_speed_m_s, dt)

        final_errors.append(math.hypot(true_x, true_y))

    median_error = statistics.median(final_errors)
    assert median_error < 0.25, f"Median return error {median_error:.3f} m >= 0.25 m"