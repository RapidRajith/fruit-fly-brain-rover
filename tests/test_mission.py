import math
import random

from navigation.estimator import WheelGeometry
from navigation.heading import normalize_angle
from navigation.mission import MissionConfig, MissionFSM, MissionState
from navigation.steering import PFLSteeringConfig


def _ray_box_range(x: float, y: float, theta: float, half_arena: float = 2.25) -> float:
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    best = 3.0
    if abs(cos_t) > 1e-9:
        tx = ((half_arena if cos_t > 0 else -half_arena) - x) / cos_t
        if 0.0 <= tx < best:
            best = tx
    if abs(sin_t) > 1e-9:
        ty = ((half_arena if sin_t > 0 else -half_arena) - y) / sin_t
        if 0.0 <= ty < best:
            best = ty
    return best


def test_mission_low_battery_forces_immediate_return_home():
    fsm = MissionFSM(
        config=MissionConfig(target_cycles=3, low_battery_v=6.6),
        initial_heading_rad=0.0,
        seed=7,
    )

    # Drive ~1.0 m away from nest under normal voltage -> stays in EXPLORE
    out1 = fsm.step(gyro_z=0.0, left_ticks=200, right_ticks=200, dt=0.05, battery_v=7.4)
    assert out1.state == MissionState.EXPLORE
    assert out1.low_battery_triggered is False

    # Voltage drops below threshold while away from nest -> forces HOME immediately
    out2 = fsm.step(gyro_z=0.0, left_ticks=202, right_ticks=202, dt=0.05, battery_v=6.4)
    assert out2.state == MissionState.HOME
    assert out2.low_battery_triggered is True


def test_mission_runs_full_3_cycle_forage_and_return_headless():
    """
    Task 1.6 Acceptance:
    Full 3-cycle forage-and-return loop (EXPLORE -> FORAGE -> HOME -> reset_home)
    runs headless end-to-end with zero ground-truth leaks in the mission FSM.
    """
    rng = random.Random(2026)
    geom = WheelGeometry(wheel_radius_m=0.0325, wheel_base_m=0.16, ticks_per_rev=40)
    max_wheel_speed = 0.50
    half_arena = 2.25
    dt = 0.05

    fsm = MissionFSM(
        config=MissionConfig(
            target_cycles=3,
            food_collect_radius_m=0.30,
        ),
        geometry=geom,
        steering_config=PFLSteeringConfig(
            base_speed=0.55,
            slowdown_radius_m=0.50,
            arrival_radius_m=0.18,
        ),
        initial_heading_rad=0.0,
        seed=2026,
    )

    # Food patches ~1.5 m from nest at distinct locations across the 3 cycles
    food_locations = [
        (1.4, 0.6),
        (-1.2, 1.0),
        (0.4, -1.5),
    ]

    true_x, true_y, true_theta = 0.0, 0.0, 0.0
    left_ticks_f, right_ticks_f = 0.0, 0.0
    last_omega = 0.0

    saw_explore = False
    saw_forage = False
    saw_home = False
    nest_return_errors = []

    for _ in range(4000):
        if fsm.state == MissionState.COMPLETE:
            break

        active_idx = min(fsm.completed_cycles, len(food_locations) - 1)
        fx, fy = food_locations[active_idx]
        dist_to_food = math.hypot(fx - true_x, fy - true_y)

        # Rover perceives food cue when within 1.5 m sensor range during EXPLORE/FORAGE
        food_detected = (
            fsm.state in (MissionState.EXPLORE, MissionState.FORAGE)
            and not fsm.food_carrying
            and dist_to_food <= 1.5
        )
        food_bearing = (
            normalize_angle(math.atan2(fy - true_y, fx - true_x) - true_theta)
            if food_detected
            else None
        )

        range_m = _ray_box_range(true_x, true_y, true_theta, half_arena)
        bumper = range_m <= 0.12
        noisy_gyro = last_omega + rng.gauss(0.0, 0.004)

        out = fsm.step(
            gyro_z=noisy_gyro,
            left_ticks=round(left_ticks_f),
            right_ticks=round(right_ticks_f),
            dt=dt,
            range_m=range_m,
            bumper=bumper,
            battery_v=7.4,
            food_detected=food_detected,
            food_bearing_rad=food_bearing,
            food_distance_m=dist_to_food if food_detected else None,
            mbon_bias=0.15,
        )

        if out.state == MissionState.EXPLORE:
            saw_explore = True
        elif out.state == MissionState.FORAGE:
            saw_forage = True
        elif out.state == MissionState.HOME:
            saw_home = True

        if out.cycle_completed_this_step:
            nest_return_errors.append(math.hypot(true_x, true_y))

        v_l = out.command.left * max_wheel_speed
        v_r = out.command.right * max_wheel_speed
        v_lin = 0.5 * (v_l + v_r)
        last_omega = (v_r - v_l) / geom.wheel_base_m

        true_theta = normalize_angle(true_theta + last_omega * dt)
        true_x = max(-half_arena + 0.1, min(half_arena - 0.1, true_x + v_lin * math.cos(true_theta) * dt))
        true_y = max(-half_arena + 0.1, min(half_arena - 0.1, true_y + v_lin * math.sin(true_theta) * dt))

        left_ticks_f += (v_l * dt) / geom.meters_per_tick
        right_ticks_f += (v_r * dt) / geom.meters_per_tick

    assert fsm.state == MissionState.COMPLETE
    assert fsm.completed_cycles == 3
    assert saw_explore and saw_forage and saw_home
    assert len(nest_return_errors) == 3
    assert all(err < 0.35 for err in nest_return_errors), f"Nest errors: {nest_return_errors}"