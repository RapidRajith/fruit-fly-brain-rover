import math
import numpy as np

from navigation.cx import CentralComplex
from navigation.heading import normalize_angle


def test_epg_heading_bump_tracks_360_turn():
    """EPG bump tracks a full 360-degree turn and wraps cleanly back to start."""
    cx = CentralComplex(initial_heading_rad=0.0)
    initial_bump = cx.epg.copy()
    omega = math.radians(36.0)  # 36 deg/s -> 10 seconds for full 360 deg
    dt = 0.1

    for step in range(1, 101):
        out = cx.update(yaw_rate_rad_s=omega, speed_m_s=0.0, dt=dt)
        expected_heading = normalize_angle(omega * step * dt)
        err = abs(normalize_angle(out.decoded_heading_rad - expected_heading))
        assert err < 1e-6
        assert np.all(out.epg_bump >= 0.0) and np.all(out.epg_bump <= 1.0)
        assert np.isclose(np.sum(out.epg_bump), 4.0, atol=1e-6)

    assert np.allclose(out.epg_bump, initial_bump, atol=1e-6)


def test_cpu4_decoded_vector_within_2_percent_of_true_integration():
    """Noise-free multi-leg path integration decoded from CPU4 matches truth within 2%."""
    cx = CentralComplex(initial_heading_rad=0.0)
    dt = 0.05

    segments = [
        (0.0, 0.5, 4.0),
        (math.pi / 2.0, 0.0, 1.0),
        (0.0, 0.4, 5.0),
        (math.pi / 2.0, 0.0, 0.5),
        (0.0, 0.6, 3.0),
    ]

    true_x, true_y, true_theta = 0.0, 0.0, 0.0
    for yaw_rate, speed, duration in segments:
        steps = round(duration / dt)
        for _ in range(steps):
            true_theta = normalize_angle(true_theta + yaw_rate * dt)
            true_x += speed * math.cos(true_theta) * dt
            true_y += speed * math.sin(true_theta) * dt
            out = cx.update(yaw_rate_rad_s=yaw_rate, speed_m_s=speed, dt=dt)

    true_dist = math.hypot(true_x, true_y)
    true_home_heading = normalize_angle(math.atan2(-true_y, -true_x))

    rel_dist_error = abs(out.home_distance_m - true_dist) / true_dist
    heading_error = abs(normalize_angle(out.home_heading_rad - true_home_heading))

    assert rel_dist_error < 0.02
    assert heading_error < 0.02


def test_cpu4_visual_reset_and_home_reset():
    """Visual reset updates CPU4 displacement cleanly; reset_home zeroes memory."""
    cx = CentralComplex()
    cx.update(yaw_rate_rad_s=0.0, speed_m_s=1.0, dt=2.0)
    assert math.isclose(cx.decode().home_distance_m, 2.0, rel_tol=1e-6)

    cx.blend_visual_reset(target_displacement_xy=(1.0, 1.0), weight=1.0)
    out = cx.decode()
    assert math.isclose(out.displacement_xy[0], 1.0, abs_tol=1e-6)
    assert math.isclose(out.displacement_xy[1], 1.0, abs_tol=1e-6)

    cx.reset_home()
    assert math.isclose(cx.decode().home_distance_m, 0.0, abs_tol=1e-9)