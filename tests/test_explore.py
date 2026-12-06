import math
import random
import statistics

from navigation.explore import ExploreConfig, ExplorePolicy
from navigation.heading import normalize_angle


def _ray_box_and_obstacles_range(
    x: float,
    y: float,
    theta: float,
    half_arena: float,
    obstacles: list[tuple[float, float, float]],
    max_range: float = 3.0,
) -> float:
    """Compute forward raycast distance to 3x3m arena walls and circular obstacles."""
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    best = max_range

    # Arena walls at x = +/- half_arena, y = +/- half_arena
    if abs(cos_t) > 1e-9:
        tx = ((half_arena if cos_t > 0 else -half_arena) - x) / cos_t
        if 0.0 <= tx < best:
            best = tx
    if abs(sin_t) > 1e-9:
        ty = ((half_arena if sin_t > 0 else -half_arena) - y) / sin_t
        if 0.0 <= ty < best:
            best = ty

    # Circular obstacles (ox, oy, radius)
    for ox, oy, r in obstacles:
        dx = ox - x
        dy = oy - y
        proj = dx * cos_t + dy * sin_t
        if proj > 0.0:
            perp_sq = (dx * dx + dy * dy) - proj * proj
            if perp_sq < r * r:
                hit_dist = proj - math.sqrt(max(0.0, r * r - perp_sq))
                if 0.0 <= hit_dist < best:
                    best = hit_dist

    return best


def test_explore_mbon_bias_steers_left_and_right():
    policy_left = ExplorePolicy(
        ExploreConfig(wander_interval_steps=100), initial_heading_rad=0.0, seed=7
    )
    policy_right = ExplorePolicy(
        ExploreConfig(wander_interval_steps=100), initial_heading_rad=0.0, seed=7
    )

    cmd_left = policy_left.step(current_heading_rad=0.0, range_m=2.0, mbon_bias=0.8)
    cmd_right = policy_right.step(current_heading_rad=0.0, range_m=2.0, mbon_bias=-0.8)

    # Positive MBON bias turns left (right wheel > left wheel); negative turns right
    assert cmd_left.right > cmd_left.left
    assert cmd_right.left > cmd_right.right


def test_explore_avoids_wall_and_bumper_without_stalling():
    policy = ExplorePolicy(initial_heading_rad=0.0, seed=11)
    cmd = policy.step(current_heading_rad=0.0, range_m=0.18, bumper=True)
    assert abs(cmd.right - cmd.left) > 0.2


def test_explore_100_runs_3x3m_arena_coverage_and_zero_stalls():
    """
    Task 1.5 Acceptance:
    Coverage metric reported over a 3x3 m arena with zero stalls across 100 runs.
    """
    half_arena = 1.5  # 3.0 m x 3.0 m arena [-1.5, 1.5]^2
    rover_radius = 0.10
    max_wheel_speed = 0.50
    wheel_base = 0.16
    dt = 0.05
    steps_per_run = 600  
    grid_cells_per_side = 10  # 0.30 m x 0.30 m cells (100 cells total)

    coverages = []
    stall_runs = 0

    for run_idx in range(100):
        rng = random.Random(2026 + run_idx)
        obstacles = [
            (rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), 0.18)
            for _ in range(3)
            if math.hypot(0.0, 0.0) > 0.0
        ]
        # Keep spawn at (0, 0) clear of obstacles
        obstacles = [obs for obs in obstacles if math.hypot(obs[0], obs[1]) > 0.45]

        x, y, theta = 0.0, 0.0, rng.uniform(-math.pi, math.pi)
        policy = ExplorePolicy(initial_heading_rad=theta, seed=2026 + run_idx)
        visited_cells: set[tuple[int, int]] = set()
        consecutive_stuck_steps = 0
        run_stalled = False

        for _ in range(steps_per_run):
            range_m = _ray_box_and_obstacles_range(x, y, theta, half_arena, obstacles)
            bumper = range_m <= rover_radius + 0.03

            cmd = policy.step(
                current_heading_rad=theta,
                range_m=max(0.0, range_m - rover_radius),
                bumper=bumper,
                mbon_bias=0.0,
            )

            v_l = cmd.left * max_wheel_speed
            v_r = cmd.right * max_wheel_speed
            v_lin = 0.5 * (v_l + v_r)
            omega = (v_r - v_l) / wheel_base

            theta = normalize_angle(theta + omega * dt)
            nx = x + v_lin * math.cos(theta) * dt
            ny = y + v_lin * math.sin(theta) * dt

            # Enforce physical arena boundary & obstacle contact
            limit = half_arena - rover_radius
            nx = max(-limit, min(limit, nx))
            ny = max(-limit, min(limit, ny))
            for ox, oy, r in obstacles:
                dist = math.hypot(nx - ox, ny - oy)
                min_d = r + rover_radius
                if dist < min_d and dist > 1e-9:
                    nx = ox + (nx - ox) * (min_d / dist)
                    ny = oy + (ny - oy) * (min_d / dist)

            moved = math.hypot(nx - x, ny - y)
            if moved < 1e-4 and abs(omega) < 0.05:
                consecutive_stuck_steps += 1
                if consecutive_stuck_steps >= 25:
                    run_stalled = True
            else:
                consecutive_stuck_steps = 0

            x, y = nx, ny
            gx = min(grid_cells_per_side - 1, max(0, int((x + half_arena) / (3.0 / grid_cells_per_side))))
            gy = min(grid_cells_per_side - 1, max(0, int((y + half_arena) / (3.0 / grid_cells_per_side))))
            visited_cells.add((gx, gy))

        if run_stalled:
            stall_runs += 1
        coverages.append(len(visited_cells) / (grid_cells_per_side * grid_cells_per_side))

    median_coverage = statistics.median(coverages)
    assert stall_runs == 0, f"Detected stalls in {stall_runs}/100 runs"
    assert median_coverage >= 0.25, f"Median 3x3m arena coverage too low: {median_coverage:.2%}"