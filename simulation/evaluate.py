import json
import math
import random
from pathlib import Path

from simulation.rover import Rover
from simulation.world import World


ROVER_RADIUS = 0.12
RETURN_STEP = 150
MAX_STEPS = 750
DT = 0.1
HOME_RADIUS = 0.05
PHYSICAL_HOME_RADIUS = 0.25
RANDOM_SEED = 42

DEBUG_SCENARIOS = {
    "Generated 01",
    "Generated 16",
    "Generated 18",
}

SCENARIOS = {
    "Original course": [
        (2.0, 0.0, 0.4),
        (3.5, 1.5, 0.5),
        (1.0, 2.5, 0.4),
    ],
    "Clear environment": [],
    "Single obstacle": [
        (2.0, 0.0, 0.4),
    ],
    "Offset obstacles": [
        (1.5, 0.5, 0.35),
        (3.0, 2.0, 0.45),
        (0.0, 3.0, 0.4),
    ],
    "Multiple obstacles": [
        (1.5, 0.0, 0.35),
        (2.5, 1.2, 0.4),
        (3.5, 2.0, 0.45),
        (0.5, 2.5, 0.35),
    ],
}


def generate_extra_scenarios(count=20, seed=RANDOM_SEED):
    """Generate repeatable obstacle layouts for stress testing."""
    rng = random.Random(seed)
    scenarios = {}

    for index in range(count):
        obstacles = []
        obstacle_count = rng.randint(2, 6)

        for _ in range(obstacle_count):
            x = rng.uniform(0.7, 5.0)
            y = rng.uniform(-1.0, 5.0)
            radius = rng.uniform(0.25, 0.5)

            obstacles.append(
                (round(x, 2), round(y, 2), round(radius, 2))
            )

        scenarios[f"Generated {index + 1:02d}"] = obstacles

    return scenarios


def point_segment_distance(px, py, ax, ay, bx, by):
    """Minimum distance from a point to a movement segment."""
    dx = bx - ax
    dy = by - ay

    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)

    t = ((px - ax) * dx + (py - ay) * dy) / (
        dx * dx + dy * dy
    )
    t = max(0.0, min(1.0, t))

    closest_x = ax + t * dx
    closest_y = ay + t * dy

    return math.hypot(px - closest_x, py - closest_y)


def run_scenario(
    name,
    obstacles,
    *,
    use_ground_truth: bool = False,
    gyro_bias: float = 0.0,
    gyro_noise_std: float = 0.0,
    speed_noise_std: float = 0.0,
    seed: int = RANDOM_SEED,
):
    """Run a scenario and collect ground-truth evaluator metrics."""
    world = World(obstacles=obstacles)
    rover = Rover(
        use_ground_truth=use_ground_truth,
        gyro_bias=gyro_bias,
        gyro_noise_std=gyro_noise_std,
        speed_noise_std=speed_noise_std,
        seed=seed,
    )

    collision_steps = 0
    minimum_clearance = float("inf")
    return_start_distance = None
    stopped_step = None

    for step in range(MAX_STEPS):
        if step == RETURN_STEP:
            rover.return_home()
            return_start_distance = math.hypot(rover.x, rover.y)

        old_x, old_y = rover.x, rover.y

        _, cmd = rover.step(world, dt=DT)

        if (
            name in DEBUG_SCENARIOS
            and step >= RETURN_STEP
            and step % 50 == 0
        ):
            print(
                f"TRACE | {name} | step={step} | "
                f"true_pos=({rover.x:.3f}, {rover.y:.3f}) | "
                f"est_pos=({rover.home_vector.x:.3f}, {rover.home_vector.y:.3f}) | "
                f"true_home={math.hypot(rover.x, rover.y):.3f} m"
            )

        step_collision = False
        for ox, oy, radius in obstacles:
            center_distance = point_segment_distance(
                ox, oy, old_x, old_y, rover.x, rover.y
            )
            clearance = center_distance - radius - ROVER_RADIUS
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0:
                step_collision = True

        if step_collision:
            collision_steps += 1

        # Rover declared arrival (stopped in RETURN_HOME mode)
        if (
            step >= RETURN_STEP
            and rover.mode == "RETURN_HOME"
            and cmd.speed == 0.0
            and cmd.turn_rate == 0.0
        ):
            stopped_step = step + 1
            break

    final_distance = math.hypot(rover.x, rover.y)
    arrived_005 = final_distance <= HOME_RADIUS
    arrived_025 = final_distance <= PHYSICAL_HOME_RADIUS

    if minimum_clearance == float("inf"):
        minimum_clearance = None

    return {
        "name": name,
        "obstacles": [
            {"x": ox, "y": oy, "radius": radius}
            for ox, oy, radius in obstacles
        ],
        "obstacle_count": len(obstacles),
        "collision_steps": collision_steps,
        "arrival": arrived_005,
        "arrival_025m": arrived_025,
        "stopped_step": stopped_step,
        "final_position_m": {
            "x": round(rover.x, 3),
            "y": round(rover.y, 3),
        },
        "estimated_position_m": {
            "x": round(rover.home_vector.x, 3),
            "y": round(rover.home_vector.y, 3),
        },
        "final_heading_rad": round(rover.heading, 3),
        "final_distance_m": round(final_distance, 3),
        "return_start_distance_m": (
            round(return_start_distance, 3)
            if return_start_distance is not None
            else None
        ),
        "minimum_clearance_m": (
            round(minimum_clearance, 3)
            if minimum_clearance is not None
            else None
        ),
        "final_mode": str(rover.mode),
        "avoiding_obstacle": getattr(rover, "avoiding_obstacle", None),
        "avoidance_steps": getattr(rover, "avoidance_steps", None),
    }


def main():
    all_scenarios = dict(SCENARIOS)
    all_scenarios.update(generate_extra_scenarios())

    results = []
    for name, obstacles in all_scenarios.items():
        result = run_scenario(name, obstacles, use_ground_truth=False)
        results.append(result)

    total = len(results)
    arrivals_005 = sum(r["arrival"] for r in results)
    arrivals_025 = sum(r["arrival_025m"] for r in results)
    collision_scenarios = sum(r["collision_steps"] > 0 for r in results)

    print("\n=== ESTIMATED-STATE BENCHMARK (NOISE OFF) ===")
    print(f"Scenarios: {total}")
    print(f"Arrivals (<= 0.05 m): {arrivals_005}/{total} ({100.0 * arrivals_005 / total:.1f}%)")
    print(f"Arrivals (<= 0.25 m): {arrivals_025}/{total} ({100.0 * arrivals_025 / total:.1f}%)")
    print(f"Scenarios with collisions: {collision_scenarios}")

    output_path = Path("docs") / "evaluation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()