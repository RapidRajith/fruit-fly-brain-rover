import math
import random

from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from safety.governor import MotionCommand


class Rover:
    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        use_ground_truth: bool = False,
        gyro_bias: float = 0.0,
        gyro_noise_std: float = 0.0,
        speed_noise_std: float = 0.0,
        seed: int = 42,
    ):
        # True pose (simulator internal state — hidden from brain when use_ground_truth=False)
        self.x = x
        self.y = y
        self.heading = heading

        # Brain's estimated state (starts at local origin [0, 0, initial_heading])
        self.use_ground_truth = use_ground_truth
        self.est_heading = heading
        self.home_vector = HomeVector()
        self.mode = "EXPLORE"

        # Sensor noise / drift parameters for Experiment E0
        self.gyro_bias = gyro_bias
        self.gyro_noise_std = gyro_noise_std
        self.speed_noise_std = speed_noise_std
        self._rng = random.Random(seed)

        # Obstacle avoidance state.
        self.avoiding_obstacle = False
        self.homing_detour = False
        self.turn_direction = 1.0
        self.avoidance_steps = 0
        self.clear_steps = 0

        self.obstacle_threshold = 0.8
        self.clearance_threshold = 1.2
        self.turn_rate = 1.5
        self.heading_tolerance = 0.12
        self.home_radius = 0.05

        self.max_avoidance_steps = 50
        self.avoidance_turn_steps = 8
        self.avoidance_forward_speed = 0.25
        self.avoidance_forward_threshold = 0.75
        self.required_clear_steps = 5

        # Exploration heading restoration.
        self.exploration_heading = self._belief_heading()
        self.restore_exploration_heading = False

        # Recovery state.
        self.recovering = False
        self.recovery_steps = 0
        self.max_recovery_steps = 30
        self.recovery_clearance = 1.2
        self.recovery_turn_steps = 0
        self.max_recovery_turn_steps = 24
        self.recovery_forward_steps = 0
        self.max_recovery_forward_steps = 5

        # Progress tracking (using estimated displacement when ground truth is off).
        self.last_position = self._belief_position()
        self.no_progress_steps = 0
        self.progress_epsilon = 0.001

        # Near-home approach settings.
        self.home_approach_radius = 0.6
        self.home_approach_threshold = 0.25

    def _belief_heading(self) -> float:
        return self.heading if self.use_ground_truth else self.est_heading

    def _belief_position(self) -> tuple[float, float]:
        if self.use_ground_truth:
            return (self.x, self.y)
        return (self.home_vector.x, self.home_vector.y)

    def _estimated_distance_home(self) -> float:
        if self.use_ground_truth:
            return math.hypot(self.x, self.y)
        return self.home_vector.distance_from_home()

    def return_home(self):
        self.mode = "RETURN_HOME"
        self.restore_exploration_heading = False

    def _distance_at_heading(self, world, world_heading):
        obstacle = world.front_obstacle(
            self.x,
            self.y,
            world_heading,
        )

        if obstacle is None:
            return world.max_sensor_range

        return obstacle["distance"]

    def _choose_turn_direction(self, world):
        # Sensor rays are cast relative to the physical rover body in the simulator
        left_heading = normalize_angle(
            self.heading + math.radians(45)
        )
        right_heading = normalize_angle(
            self.heading - math.radians(45)
        )

        left_clearance = self._distance_at_heading(
            world, left_heading
        )
        right_clearance = self._distance_at_heading(
            world, right_heading
        )

        if left_clearance > right_clearance:
            return 1.0

        if right_clearance > left_clearance:
            return -1.0

        return self.turn_direction

    def _home_heading(self) -> float:
        if self.use_ground_truth:
            return math.atan2(-self.y, -self.x)
        return self.home_vector.direction_home()

    def _home_sensor_heading(self) -> float:
        """Convert the brain's desired home heading into the simulator ray angle."""
        if self.use_ground_truth:
            return self._home_heading()
        # Relative turn angle from brain's current belief heading to its believed home direction
        relative_home_angle = normalize_angle(
            self._home_heading() - self.est_heading
        )
        return normalize_angle(self.heading + relative_home_angle)

    def _clear_toward_home(self, world):
        distance = self._distance_at_heading(
            world, self._home_sensor_heading()
        )
        return distance >= self.home_approach_threshold

    def _home_route_clear(self, world):
        """Check whether the believed homeward route has enough clearance."""
        distance = self._distance_at_heading(
            world, self._home_sensor_heading()
        )
        return distance >= self.clearance_threshold

    def _integrate(self, command, dt):
        # 1. Ground-truth kinematics (simulator physics only)
        self.heading = normalize_angle(
            self.heading + command.turn_rate * dt
        )
        self.x += command.speed * math.cos(self.heading) * dt
        self.y += command.speed * math.sin(self.heading) * dt

        # 2. Noisy sensor measurements & path integration (what the brain sees)
        measured_turn_rate = (
            command.turn_rate
            + self.gyro_bias
            + (
                self._rng.gauss(0.0, self.gyro_noise_std)
                if self.gyro_noise_std > 0.0
                else 0.0
            )
        )
        measured_speed = max(
            0.0,
            command.speed
            + (
                self._rng.gauss(0.0, self.speed_noise_std)
                if self.speed_noise_std > 0.0
                else 0.0
            ),
        )

        self.est_heading = normalize_angle(
            self.est_heading + measured_turn_rate * dt
        )
        self.home_vector.update(
            self.est_heading,
            measured_speed,
            dt,
        )

    def _update_progress(self):
        current_position = self._belief_position()

        movement = math.hypot(
            current_position[0] - self.last_position[0],
            current_position[1] - self.last_position[1],
        )

        if movement < self.progress_epsilon:
            self.no_progress_steps += 1
        else:
            self.no_progress_steps = 0

        self.last_position = current_position

    def _execute(self, command, dt, obstacle):
        self._integrate(command, dt)
        self._update_progress()
        return obstacle, command

    def _start_recovery(self, world):
        self.avoiding_obstacle = False
        self.avoidance_steps = 0
        self.clear_steps = 0

        self.recovering = True
        self.recovery_steps = 0
        self.recovery_turn_steps = 0
        self.recovery_forward_steps = 0

        self.turn_direction = self._choose_turn_direction(world)

    def _finish_recovery(self):
        self.recovering = False
        self.recovery_steps = 0
        self.recovery_turn_steps = 0
        self.recovery_forward_steps = 0

        self.avoiding_obstacle = False
        self.avoidance_steps = 0
        self.clear_steps = 0

    def step(self, world, dt=0.1):
        if dt <= 0:
            raise ValueError("dt must be positive")

        belief_heading = self._belief_heading()
        distance_home = self._estimated_distance_home()

        # Stop after believing it has reached home.
        if (
            self.mode == "RETURN_HOME"
            and distance_home <= self.home_radius
        ):
            self._finish_recovery()
            self.homing_detour = False
            return None, MotionCommand(0.0, 0.0)

        obstacle = world.front_obstacle(
            self.x,
            self.y,
            self.heading,
        )

        obstacle_distance = (
            obstacle["distance"]
            if obstacle is not None
            else world.max_sensor_range
        )

        # --------------------------------------------------
        # Recovery state machine.
        # --------------------------------------------------
        if self.recovering:
            self.recovery_steps += 1

            if obstacle_distance >= self.recovery_clearance:
                self.recovery_forward_steps += 1

                command = MotionCommand(
                    self.avoidance_forward_speed,
                    0.0,
                )

                if (
                    self.recovery_forward_steps
                    >= self.max_recovery_forward_steps
                ):
                    self._finish_recovery()

                return self._execute(command, dt, obstacle)

            self.recovery_forward_steps = 0
            self.recovery_turn_steps += 1

            if (
                self.recovery_turn_steps
                >= self.max_recovery_turn_steps
            ):
                self.turn_direction = self._choose_turn_direction(
                    world
                )
                self.recovery_turn_steps = 0

            command = MotionCommand(
                0.0,
                self.turn_direction * self.turn_rate,
            )
            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Near-home direct approach.
        # --------------------------------------------------
        near_home = (
            self.mode == "RETURN_HOME"
            and distance_home <= self.home_approach_radius
        )

        if (
            near_home
            and self._clear_toward_home(world)
            and not self.homing_detour
        ):
            self.avoiding_obstacle = False
            self.avoidance_steps = 0
            self.clear_steps = 0

            target_heading = self._home_heading()
            heading_error = normalize_angle(
                target_heading - belief_heading
            )

            if abs(heading_error) > self.heading_tolerance:
                command = MotionCommand(
                    0.0,
                    math.copysign(
                        self.turn_rate,
                        heading_error,
                    ),
                )
            else:
                command = MotionCommand(0.35, 0.0)

            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Start obstacle avoidance.
        # --------------------------------------------------
        if (
            not self.avoiding_obstacle
            and obstacle_distance < self.obstacle_threshold
        ):
            self.avoiding_obstacle = True
            self.avoidance_steps = 0
            self.clear_steps = 0

            if (
                self.mode == "EXPLORE"
                and not self.restore_exploration_heading
            ):
                self.exploration_heading = belief_heading
                self.restore_exploration_heading = True

            if self.mode == "RETURN_HOME":
                self.homing_detour = True

            self.turn_direction = self._choose_turn_direction(
                world
            )

        # --------------------------------------------------
        # Active obstacle avoidance with clearance hysteresis.
        # --------------------------------------------------
        if self.avoiding_obstacle:
            self.avoidance_steps += 1

            if self.avoidance_steps >= self.max_avoidance_steps:
                self._start_recovery(world)

                command = MotionCommand(
                    0.0,
                    self.turn_direction * self.turn_rate,
                )
                return self._execute(command, dt, obstacle)

            if obstacle_distance >= self.clearance_threshold:
                self.clear_steps += 1

                command = MotionCommand(
                    self.avoidance_forward_speed,
                    0.0,
                )

                if self.clear_steps >= self.required_clear_steps:
                    self.avoiding_obstacle = False
                    self.avoidance_steps = 0
                    self.clear_steps = 0

                return self._execute(command, dt, obstacle)

            self.clear_steps = 0

            if self.avoidance_steps <= self.avoidance_turn_steps:
                command = MotionCommand(
                    0.0,
                    self.turn_direction * self.turn_rate,
                )

            elif (
                obstacle_distance
                >= self.avoidance_forward_threshold
            ):
                command = MotionCommand(
                    self.avoidance_forward_speed,
                    0.0,
                )

            else:
                command = MotionCommand(
                    0.0,
                    self.turn_direction * self.turn_rate,
                )

            return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Persistent homing detour.
        # --------------------------------------------------
        if self.homing_detour and self.mode == "RETURN_HOME":
            if self._home_route_clear(world):
                self.homing_detour = False
            else:
                if (
                    obstacle_distance
                    >= self.avoidance_forward_threshold
                ):
                    command = MotionCommand(
                        self.avoidance_forward_speed,
                        0.0,
                    )
                else:
                    command = MotionCommand(
                        0.0,
                        self.turn_direction * self.turn_rate,
                    )

                return self._execute(command, dt, obstacle)

        # --------------------------------------------------
        # Normal navigation.
        # --------------------------------------------------
        if self.mode == "RETURN_HOME":
            target_heading = self._home_heading()
            heading_error = normalize_angle(
                target_heading - belief_heading
            )

            if abs(heading_error) > self.heading_tolerance:
                command = MotionCommand(
                    0.0,
                    math.copysign(
                        self.turn_rate,
                        heading_error,
                    ),
                )
            else:
                command = MotionCommand(0.7, 0.0)

        else:
            if self.restore_exploration_heading:
                heading_error = normalize_angle(
                    self.exploration_heading - belief_heading
                )

                if abs(heading_error) > self.heading_tolerance:
                    command = MotionCommand(
                        0.0,
                        math.copysign(
                            self.turn_rate,
                            heading_error,
                        ),
                    )
                else:
                    self.restore_exploration_heading = False
                    command = MotionCommand(1.0, 0.0)
            else:
                command = MotionCommand(1.0, 0.0)

        return self._execute(command, dt, obstacle)