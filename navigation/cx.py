from dataclasses import dataclass
import math
import numpy as np

from navigation.heading import normalize_angle


@dataclass
class CXOutput:
    """Decoded Central Complex state."""
    epg_bump: np.ndarray          # (8,) normalized EPG compass activity [0, 1]
    cpu4_memory: np.ndarray       # (8,) CPU4 column accumulator values
    decoded_heading_rad: float    # decoded compass heading [-pi, pi)
    home_heading_rad: float       # decoded direction toward home [-pi, pi)
    home_distance_m: float        # decoded distance from home (amplitude)
    displacement_xy: tuple[float, float]  # decoded (x, y) offset from home


class CentralComplex:
    """
    8-column Drosophila Central Complex (EPG compass + CPU4 path-integration memory).

    - EPG neurons maintain a localized cosine activity bump on an 8-column ring
      shifted continuously by angular velocity (gyro).
    - CPU4 neurons integrate forward speed modulated by the EPG heading bump
      across all 8 preferred directions.
    - Population-vector decoding recovers the outbound displacement vector,
      home distance (amplitude), and homeward bearing (phase).
    """

    NUM_COLUMNS = 8

    def __init__(
        self,
        initial_heading_rad: float = 0.0,
        memory_leak: float = 0.0,
    ) -> None:
        if not (0.0 <= memory_leak < 1.0):
            raise ValueError("memory_leak must be in [0.0, 1.0)")

        self.memory_leak = memory_leak
        self.preferred_angles = np.linspace(
            0.0, 2.0 * math.pi, self.NUM_COLUMNS, endpoint=False
        )
        self._cos_basis = np.cos(self.preferred_angles)
        self._sin_basis = np.sin(self.preferred_angles)

        # Internal ring phase (shifted by angular velocity)
        self._bump_phase = normalize_angle(initial_heading_rad)
        self.epg = self._compute_epg_bump(self._bump_phase)

        # CPU4 accumulator across 8 columns
        self.cpu4 = np.zeros(self.NUM_COLUMNS, dtype=np.float64)

    def _compute_epg_bump(self, phase: float) -> np.ndarray:
        """Cosine ring-attractor bump in [0, 1] peaked at `phase`."""
        return 0.5 * (1.0 + np.cos(self.preferred_angles - phase))

    def reset_home(self) -> None:
        """Zero CPU4 home-vector memory upon confirmed arrival at nest."""
        self.cpu4.fill(0.0)

    def reset_heading(self, heading_rad: float) -> None:
        """Hard-align EPG compass bump to a known or visually matched heading."""
        self._bump_phase = normalize_angle(heading_rad)
        self.epg = self._compute_epg_bump(self._bump_phase)

    def blend_visual_reset(
        self,
        target_displacement_xy: tuple[float, float],
        weight: float = 0.5,
        target_heading_rad: float | None = None,
    ) -> None:
        """
        Hook for P2 Task 2.6 (Visual Reset): blend or overwrite CPU4 memory
        toward a stored snapshot's CX displacement vector.
        """
        if not (0.0 <= weight <= 1.0):
            raise ValueError("weight must be in [0.0, 1.0]")

        if target_heading_rad is not None:
            err = normalize_angle(target_heading_rad - self._bump_phase)
            self._bump_phase = normalize_angle(self._bump_phase + weight * err)
            self.epg = self._compute_epg_bump(self._bump_phase)

        tx, ty = target_displacement_xy
        # Project target (x, y) onto the 8 column basis:
        # Since epg_k = 0.5 * (1 + cos(theta_k - phi)), the zero-mean directional
        # component is 0.5 * cos(theta_k - phi), and sum_k cos(theta_k - phi) cos(theta_k) = 4 cos(phi).
        # Hence CPU4_k = 0.5 * (tx * cos_k + ty * sin_k) decodes back to (tx, ty) with scale 2.0.
        target_cpu4 = 0.5 * (tx * self._cos_basis + ty * self._sin_basis)
        self.cpu4 = (1.0 - weight) * self.cpu4 + weight * target_cpu4

    def update(
        self,
        yaw_rate_rad_s: float,
        speed_m_s: float,
        dt: float,
    ) -> CXOutput:
        """Advance EPG compass bump and integrate CPU4 home memory by one timestep."""
        if dt < 0.0:
            raise ValueError("dt must be non-negative")

        # 1. Slide EPG heading bump via angular velocity
        self._bump_phase = normalize_angle(
            self._bump_phase + yaw_rate_rad_s * dt
        )
        self.epg = self._compute_epg_bump(self._bump_phase)

        # 2. Integrate speed * EPG activity across the 8 CPU4 columns
        if self.memory_leak > 0.0:
            self.cpu4 *= (1.0 - self.memory_leak) ** dt

        self.cpu4 += speed_m_s * self.epg * dt

        return self.decode()

    def decode(self) -> CXOutput:
        """Decode compass heading and home vector (phase & amplitude) from EPG & CPU4."""
        # Decode EPG compass phase
        epg_x = float(np.dot(self.epg, self._cos_basis))
        epg_y = float(np.dot(self.epg, self._sin_basis))
        decoded_heading = normalize_angle(math.atan2(epg_y, epg_x))

        # Decode CPU4 outbound displacement vector:
        # sum_{k=0..7} epg_k * cos(theta_k) = 0.5 * sum cos(theta_k - phi) cos(theta_k) = 2 * cos(phi)
        # Dividing by 2.0 recovers exact metric displacement in meters.
        disp_x = float(np.dot(self.cpu4, self._cos_basis)) / 2.0
        disp_y = float(np.dot(self.cpu4, self._sin_basis)) / 2.0

        home_distance = math.hypot(disp_x, disp_y)
        if math.isclose(disp_x, 0.0, abs_tol=1e-9) and math.isclose(
            disp_y, 0.0, abs_tol=1e-9
        ):
            home_heading = 0.0
        else:
            home_heading = normalize_angle(math.atan2(-disp_y, -disp_x))

        return CXOutput(
            epg_bump=self.epg.copy(),
            cpu4_memory=self.cpu4.copy(),
            decoded_heading_rad=decoded_heading,
            home_heading_rad=home_heading,
            home_distance_m=home_distance,
            displacement_xy=(disp_x, disp_y),
        )