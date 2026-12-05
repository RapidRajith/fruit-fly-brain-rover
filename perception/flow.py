"""Layer A (Fly Eye) optic flow: T4/T5-style EMD and lattice Lucas-Kanade.

Computes per-ommatidium horizontal/vertical motion fields (u, v), pools them
into an HS-style (lobula plate tangential cell) global yaw rate estimate, and
generates a bounded optomotor yaw stabilization command.

Sign conventions (standard right-handed rover frame):
  - Positive yaw (+omega) rotates the rover left (CCW).
  - Turning left causes stationary world features to shift RIGHT (+c) in the
    forward camera image, yielding positive horizontal flow (u > 0).
  - Optomotor stabilization opposes measured rotation: cmd = -gain * yaw_rate.
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional

import numpy as np

from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class FlowConfig:
    """Configuration for ommatidial optic-flow estimation."""

    method: Literal["lk", "hr"] = "lk"
    fov_rad: float = math.radians(60.0)
    tau_s: float = 0.08                # temporal low-pass time constant for T4/T5 HR
    hr_yaw_gain: float = 1.0           # calibration scale for HR correlator -> rad/s
    lk_damping: float = 1e-2           # Tikhonov damping for 2D structure tensor
    lk_iterations: int = 3             # iterative refinement steps for sub/multi-pixel turns
    optomotor_gain: float = 0.5        # gain from yaw_rate (rad/s) to [-1, 1] yaw cmd
    max_dt_s: float = 0.5              # clamp stale intervals after frame drops

    def __post_init__(self) -> None:
        if self.fov_rad <= 0.0:
            raise ValueError("fov_rad must be positive")
        if self.tau_s <= 0.0 or self.max_dt_s <= 0.0:
            raise ValueError("tau_s and max_dt_s must be positive")
        if self.lk_damping <= 0.0 or self.lk_iterations < 1:
            raise ValueError("lk_damping must be positive and lk_iterations >= 1")


@dataclass(frozen=True)
class FlowEstimate:
    """Optic-flow field and HS-style yaw outputs for one camera frame."""

    u: np.ndarray                 # (rows, cols) horizontal flow (cols/s in LK, arb in HR)
    v: np.ndarray                 # (rows, cols) vertical flow (rows/s in LK, arb in HR)
    yaw_rate_rad_s: float         # HS-pooled horizontal angular velocity estimate
    optomotor_yaw_cmd: float      # bounded [-1, 1] stabilization yaw command
    left_flow: float              # mean horizontal flow in left hemifield
    right_flow: float             # mean horizontal flow in right hemifield
    valid: bool                   # False on first frame, None input, or non-positive dt


def _box_sum_3x3(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 edge-replicated box sum using NumPy slicing (no SciPy needed)."""
    padded = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    return (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    )


def _bilinear_sample(img: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Bilinearly sample 2D `img` at floating-point `(rr, cc)` coordinates."""
    h, w = img.shape
    r_clamped = np.clip(rr, 0.0, h - 1.0)
    c_clamped = np.clip(cc, 0.0, w - 1.0)

    r0 = np.floor(r_clamped).astype(int)
    c0 = np.floor(c_clamped).astype(int)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)

    dr = r_clamped - r0
    dc = c_clamped - c0

    return (
        (1.0 - dr) * (1.0 - dc) * img[r0, c0]
        + (1.0 - dr) * dc * img[r0, c1]
        + dr * (1.0 - dc) * img[r1, c0]
        + dr * dc * img[r1, c1]
    )


def _compute_lk_flow(
    prev: np.ndarray,
    cur: np.ndarray,
    dt_s: float,
    damping: float,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative 3x3-pooled Lucas-Kanade on the ommatidial lattice (units: cells/s)."""
    h, w = cur.shape
    base_r, base_c = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )

    # Spatial gradients of the reference frame (prev), averaged in a 3x3 neighborhood.
    iy, ix = np.gradient(prev)
    s_xx = _box_sum_3x3(ix * ix) + damping
    s_yy = _box_sum_3x3(iy * iy) + damping
    s_xy = _box_sum_3x3(ix * iy)
    det = s_xx * s_yy - s_xy * s_xy

    dx = np.zeros((h, w), dtype=np.float64)
    dy = np.zeros((h, w), dtype=np.float64)

    for _ in range(iterations):
        # Warp current frame backward by current displacement estimate (dx, dy).
        warped_cur = _bilinear_sample(cur, base_r + dy, base_c + dx)
        it = warped_cur - prev

        s_xt = _box_sum_3x3(ix * it)
        s_yt = _box_sum_3x3(iy * it)

        # Solve 2x2 normal equations; guard degenerate low-texture patches.
        safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
        step_x = np.where(np.abs(det) > 1e-12, (-s_yy * s_xt + s_xy * s_yt) / safe_det, 0.0)
        step_y = np.where(np.abs(det) > 1e-12, (s_xy * s_xt - s_xx * s_yt) / safe_det, 0.0)

        # Damp step updates slightly for stability on coarse 8x16 grids.
        dx = np.clip(dx + 0.85 * step_x, -w * 0.5, w * 0.5)
        dy = np.clip(dy + 0.85 * step_y, -h * 0.5, h * 0.5)

    return dx / dt_s, dy / dt_s


class OpticFlowEstimator:
    """Computes ommatidial optic flow, HS-style yaw rate, and optomotor command."""

    def __init__(self, config: Optional[FlowConfig] = None) -> None:
        self.config = config or FlowConfig()
        self._prev_grid: Optional[np.ndarray] = None
        self._lp_grid: Optional[np.ndarray] = None
        self._prev_t_ms: Optional[int] = None

    def reset(self) -> None:
        """Clear temporal filter history (e.g., on episode/scenario reset)."""
        self._prev_grid = None
        self._lp_grid = None
        self._prev_t_ms = None

    @staticmethod
    def _empty_estimate(rows: int = 8, cols: int = 16) -> FlowEstimate:
        zeros = np.zeros((rows, cols), dtype=np.float64)
        return FlowEstimate(
            u=zeros,
            v=zeros.copy(),
            yaw_rate_rad_s=0.0,
            optomotor_yaw_cmd=0.0,
            left_flow=0.0,
            right_flow=0.0,
            valid=False,
        )

    def update(
        self,
        frame: Optional[OmmatidiaFrame],
        dt_s: Optional[float] = None,
    ) -> FlowEstimate:
        """Estimate optic flow between consecutive OmmatidiaFrames.

        Provide explicit `dt_s` (seconds) or rely on `frame.t_ms` differences.
        """
        if frame is None:
            if self._prev_grid is not None:
                return self._empty_estimate(*self._prev_grid.shape)
            return self._empty_estimate()

        cur = frame.grid
        rows, cols = cur.shape

        # Resolve elapsed time dt_s cleanly.
        if dt_s is None:
            if self._prev_t_ms is None:
                self._prev_grid = cur.copy()
                self._lp_grid = cur.copy()
                self._prev_t_ms = frame.t_ms
                return self._empty_estimate(rows, cols)
            dt_s = (frame.t_ms - self._prev_t_ms) / 1000.0
            self._prev_t_ms = frame.t_ms
        else:
            self._prev_t_ms = frame.t_ms

        if self._prev_grid is None or self._prev_grid.shape != cur.shape:
            self._prev_grid = cur.copy()
            self._lp_grid = cur.copy()
            return self._empty_estimate(rows, cols)

        if dt_s <= 0.0:
            return self._empty_estimate(rows, cols)

        clamped_dt = min(dt_s, self.config.max_dt_s)

        if self.config.method == "lk":
            u, v = _compute_lk_flow(
                prev=self._prev_grid,
                cur=cur,
                dt_s=clamped_dt,
                damping=self.config.lk_damping,
                iterations=self.config.lk_iterations,
            )
            rad_per_col = self.config.fov_rad / float(cols)
            # Median across inner/all valid cells resists boundary artifacts during turns.
            yaw_rate = float(np.median(u)) * rad_per_col
        elif self.config.method == "hr":
            # T4/T5-style Hassenstein-Reichardt delay-and-correlate detector.
            lp_prev = self._lp_grid if self._lp_grid is not None else self._prev_grid
            alpha = clamped_dt / (self.config.tau_s + clamped_dt)

            emd_h = lp_prev[:, :-1] * cur[:, 1:] - cur[:, :-1] * lp_prev[:, 1:]
            emd_v = lp_prev[:-1, :] * cur[1:, :] - cur[:-1, :] * lp_prev[1:, :]

            u = np.zeros((rows, cols), dtype=np.float64)
            v = np.zeros((rows, cols), dtype=np.float64)
            u[:, :-1] += 0.5 * emd_h
            u[:, 1:] += 0.5 * emd_h
            v[:-1, :] += 0.5 * emd_v
            v[1:, :] += 0.5 * emd_v

            # Normalize by dt so response scales sensibly with angular rate.
            u /= clamped_dt
            v /= clamped_dt
            yaw_rate = float(np.mean(u)) * self.config.hr_yaw_gain
            self._lp_grid = (1.0 - alpha) * lp_prev + alpha * cur
        else:
            raise ValueError(f"Unknown flow method: {self.config.method}")

        self._prev_grid = cur.copy()

        mid = cols // 2
        left_flow = float(np.mean(u[:, :mid]))
        right_flow = float(np.mean(u[:, mid:]))
        optomotor_cmd = float(
            np.clip(-self.config.optomotor_gain * yaw_rate, -1.0, 1.0)
        )

        return FlowEstimate(
            u=u,
            v=v,
            yaw_rate_rad_s=yaw_rate,
            optomotor_yaw_cmd=optomotor_cmd,
            left_flow=left_flow,
            right_flow=right_flow,
            valid=True,
        )
