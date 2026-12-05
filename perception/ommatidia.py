"""Layer A (Fly Eye) front-end: ommatidial downsampling and brightness normalisation.

Models the compound eye's coarse spatial sampling (~8x16 ommatidia across a ~60 deg
forward field of view) and lamina monopolar cell (LMC) contrast adaptation so
downstream optic-flow, looming, snapshot, and mushroom-body modules receive
deterministic, illumination-invariant receptor grids.
"""

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


@dataclass(frozen=True)
class OmmatidiaConfig:
    """Configuration for the compound-eye ommatidial encoder."""

    rows: int = 8
    cols: int = 16
    normalize_mode: Literal["zscore", "divisive", "minmax"] = "zscore"
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.rows < 2 or self.cols < 2 or self.cols % 2 != 0:
            raise ValueError(
                f"Ommatidia grid must be >=2x2 with even cols for L/R split, got {self.rows}x{self.cols}"
            )
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")


@dataclass(frozen=True)
class OmmatidiaFrame:
    """Processed compound-eye view split into left and right hemifields."""

    grid: np.ndarray            # (rows, cols) float64 normalised ommatidia activations
    left_hemifield: np.ndarray  # (rows, cols // 2) float64 left visual field
    right_hemifield: np.ndarray # (rows, cols // 2) float64 right visual field
    flat: np.ndarray            # (rows * cols,) float64 flattened receptor vector
    mean_luminance: float       # pre-normalisation mean intensity in [0, 1]
    t_ms: int                   # sensor packet timestamp in milliseconds


def _downsample_area(image: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Deterministically bin-average a 2D grayscale image onto a (rows, cols) lattice."""
    h, w = image.shape
    if h == rows and w == cols:
        return image.copy()

    # Exact block averaging when dimensions divide evenly (fast path).
    if h % rows == 0 and w % cols == 0:
        rh = h // rows
        rw = w // cols
        return image.reshape(rows, rh, cols, rw).mean(axis=(1, 3))

    # General deterministic partition for arbitrary HxW resolutions.
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    out = np.empty((rows, cols), dtype=np.float64)
    for r in range(rows):
        r0, r1 = row_edges[r], max(row_edges[r] + 1, row_edges[r + 1])
        r1 = min(r1, h)
        for c in range(cols):
            c0, c1 = col_edges[c], max(col_edges[c] + 1, col_edges[c + 1])
            c1 = min(c1, w)
            out[r, c] = image[r0:r1, c0:c1].mean()
    return out


def _normalize_contrast(
    grid: np.ndarray,
    mode: Literal["zscore", "divisive", "minmax"],
    eps: float,
) -> np.ndarray:
    """Normalize brightness/contrast so uniform illumination shifts cancel out."""
    if mode == "zscore":
        std = float(np.std(grid))
        if std < eps:
            # Uniform frame carries zero spatial contrast.
            return np.zeros_like(grid, dtype=np.float64)
        return (grid - float(np.mean(grid))) / std

    if mode == "divisive":
        mean = float(np.mean(grid))
        denom = max(abs(mean), eps)
        return (grid - mean) / denom

    if mode == "minmax":
        g_min = float(np.min(grid))
        g_max = float(np.max(grid))
        span = g_max - g_min
        if span < eps:
            return np.zeros_like(grid, dtype=np.float64)
        return (grid - g_min) / span

    raise ValueError(f"Unknown normalize_mode: {mode}")


class OmmatidiaEncoder:
    """Stateless, deterministic compound-eye downsampler and normalizer."""

    def __init__(self, config: Optional[OmmatidiaConfig] = None) -> None:
        self.config = config or OmmatidiaConfig()

    def encode(
        self,
        frame: Optional[np.ndarray],
        t_ms: int = 0,
    ) -> Optional[OmmatidiaFrame]:
        """Convert a raw grayscale SensorPacket.frame (HxW uint8/float) to OmmatidiaFrame.

        Returns None when `frame` is None (e.g., between ~10 Hz camera ticks).
        """
        if frame is None:
            return None

        arr = np.asarray(frame)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale frame, got shape {arr.shape}")
        if arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError(f"Frame too small for ommatidial sampling: {arr.shape}")

        # Scale uint8 [0, 255] into [0.0, 1.0]; preserve already-normalized float inputs.
        if np.issubdtype(arr.dtype, np.integer):
            img = arr.astype(np.float64) / 255.0
        else:
            img = arr.astype(np.float64)
            if float(np.max(img)) > 1.0 + 1e-6:
                img = img / 255.0

        mean_lum = float(np.mean(img))
        downsampled = _downsample_area(img, self.config.rows, self.config.cols)
        norm_grid = _normalize_contrast(
            downsampled,
            mode=self.config.normalize_mode,
            eps=self.config.eps,
        )

        # Ensure returned arrays are read-only safe copies for downstream consumers.
        mid = self.config.cols // 2
        left = norm_grid[:, :mid].copy()
        right = norm_grid[:, mid:].copy()
        flat = norm_grid.reshape(-1).copy()

        return OmmatidiaFrame(
            grid=norm_grid,
            left_hemifield=left,
            right_hemifield=right,
            flat=flat,
            mean_luminance=mean_lum,
            t_ms=t_ms,
        )
