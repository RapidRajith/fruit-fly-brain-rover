"""Layer C visual reset and familiarity-based route following (Task 2.6).

Compares current ommatidial views against the topological SnapshotGraph across
small candidate heading shifts (mental-rotation / Infomax-style familiarity scan):
  1. Visual Reset: A high-confidence match blends or overwrites P1's drifted
     CPU4 / HomeVector estimate with the matched node's stored vector, gated by
     a cooldown to prevent oscillation.
  2. Route Following: Picks the angular offset maximizing visual familiarity to
     emit a bounded `route_turn_bias` back toward familiar terrain.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from navigation.cx import CentralComplex
from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from perception.ommatidia import OmmatidiaFrame
from perception.snapshots import (
    SnapshotGraph,
    SnapshotNode,
    align_ommatidia_view,
    view_similarity,
)


@dataclass(frozen=True)
class FamiliarityConfig:
    """Configuration for visual reset and rotational familiarity scanning."""

    reset_threshold: float = 0.85     # similarity >= threshold triggers CPU4 reset
    route_threshold: float = 0.50     # minimum familiarity to emit route_turn_bias
    blend_alpha: float = 0.70         # 1.0 = hard overwrite, <1.0 = weighted blend
    cooldown_steps: int = 15          # minimum steps between consecutive resets
    scan_offsets_rad: tuple[float, ...] = (-0.35, -0.175, 0.0, 0.175, 0.35)
    turn_gain: float = 1.5            # proportional gain from offset (rad) to [-1, 1]
    infomax_weight: float = 0.20      # weight of secondary neighborhood support in scan

    def __post_init__(self) -> None:
        if not 0.0 <= self.reset_threshold <= 1.0:
            raise ValueError("reset_threshold must be in [0.0, 1.0]")
        if not 0.0 <= self.route_threshold <= 1.0:
            raise ValueError("route_threshold must be in [0.0, 1.0]")
        if not 0.0 < self.blend_alpha <= 1.0:
            raise ValueError("blend_alpha must be in (0.0, 1.0]")
        if self.cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")
        if not self.scan_offsets_rad:
            raise ValueError("scan_offsets_rad must be non-empty")


@dataclass(frozen=True)
class VisualResetResult:
    """Output of visual familiarity evaluation for one step."""

    best_familiarity: float
    matched_node_id: Optional[int]
    should_reset: bool
    reset_cpu4_vector: Optional[tuple[float, float]]
    estimated_heading_offset_rad: float
    route_turn_bias: float


class VisualFamiliarityController:
    """Evaluates visual familiarity against a SnapshotGraph and triggers CPU4 resets."""

    def __init__(self, config: Optional[FamiliarityConfig] = None) -> None:
        self.config = config or FamiliarityConfig()
        self._cooldown = 0

    def reset(self) -> None:
        """Reset internal anti-oscillation cooldown."""
        self._cooldown = 0

    @staticmethod
    def _empty_result() -> VisualResetResult:
        return VisualResetResult(
            best_familiarity=0.0,
            matched_node_id=None,
            should_reset=False,
            reset_cpu4_vector=None,
            estimated_heading_offset_rad=0.0,
            route_turn_bias=0.0,
        )

    def _scan_offset_familiarity(
        self,
        grid: np.ndarray,
        graph: SnapshotGraph,
        candidate_heading_rad: float,
    ) -> tuple[float, Optional[SnapshotNode], float]:
        """Compute peak and Infomax-blended familiarity at one candidate heading."""
        sims: list[float] = []
        best_node: Optional[SnapshotNode] = None
        best_sim = 0.0

        for node in graph.nodes:
            aligned, mask = align_ommatidia_view(
                grid=grid,
                source_heading_rad=candidate_heading_rad,
                target_heading_rad=node.heading_rad,
                fov_rad=graph.config.fov_rad,
            )
            sim, has_contrast = view_similarity(
                aligned,
                node.grid,
                valid_mask=mask,
                min_overlap_cols=graph.config.min_overlap_cols,
                contrast_eps=graph.config.contrast_eps,
            )
            if has_contrast:
                sims.append(sim)
                if sim > best_sim:
                    best_sim = sim
                    best_node = node

        if not sims:
            return 0.0, None, 0.0

        # Blend peak match with top-3 neighborhood support for smooth route-following peaks.
        top_k = sorted(sims, reverse=True)[: min(3, len(sims))]
        neighborhood_mean = float(sum(top_k) / len(top_k))
        w = self.config.infomax_weight
        scan_score = (1.0 - w) * best_sim + w * neighborhood_mean
        return best_sim, best_node, scan_score

    def evaluate(
        self,
        ommatidia: Optional[OmmatidiaFrame],
        graph: SnapshotGraph,
        est_heading_rad: float,
        current_cpu4: tuple[float, float],
    ) -> VisualResetResult:
        """Score visual familiarity across rotational offsets and emit reset/turn outputs."""
        on_cooldown = self._cooldown > 0
        if on_cooldown:
            self._cooldown -= 1

        if ommatidia is None or graph.node_count == 0:
            return self._empty_result()

        if float(np.linalg.norm(ommatidia.grid)) < graph.config.contrast_eps:
            return self._empty_result()

        best_scan_score = -1.0
        best_offset = 0.0
        best_node_at_best_offset: Optional[SnapshotNode] = None
        best_node_sim = 0.0

        # Mental rotation scan across candidate offsets around estimated heading.
        for delta in self.config.scan_offsets_rad:
            cand_heading = normalize_angle(est_heading_rad + delta)
            peak_sim, peak_node, scan_score = self._scan_offset_familiarity(
                grid=ommatidia.grid,
                graph=graph,
                candidate_heading_rad=cand_heading,
            )
            if peak_node is not None and scan_score > best_scan_score:
                best_scan_score = scan_score
                best_offset = delta
                best_node_at_best_offset = peak_node
                best_node_sim = peak_sim

        if best_node_at_best_offset is None:
            return self._empty_result()

        # Route-following turn bias steers from the visually corrected heading
        # (est_heading_rad + best_offset) back toward the matched route node's heading.
        if best_node_sim >= self.config.route_threshold:
            corrected_heading = normalize_angle(est_heading_rad + best_offset)
            heading_err = normalize_angle(
                best_node_at_best_offset.heading_rad - corrected_heading
            )
            route_turn_bias = float(
                np.clip(self.config.turn_gain * heading_err, -1.0, 1.0)
            )
        else:
            route_turn_bias = 0.0

        should_reset = False
        reset_cpu4: Optional[tuple[float, float]] = None
        if best_node_sim >= self.config.reset_threshold and not on_cooldown:
            alpha = self.config.blend_alpha
            target_x, target_y = best_node_at_best_offset.cpu4_vector
            new_x = alpha * target_x + (1.0 - alpha) * float(current_cpu4[0])
            new_y = alpha * target_y + (1.0 - alpha) * float(current_cpu4[1])
            reset_cpu4 = (new_x, new_y)
            should_reset = True
            self._cooldown = self.config.cooldown_steps

        return VisualResetResult(
            best_familiarity=best_node_sim,
            matched_node_id=best_node_at_best_offset.node_id,
            should_reset=should_reset,
            reset_cpu4_vector=reset_cpu4,
            estimated_heading_offset_rad=best_offset,
            route_turn_bias=route_turn_bias,
        )


def apply_cpu4_reset(home_vector: HomeVector, result: VisualResetResult) -> bool:
    """Apply a triggered VisualResetResult to P1's HomeVector in place."""
    if not result.should_reset or result.reset_cpu4_vector is None:
        return False
    home_vector.x, home_vector.y = result.reset_cpu4_vector
    return True


def apply_cx_visual_reset(
    cx: CentralComplex,
    result: VisualResetResult,
    *,
    apply_heading: bool = True,
) -> bool:
    """Apply a triggered VisualResetResult directly to P1's CentralComplex (EPG + CPU4)."""
    if not result.should_reset or result.reset_cpu4_vector is None:
        return False

    target_heading: Optional[float] = None
    if apply_heading and abs(result.estimated_heading_offset_rad) > 1e-9:
        cur_heading = cx.decode().decoded_heading_rad
        target_heading = normalize_angle(
            cur_heading + result.estimated_heading_offset_rad
        )

    # result.reset_cpu4_vector is already blended by FamiliarityConfig.blend_alpha,
    # so pass weight=1.0 to set CPU4 without double-attenuating.
    cx.blend_visual_reset(
        target_displacement_xy=result.reset_cpu4_vector,
        weight=1.0,
        target_heading_rad=target_heading,
    )
    return True
