"""Perception package: legacy rangefinder helper plus Layer A & Layer C modules."""

from perception.flow import FlowConfig, FlowEstimate, OpticFlowEstimator
from perception.looming import (
    LoomingConfig,
    LoomingDetector,
    LoomingReflex,
    LoomingState,
    ReflexAdvisory,
)
from perception.ommatidia import OmmatidiaConfig, OmmatidiaEncoder, OmmatidiaFrame
from perception.snapshots import (
    SnapshotConfig,
    SnapshotEdge,
    SnapshotGraph,
    SnapshotMatch,
    SnapshotNode,
    align_ommatidia_view,
    view_similarity,
)
from perception.vision import SensorReading, obstacle_detected

__all__ = [
    "SensorReading",
    "obstacle_detected",
    "OmmatidiaConfig",
    "OmmatidiaEncoder",
    "OmmatidiaFrame",
    "FlowConfig",
    "FlowEstimate",
    "OpticFlowEstimator",
    "LoomingConfig",
    "LoomingDetector",
    "LoomingReflex",
    "LoomingState",
    "ReflexAdvisory",
    "SnapshotConfig",
    "SnapshotEdge",
    "SnapshotGraph",
    "SnapshotMatch",
    "SnapshotNode",
    "align_ommatidia_view",
    "view_similarity",
]
