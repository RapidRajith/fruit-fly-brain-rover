"""Perception package: legacy rangefinder helper plus Layer A Fly Eye modules."""

from perception.flow import FlowConfig, FlowEstimate, OpticFlowEstimator
from perception.looming import (
    LoomingConfig,
    LoomingDetector,
    LoomingReflex,
    LoomingState,
    ReflexAdvisory,
)
from perception.ommatidia import OmmatidiaConfig, OmmatidiaEncoder, OmmatidiaFrame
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
]
