import ast
from pathlib import Path

import numpy as np

from learning.connectome_reflex import ConnectomeReflex, ConnectomeReflexConfig
from perception.flow import FlowConfig, OpticFlowEstimator
from perception.ommatidia import OmmatidiaEncoder
from tests.perception.test_looming_reflex import (
    _render_approaching_wall_frame,
    _render_clear_yaw_frame,
)


def test_dnp01_fires_on_approaching_obstacle_and_silences_when_ablated():
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    intact = ConnectomeReflex(ConnectomeReflexConfig(dnp01_ablated=False))
    ablated = ConnectomeReflex(ConnectomeReflexConfig(dnp01_ablated=True))

    flow_ab = OpticFlowEstimator(FlowConfig(method="lk"))
    triggered_intact = False
    triggered_ablated = False

    distance = 2.0
    for step in range(40):
        raw = _render_approaching_wall_frame(distance, lateral_offset_m=0.05)
        omm = enc.encode(raw, t_ms=step * 100)
        adv_in = intact.step(flow_est.update(omm), omm)
        adv_ab = ablated.step(flow_ab.update(omm), omm)

        if adv_in.triggered:
            triggered_intact = True
            assert not adv_in.lesioned
            assert adv_in.reverse_cmd < 0.0
        if adv_ab.triggered:
            triggered_ablated = True
        assert adv_ab.lesioned
        assert adv_ab.reverse_cmd == 0.0 and adv_ab.turn_cmd == 0.0
        distance -= 0.45 * 0.1

    assert triggered_intact
    assert not triggered_ablated


def test_dnp01_rejects_pure_yaw_rotation():
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    reflex = ConnectomeReflex()

    false_positives = 0
    yaw = 0.0
    for step in range(80):
        omm = enc.encode(_render_clear_yaw_frame(yaw), t_ms=step * 100)
        adv = reflex.step(flow_est.update(omm), omm)
        if adv.triggered:
            false_positives += 1
        yaw += 0.6 * 0.1

    assert (false_positives / 80.0) < 0.05


def test_connectome_reflex_has_no_ground_truth_imports():
    path = Path(__file__).resolve().parents[2] / "learning" / "connectome_reflex.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("simulation.world")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("simulation.world")
