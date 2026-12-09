import ast
from dataclasses import fields
import math
from pathlib import Path

import numpy as np

from learning.dopamine import DopamineConfig, DopamineModulator, MBStepLog
from learning.kenyon import KenyonCellLayer, KenyonConfig
from learning.mbon import MBONConfig, MBONReadout
from navigation.mission import MissionConfig, MissionFSM, MissionState
from perception.ommatidia import OmmatidiaEncoder


def _make_cue_frame(center_col_frac: float, dark: bool = False, width: int = 160, height: int = 80) -> np.ndarray:
    """Create a synthetic textured cue placed at a horizontal fraction [0..1] of the FOV."""
    xs = np.linspace(0.0, 1.0, width)
    bg = np.full((height, width), 170.0, dtype=np.float64)
    # Smooth landmark stripe profile centered at center_col_frac
    bump = np.exp(-0.5 * ((xs - center_col_frac) / 0.08) ** 2)
    ripple = np.cos(8.0 * math.pi * (xs - center_col_frac))
    delta = (-110.0 if dark else 75.0) * bump * (0.6 + 0.4 * ripple)
    return np.clip(bg + delta[None, :], 0, 255).astype(np.uint8)


def test_kenyon_layer_2000_cells_5_percent_sparsity_and_determinism():
    enc = OmmatidiaEncoder()
    cfg = KenyonConfig(n_inputs=128, n_kcs=2000, connection_prob=0.05, active_fraction=0.05, seed=7)
    kc1 = KenyonCellLayer(cfg)
    kc2 = KenyonCellLayer(cfg)

    omm = enc.encode(_make_cue_frame(0.35), t_ms=0)
    st1 = kc1.encode(omm)
    st2 = kc2.encode(omm)

    assert kc1.weights.shape == (128, 2000)
    # Each KC column connects to ~5% of 128 inputs (~6 inputs)
    col_nnz = np.count_nonzero(kc1.weights, axis=0)
    assert np.all(col_nnz == round(128 * 0.05))

    # ~5% active KCs (~100 out of 2000) and deterministic across identical seeds
    assert st1.has_input
    assert st1.active_count <= 100 and st1.active_count >= 50
    assert math.isclose(st1.sparsity, st1.active_count / 2000.0, rel_tol=1e-9)
    assert np.allclose(st1.activity, st2.activity)

    # Blank / None frames yield zero KC activation
    assert kc1.encode(None).active_count == 0
    dark_omm = enc.encode(np.full((80, 160), 50, dtype=np.uint8), t_ms=10)
    assert kc1.encode(dark_omm).active_count == 0


def test_frozen_control_and_learning_produce_comparable_logs():
    """Acceptance 2.7: Frozen-weight control and learning run share exact log schema."""
    enc = OmmatidiaEncoder()
    kc = KenyonCellLayer(KenyonConfig(seed=11))
    omm = enc.encode(_make_cue_frame(0.5), t_ms=100)

    mbon_learn = MBONReadout(MBONConfig(learning_enabled=True))
    mbon_frozen = MBONReadout(MBONConfig(learning_enabled=False))
    da_learn = DopamineModulator(DopamineConfig(learning_rate=0.2))
    da_frozen = DopamineModulator(DopamineConfig(learning_rate=0.2))

    bias_l, kc_l = mbon_learn.evaluate(omm, kc)
    bias_f, kc_f = mbon_frozen.evaluate(omm, kc)

    log_l = da_learn.step(kc_l, mbon_learn, bias_l, food_found=True, t_ms=100)
    log_f = da_frozen.step(kc_f, mbon_frozen, bias_f, food_found=True, t_ms=100)

    assert type(log_l) is MBStepLog and type(log_f) is MBStepLog
    assert [f.name for f in fields(log_l)] == [f.name for f in fields(log_f)]
    assert log_l.kc_active_count == log_f.kc_active_count
    assert log_l.pam == log_f.pam > 0.0
    assert log_l.weight_delta_l2 > 0.0
    assert log_f.weight_delta_l2 == 0.0


def test_pam_reward_and_ppl1_punishment_shape_valence_and_turn_bias():
    enc = OmmatidiaEncoder()
    kc = KenyonCellLayer(KenyonConfig(seed=21))
    mbon = MBONReadout(MBONConfig(learning_enabled=True, turn_gain=2.5))
    da = DopamineModulator(DopamineConfig(learning_rate=0.25, trace_decay=0.8))

    # Train PAM reward on bright food cue centered ahead
    food_center = enc.encode(_make_cue_frame(0.5, dark=False), t_ms=0)
    for step in range(5):
        bias, kst = mbon.evaluate(food_center, kc)
        da.step(kst, mbon, bias, food_found=True, t_ms=step * 100)

    _, kst_food = mbon.evaluate(food_center, kc)
    _, _, val_food = mbon.valence(kst_food)
    assert val_food > 0.0

    # When food cue appears on the LEFT (col frac 0.35), turn_bias should steer LEFT (> 0)
    food_left = enc.encode(_make_cue_frame(0.375, dark=False), t_ms=600)
    bias_left, _ = mbon.evaluate(food_left, kc)
    assert bias_left.turn_bias > 0.0

    # Reset and train PPL1 punishment on dark obstacle cue centered ahead
    mbon.reset_weights()
    da.reset_trace()
    hazard_center = enc.encode(_make_cue_frame(0.5, dark=True), t_ms=700)
    for step in range(5):
        bias, kst = mbon.evaluate(hazard_center, kc)
        da.step(kst, mbon, bias, bumper=True, t_ms=700 + step * 100)

    _, kst_haz = mbon.evaluate(hazard_center, kc)
    _, _, val_haz = mbon.valence(kst_haz)
    assert val_haz < 0.0

    # When punished hazard appears on the LEFT (col frac 0.375), turn_bias steers RIGHT (< 0)
    hazard_left = enc.encode(_make_cue_frame(0.375, dark=True), t_ms=1300)
    bias_haz_left, _ = mbon.evaluate(hazard_left, kc)
    assert bias_haz_left.turn_bias < 0.0


def test_learning_modules_have_no_ground_truth_imports():
    learning_dir = Path(__file__).resolve().parents[2] / "learning"
    for py_file in learning_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("simulation.world")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("simulation.world")


def test_p1_mission_fsm_and_explore_mbon_hook_integration():
    """End-to-end integration: Ommatidia -> KC -> MBON -> MissionFSM/ExplorePolicy -> PAM/PPL1."""
    enc = OmmatidiaEncoder()
    kc = KenyonCellLayer(KenyonConfig(seed=33))
    mbon = MBONReadout(MBONConfig(learning_enabled=True))
    da = DopamineModulator(DopamineConfig(learning_rate=0.2))
    fsm = MissionFSM(MissionConfig(target_cycles=1))

    # Step 1-2: Explore with MBON bias hook; bumper triggers PPL1
    omm_obs = enc.encode(_make_cue_frame(0.5, dark=True), t_ms=0)
    bias1, kst1 = mbon.evaluate(omm_obs, kc)
    out1 = fsm.step(
        gyro_z=0.0, left_ticks=0, right_ticks=0, dt=0.1,
        range_m=0.3, bumper=True, mbon_bias=bias1.turn_bias,
    )
    assert out1.state == MissionState.EXPLORE
    log1 = da.step(kst1, mbon, bias1, bumper=True, t_ms=0)
    assert log1.ppl1 > 0.0

    # Step 2: Walk outbound ~1.5 m, then collect food -> transitions to HOME and triggers PAM
    omm_food = enc.encode(_make_cue_frame(0.5, dark=False), t_ms=100)
    bias2, kst2 = mbon.evaluate(omm_food, kc)
    out2 = fsm.step(
        gyro_z=0.0, left_ticks=150, right_ticks=150, dt=0.1,
        range_m=2.0, bumper=False, food_detected=True, food_distance_m=0.1,
        mbon_bias=bias2.turn_bias,
    )
    assert out2.food_collected_this_step
    assert out2.state == MissionState.HOME
    log2 = da.step(
        kst2, mbon, bias2,
        food_found=out2.food_collected_this_step,
        arrived_home=out2.cycle_completed_this_step,
        t_ms=100,
    )
    assert log2.pam > 0.0
    assert log2.weight_delta_l2 > 0.0
