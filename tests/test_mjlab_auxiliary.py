"""Auxiliary supervision and replay contracts without a simulator."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from gentle_mjlab.observations import auxiliary_targets
from gentle_mjlab.replay import save_auxiliary_trace
from test_mjlab_sensorless_learning import SettleActor


def test_executed_force_rotates_with_root_and_uses_held_threshold():
    data = SimpleNamespace(root_quat_w=torch.tensor([[2**-.5, 0., 0., 2**-.5]]),
                           root_lin_vel_b=torch.tensor([[.1, .2, .3]]))
    task = SimpleNamespace(asset=SimpleNamespace(data=data),
                           force_applied_w=torch.tensor([[[20., 0., 30.], [-10., 0., 0.]]]),
                           safe_force_limit=torch.tensor([[5.]]),
                           _reward_value=lambda name, current: torch.tensor([[10.]]))
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(task=task)))
    # Vertical force and equality with the held threshold must not trigger over_safe.
    torch.testing.assert_close(auxiliary_targets(env), torch.tensor([[0., -10., 30., .1, .2, 0.]]))
    task.force_applied_w[0, 0, 0] += 1
    assert auxiliary_targets(env)[0, 5] == 1


def test_shared_teacher_and_auxiliary_information_boundary():
    torch.set_num_threads(1)
    obs = TensorDict(dict(policy=torch.randn(4, 326), priv=torch.randn(4, 487),
                          aux_target=torch.zeros(4, 6), oracle_velocity=torch.randn(4, 3)), [4])

    def build(variant, phase="adapt"):
        return SettleActor(obs, {"actor": ["policy", "priv"]}, "actor", 29,
                           phase=phase, student_variant=variant, hidden_dims=(64,),
                           distribution_cfg=dict(class_name="GaussianDistribution", init_std=1., std_type="log"))

    teacher = build("implicit", "train")
    base = build("implicit")
    base.load_state_dict(teacher.state_dict())
    aux = build("aux")
    oracle = build("oracle")
    for student in (aux, oracle):
        student.load_state_dict(student.initialize_student(teacher.state_dict()))
        torch.testing.assert_close(student(obs), base(obs))
    with pytest.raises(ValueError, match="velocity"):
        oracle.as_jit()
    with pytest.raises(KeyError):
        oracle(obs.select("policy"))
    terms = aux.adaptation_terms(obs)
    (terms["aux_huber"] + terms["aux_bce"]).backward()
    for model in (aux.estimator, aux.aux_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is None for p in aux.encoder_priv.parameters())
    expected = aux(obs)
    obs["priv"].fill_(float("nan"))
    obs["aux_target"].fill_(float("nan"))
    torch.testing.assert_close(aux(obs), expected)
    torch.testing.assert_close(aux.as_jit()(obs["policy"]), expected)
    probability = aux.predict_aux(obs["policy"])[:, 5]
    assert ((probability >= 0) & (probability <= 1)).all()


def test_trace_records_lag_misses_and_preexisting_false_positive(tmp_path: Path):
    y = np.zeros((7, 6))
    p = np.zeros_like(y)
    y[:, 5] = [0, 1, 1, 0, 1, 0, 1]
    p[:, 5] = [0, 0, .5, 0, 0, 1, 1]
    p[:, 0] = 3.
    result = save_auxiliary_trace(tmp_path / "trace.csv", list(range(7)), y, p)
    assert result["rmse"]["fx_N"] == 3.
    assert result["over_safe_f1"] == pytest.approx(4/7)
    assert [e["delay_s"] for e in result["events"]] == [1, None, None]
