"""Teacher/student information boundary and checkpoint lifecycle without Isaac."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec as Spec
from torchrl.envs.utils import ExplorationType, set_exploration_type
import yaml

from active_adaptation.learning.ppo.ppo import PPOConfig, PPOPolicy
from active_adaptation.utils.observation_contract import validate_settle_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def make_policy(phase):
    observation = CompositeSpec({k: Spec(shape=(2, dim)) for k, dim in
                                 [('policy', 326), ('priv', 487), ('priv_critic', 3)]}, shape=(2,))
    env = SimpleNamespace(
        action_manager=SimpleNamespace(joint_names=[str(i) for i in range(29)], symmetry_transforms=lambda: torch.nn.Identity()),
        cfg=SimpleNamespace(reward={'standing': {}, 'loco': {}}),
        observation_funcs={key: SimpleNamespace(symmetry_transforms=lambda: torch.nn.Identity())
                           for key in ('policy', 'priv', 'priv_critic')})
    return PPOPolicy(PPOConfig(phase=phase), observation, Spec(shape=(2, 29)),
                     Spec(shape=(2, 2)), device='cpu', env=env)


class SensorlessPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_student_inference_ignores_all_privileged_state(self):
        for phase in ('adapt', 'finetune'):
            p = make_policy(phase)
            rollout = p.get_rollout_policy('eval')
            self.assertEqual(rollout.in_keys, ['policy'])
            ordinary = torch.randn(2, 326)
            with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
                minimal = rollout(TensorDict({'policy': ordinary.clone()}, [2]))['action']
                supplied = rollout(TensorDict({'policy': ordinary.clone(),
                    'priv': torch.full((2, 487), float('nan')),
                    'priv_critic': torch.full((2, 3), float('nan'))}, [2]))['action']
            torch.testing.assert_close(minimal, supplied)
            self.assertTrue(torch.isfinite(minimal).all())

    def test_new_teacher_adapt_finetune_load_and_estimator_update(self):
        teacher = make_policy('train')
        self.assertIn('priv', teacher.get_rollout_policy('eval').in_keys)
        student = make_policy('adapt')
        student.load_state_dict(teacher.state_dict())
        for src, dst in zip(teacher.actor_teacher.parameters(), student.actor_student.parameters()):
            torch.testing.assert_close(src, dst)
        td = TensorDict({'policy': torch.randn(2, 326), 'priv': torch.randn(2, 487),
                         'priv_critic': torch.randn(2, 3),
                         'is_init': torch.zeros(2, 1, dtype=torch.bool)}, [2])
        before = [p.detach().clone() for p in student.adapt_module.parameters()]
        result = student.update2(td)
        self.assertTrue(torch.isfinite(result['adapt/estimator_loss']))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, student.adapt_module.parameters())))
        tuned = make_policy('finetune')
        tuned.load_state_dict(student.state_dict())
        for src, dst in zip(student.actor_student.parameters(), tuned.actor_student.parameters()):
            torch.testing.assert_close(src, dst)

    def test_checkpoint_layout_is_checked_before_normalizer_load(self):
        task = yaml.safe_load((ROOT / 'cfg/task/G1/G1_settle.yaml').read_text())
        checkpoint = {'cfg': {'task': copy.deepcopy(task)}}
        validate_settle_checkpoint(task, checkpoint)
        legacy = copy.deepcopy(checkpoint)
        legacy['cfg']['task']['observation']['policy']['root_linvel_b'] = {'ema': .2}
        with self.assertRaisesRegex(ValueError, 'observation layout'):
            validate_settle_checkpoint(task, legacy)
        with self.assertRaisesRegex(ValueError, 'no saved'):
            validate_settle_checkpoint(task, {'policy': {}})

    def test_wrong_weight_shape_fails_instead_of_silently_training_random_layers(self):
        p = make_policy('adapt')
        bad = copy.deepcopy(p.state_dict())
        key = next(k for k, value in bad['adapt_module'].items() if value.ndim == 2)
        bad['adapt_module'][key] = bad['adapt_module'][key][:, :-1]
        with self.assertRaisesRegex(RuntimeError, 'checkpoint/network layouts'):
            p.load_state_dict(bad)


if __name__ == '__main__':
    unittest.main()
