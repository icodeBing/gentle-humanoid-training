"""Exercise real TensorDict PPO components and deployed ONNX without Isaac."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModule as Mod, TensorDictSequential as Seq
from torchrl.envs.transforms import CatTensors
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('policy_export', ROOT / 'active_adaptation/utils/export.py')
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)
# Load actual PPO network helpers without importing Isaac-dependent package init.
spec = importlib.util.spec_from_file_location('ppo_common', ROOT / 'active_adaptation/learning/ppo/common.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)


class Normal(torch.distributions.Independent):
    def __init__(self, loc, scale):
        super().__init__(torch.distributions.Normal(loc, scale.clamp_min(1e-6)), 1)


def fixture(phase):
    torch.manual_seed(7)
    def encoder(key, out):
        return Mod(nn.Sequential(common.make_mlp([512, 256]), nn.LazyLinear(256)), [key], [out])
    def actor(latent):
        return ProbabilisticActor(
            module=Seq(
                CatTensors(['policy', latent], '_actor_inp', del_keys=False, sort=False),
                Mod(common.make_mlp([512, 512, 256]), ['_actor_inp'], ['_actor_feature']),
                Mod(common.Actor(29), ['_actor_feature'], ['loc', 'scale']),
            ), in_keys=['loc', 'scale'], out_keys=['action'],
            distribution_class=Normal, return_log_prob=True,
        )
    policy = SimpleNamespace(cfg=SimpleNamespace(phase=phase),
                             adapt_module=encoder('policy', 'priv_pred'),
                             encoder_priv=Seq(encoder('priv', 'priv_feature')),
                             actor_student=actor('priv_pred'), actor_teacher=actor('priv_feature'))
    raw = TensorDict({'policy': torch.randn(1, 326), 'priv': torch.randn(1, 487)}, [1])
    with torch.no_grad():
        policy.adapt_module(raw)
        policy.encoder_priv(raw)
        policy.actor_student(raw)
        policy.actor_teacher(raw)
    norm = SimpleNamespace(loc={'policy': torch.randn(326), 'priv': torch.randn(487)},
                           scale={'policy': torch.rand(326) + .2, 'priv': torch.rand(487) + .2})
    return policy, norm


class PolicyExportTests(unittest.TestCase):
    def test_export_only_play_path_without_isaac(self):
        # Execute the actual export-only orchestration with a simulated env,
        # keeping real TorchRL specs, PPO components and ONNX validation.
        from torchrl.data import Composite, Unbounded
        policy, norm = fixture('finetune')
        policy.get_rollout_policy = lambda mode: Seq(policy.adapt_module, policy.actor_student)
        class Config(dict):
            __getattr__ = dict.__getitem__
        class Norm(nn.Module):
            @classmethod
            def from_vecnorm(cls, vecnorm, keys):
                return cls()
            def forward(self, td):
                for key in ['policy']:
                    td[key] = (td[key] - norm.loc[key]) / norm.scale[key]
                return td
        closed = []
        asset = SimpleNamespace(joint_names=[f'joint_{i}' for i in range(29)],
                                data=SimpleNamespace(default_joint_pos=torch.zeros(1, 29)))
        action = SimpleNamespace(joint_names=asset.joint_names, action_scaling=torch.ones(29))
        env = SimpleNamespace(
            observation_spec=Composite(policy=Unbounded(shape=(1, 326)), priv=Unbounded(shape=(1, 487)), shape=(1,)),
            base_env=SimpleNamespace(scene={'robot': asset}, action_manager=action),
            close=lambda: closed.append('env'),
        )
        cfg = Config(app={}, export_policy=True, export_only=True, checkpoint_path='/tmp/checkpoint.pt',
                     task=Config(name='G1SETTLE', action=Config(action_scaling={'.*': .5}),
                                 observation=Config(policy={'command': {}}),
                                 sim=Config(step_dt=.02, isaac_physics_dt=.005)))
        class Omega:
            resolve = staticmethod(lambda cfg: None)
            set_struct = staticmethod(lambda cfg, flag: None)
            to_container = staticmethod(lambda cfg, **kwargs: dict(cfg))
        tree = ast.parse((ROOT / 'scripts/utils/play.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'play')
        with tempfile.TemporaryDirectory() as tmp:
            import datetime
            import os
            scope = dict(torch=torch, OmegaConf=Omega, os=os, datetime=datetime,
                         __file__=str(Path(tmp) / 'scripts/utils/play.py'),
                         AppLauncher=lambda app: SimpleNamespace(app=SimpleNamespace(close=lambda: closed.append('app'))),
                         make_env_policy=lambda cfg: (env, policy, norm, None),
                         DeploymentPolicy=export.DeploymentPolicy, export_onnx=export.export_onnx,
                         ObsNorm=Norm, TensorDictSequential=Seq,
                         set_exploration_type=set_exploration_type, ExplorationType=ExplorationType)
            exec(compile(ast.Module(body=[function], type_ignores=[]), 'play.py', 'exec'), scope)
            scope['play'](cfg)
            outputs = list(Path(tmp).rglob('policy.json'))
            self.assertEqual(len(outputs), 1)
            metadata = json.loads(outputs[0].read_text())
            self.assertEqual(metadata['action_joint_names'], asset.joint_names)
            self.assertEqual(metadata['verification']['cases'], 4)
            self.assertEqual(closed, ['env', 'app'])

    def test_student_and_teacher_match_original_rollout(self):
        for phase in ['finetune', 'adapt', 'train']:
            with self.subTest(phase=phase):
                policy, norm = fixture(phase)
                module = export.DeploymentPolicy(policy, norm)
                for batch in [1, 3]:
                    values = {key: torch.randn(batch, norm.loc[key].numel()) for key in module.input_names}
                    td = TensorDict({key: (value - norm.loc[key]) / norm.scale[key] for key, value in values.items()}, [batch])
                    encoder = policy.encoder_priv if phase == 'train' else policy.adapt_module
                    actor = policy.actor_teacher if phase == 'train' else policy.actor_student
                    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
                        expected = actor(encoder(td))['action']
                    actual = module(*values.values())
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(actual, module(*values.values()), rtol=0, atol=0)
                self.assertEqual(module.input_names, ['policy', 'priv'] if phase == 'train' else ['policy'])

    def test_onnx_and_torchscript_export_including_teacher(self):
        for phase in ['finetune', 'train']:
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                policy, norm = fixture(phase)
                module = export.DeploymentPolicy(policy, norm)
                values = tuple(torch.randn(1, norm.loc[k].numel()) for k in module.input_names)
                path = Path(tmp) / 'policy.onnx'
                # No call to Dynamo/ONNXScript is permitted in this path.
                with patch.object(torch.onnx, 'dynamo_export', create=True, side_effect=AssertionError('unexpected dynamo path')):
                    result = export.export_onnx(module, values, str(path), {'sentinel': 42})
                self.assertEqual(result['out_keys'], ['action'])
                self.assertEqual(result['in_shapes'][0], [1, 326])
                self.assertEqual(result['verification']['cases'], 4)
                self.assertEqual(result['sentinel'], 42)
                self.assertTrue(path.is_file())
                self.assertTrue(path.with_suffix('.pt').is_file())
                self.assertEqual(json.loads(path.with_suffix('.json').read_text())['in_keys'], module.input_names)

    def test_failed_verification_does_not_publish_files(self):
        import onnxruntime as ort
        policy, norm = fixture('finetune')
        module = export.DeploymentPolicy(policy, norm)
        original = ort.InferenceSession
        class WrongSession:
            def __init__(self, *args, **kwargs):
                self.session = original(*args, **kwargs)
            def get_inputs(self):
                return self.session.get_inputs()
            def run(self, *args, **kwargs):
                return [v + 1 for v in self.session.run(*args, **kwargs)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'policy.onnx'
            with patch.object(ort, 'InferenceSession', WrongSession), self.assertRaises(AssertionError):
                export.export_onnx(module, (torch.randn(1, 326),), str(path))
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
