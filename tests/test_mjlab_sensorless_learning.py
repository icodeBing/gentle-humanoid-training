"""Real RSL-RL networks with no mjlab simulator/runtime import."""
import ast
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, MLP

from gentle_mjlab.observations import SETTLE_SCHEMA, SETTLE_TASK_REVISION


scope = dict(torch=torch, nn=nn, deepcopy=deepcopy, MLPModel=MLPModel,
             EmpiricalNormalization=EmpiricalNormalization, MLP=MLP, __name__=__name__)
source = Path(__file__).resolve().parents[1] / 'gentle_mjlab/learning.py'
tree = ast.parse(source.read_text())
nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
         and n.name in {'SettleActor', 'ExportedStudent'}]
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
SettleActor = scope['SettleActor']
ExportedStudent = scope['ExportedStudent']


class MjlabSensorlessLearningTests(unittest.TestCase):
    def test_resume_restores_both_real_adam_optimizers_and_revision_guards(self):
        from types import SimpleNamespace
        from rsl_rl.algorithms import PPO
        tree_class=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SettlePPO')
        selected=[n for n in tree_class.body if isinstance(n,ast.FunctionDef) and n.name in {'save','load'}]
        cls=ast.ClassDef(name='SettlePPO',bases=[ast.Name(id='PPO',ctx=ast.Load())],keywords=[],body=selected,decorator_list=[])
        ns=dict(PPO=PPO,SETTLE_SCHEMA=SETTLE_SCHEMA,SETTLE_TASK_REVISION=SETTLE_TASK_REVISION)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(source),'exec'),ns)
        def algorithm():
            a=ns['SettlePPO'].__new__(ns['SettlePPO'])
            a._raw_actor=nn.Linear(2,2);a._raw_actor.phase='train';a._raw_critic=nn.Linear(2,1)
            a.optimizer=torch.optim.Adam([*a._raw_actor.parameters(),*a._raw_critic.parameters()],lr=1e-5)
            a.estimator_optimizer=torch.optim.Adam(a._raw_actor.parameters(),lr=2e-5)
            a.rnd=None;a.learning_rate=.0005
            return a
        a=algorithm()
        for opt in [a.optimizer,a.estimator_optimizer]:
            opt.zero_grad()
            for group in opt.param_groups:
                for param in group['params']:param.grad=torch.ones_like(param)
            opt.step()
        state=deepcopy(a.save());b=algorithm()
        b.load(state,None,True)
        self.assertEqual(b.learning_rate,1e-5)
        self.assertEqual(b.estimator_optimizer.param_groups[0]['lr'],2e-5)
        torch.testing.assert_close(next(iter(a.estimator_optimizer.state.values()))['exp_avg'],
                                   next(iter(b.estimator_optimizer.state.values()))['exp_avg'])
        state.pop('settle_task_revision')
        with self.assertRaisesRegex(ValueError,'revision'):b.load(state,None,True)
        b.load(state,{'actor':True,'critic':True},True)

    def test_three_phases_privileged_boundary_and_student_export(self):
        torch.set_num_threads(1)
        obs = TensorDict({'policy': torch.randn(2, 326), 'priv': torch.randn(2, 487)}, [2])
        def actor(phase):
            return SettleActor(obs, {'actor': ['policy', 'priv']}, 'actor', 29,
                phase=phase, hidden_dims=(512, 512, 256),
                distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': 1., 'std_type': 'log'})
        teacher = actor('train')
        teacher.update_normalization(obs)
        adapted = actor('adapt')
        adapted.load_state_dict(teacher.state_dict(), strict=True)
        optimizer = torch.optim.Adam(adapted.estimator.parameters())
        loss = adapted.adaptation_loss(obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        tuned = actor('finetune')
        tuned.load_state_dict(adapted.state_dict(), strict=True)
        poisoned = obs.clone()
        poisoned['priv'].fill_(float('nan'))
        for student in (adapted, tuned):
            with torch.no_grad():
                expected = student(obs)
                torch.testing.assert_close(student(poisoned), expected)
                torch.testing.assert_close(student(TensorDict({'policy': obs['policy']}, [2])), expected)
                exported = student.as_jit().eval()
                torch.testing.assert_close(exported(obs['policy']), expected)
                with tempfile.TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / 'student.pt')
                    torch.jit.script(exported).save(path)
                    torch.testing.assert_close(torch.jit.load(path)(obs['policy']), expected)

    def test_old_checkpoint_is_rejected_before_rsl_load(self):
        class Base:
            def load(self, *args):
                raise AssertionError('RSL load must not run for an incompatible schema')
        original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SettlePPO')
        method = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == 'load')
        cls = ast.ClassDef(name='SettlePPO', bases=[ast.Name(id='Base', ctx=ast.Load())],
                           keywords=[], body=[method], decorator_list=[])
        ns = dict(Base=Base, SETTLE_SCHEMA=SETTLE_SCHEMA)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), 'learning.py', 'exec'), ns)
        with self.assertRaisesRegex(ValueError, 'schema 2'):
            ns['SettlePPO']().load({'settle_schema': 1})


if __name__ == '__main__':
    unittest.main()
