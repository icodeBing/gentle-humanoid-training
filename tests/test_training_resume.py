"""Actual Adam continuation and no-reset schedule/phase boundaries on CPU."""
import copy
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from test_sensorless_policy import make_policy
from active_adaptation.utils.training_progress import training_start, scheduled_progress


class TrainingResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_adam_moments_learning_rate_and_next_update_survive_resume(self):
        old=make_policy('train')
        old.current_lr=1e-5;old._set_actor_lr(1e-5)
        old.progress=.8;old.num_updates=55
        for name in ['opt_teacher','opt_student','opt_critic','opt_estimator']:
            opt=getattr(old,name)
            for group in opt.param_groups:
                for p in group['params']:p.grad=torch.full_like(p,.01)
            opt.step();opt.zero_grad()
        saved=copy.deepcopy(old.state_dict())
        new=make_policy('train');new.load_state_dict(saved,resume=True)
        self.assertEqual(new.current_lr,1e-5)
        self.assertEqual(new.num_updates,55)
        self.assertEqual(new.progress,.8)
        for name in ['opt_teacher','opt_student','opt_critic','opt_estimator']:
            a,b=getattr(old,name),getattr(new,name)
            self.assertEqual(a.param_groups[0]['lr'],b.param_groups[0]['lr'])
            for x,y in zip(a.state.values(),b.state.values()):
                for key in ['step','exp_avg','exp_avg_sq']:torch.testing.assert_close(x[key],y[key])
        # Replay the very next Adam step, rather than only inspecting metadata.
        for p in old.actor_teacher.parameters():p.grad=torch.full_like(p,.02)
        for p in new.actor_teacher.parameters():p.grad=torch.full_like(p,.02)
        old.opt_teacher.step();new.opt_teacher.step()
        for a,b in zip(old.actor_teacher.parameters(),new.actor_teacher.parameters()):torch.testing.assert_close(a,b)
        new.progress=0;new.do_lr_schedule(999)
        self.assertEqual(new.opt_teacher.param_groups[0]['lr'],1e-5)

    def test_warm_start_keeps_fresh_optimizers_and_phase_schedule(self):
        old=make_policy('train');old.current_lr=1e-5;old.progress=1;old.num_updates=80
        new=make_policy('train');new.load_state_dict(old.state_dict(),resume=False)
        self.assertEqual(new.current_lr,5e-4)
        self.assertEqual(new.num_updates,0)
        self.assertEqual(new.progress,0)
        self.assertFalse(new.opt_teacher.state)

    def test_legacy_or_different_phase_cannot_silently_resume(self):
        old=make_policy('train');saved=old.state_dict()
        saved.pop('optimizers')
        with self.assertRaisesRegex(ValueError,'Legacy'):make_policy('train').load_state_dict(saved,resume=True)
        with self.assertRaisesRegex(ValueError,'same phase'):make_policy('adapt').load_state_dict(old.state_dict(),resume=True)

    def test_additional_budget_never_rewinds_curriculum(self):
        start=training_start(dict(phase='train',progress=.8,iterations_completed=20,env_frames=1000),True,'train')
        self.assertEqual(scheduled_progress(start,0,10),.8)
        self.assertAlmostEqual(scheduled_progress(start,5,10),.9)
        self.assertEqual(scheduled_progress(start,10,10),1)
        start['progress']=1
        self.assertEqual(scheduled_progress(start,0,10),1)
        self.assertEqual(training_start(None,False,'adapt')['progress'],0)
        with self.assertRaisesRegex(ValueError,'same phase'):training_start(start,True,'adapt')

    def test_training_entry_resolves_resume_state_before_simulation_rollouts(self):
        # Execute the real entry prefix through its first post-load validation.
        # This catches local-name shadowing of helpers inside main(), too.
        path=Path(__file__).resolve().parents[1]/'scripts/train.py'
        main=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        main.decorator_list=[]
        end=next(i for i,n in enumerate(main.body) if isinstance(n,ast.If) and 'start_iter' in ast.unparse(n.test))
        main.body=main.body[:end+1]
        ns=dict(OmegaConf=SimpleNamespace(resolve=lambda _:None,set_struct=lambda *_:None,to_container=lambda v:v),
            DictConfig=object,AppLauncher=lambda *args,**kwargs:SimpleNamespace(app=None),
            aa=SimpleNamespace(is_distributed=lambda:False,get_local_rank=lambda:0,get_world_size=lambda:1),
            make_env_policy=lambda _: (SimpleNamespace(num_envs=1),SimpleNamespace(restored_training_state=None),None,None),
            training_start=training_start,scheduled_progress=scheduled_progress)
        exec(compile(ast.Module(body=[main],type_ignores=[]),str(path),'exec'),ns)
        class Config(dict):__getattr__=dict.__getitem__
        cfg=Config(app={},algo=SimpleNamespace(train_every=2,phase='train'),total_frames=4,resume=False,
                   warm_start_progress=1.,start_iter=0,save_interval=1)
        ns['main'](cfg)


if __name__=='__main__':unittest.main()
