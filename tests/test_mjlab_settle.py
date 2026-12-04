"""CPU equation/adapter regressions; no Isaac, mjlab or GPU runtime required."""

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from gentle_mjlab.compat import EntityBridge, quat_apply, quat_apply_inverse
from gentle_mjlab.standing import StandingImpedanceCommand
from gentle_mjlab.observations import Proprioception, proprioception
from test_standing_stable import make_command


ROOT = Path(__file__).resolve().parents[1]


def port_command(**kwargs):
    source = make_command(**kwargs)
    port = StandingImpedanceCommand.__new__(StandingImpedanceCommand)
    port.__dict__.update(deepcopy(source.__dict__))
    port.env.num_envs, port.env.device = source.num_envs, source.device
    port.env.command_manager = port
    return source, port


class MjlabEquationTests(unittest.TestCase):
    def test_focused_rewards_are_identical_to_source_for_correct_frozen_reverse(self):
        source,port=port_command(magnitude=10.)
        for c in [source,port]:
            c.threshold_following=c.focused_tracking=c.link_velocity_tracking=True
            c.active_position_sigma,c.active_velocity_sigma,c.displacement_scale_floor=.02,.15,.01
            c.before_update();c.force_keypoint_b.zero_();c.force_keypoint_b[0,5,0]=.03
            c.step(0)
        for gain in [1,0,-1]:
            for c in [source,port]:c.asset.data.body_pos_w[0,5,0]=gain*.03
            for method in ['active_point_position','active_point_velocity','active_point_displacement_error']:
                for a,b in zip(getattr(source,method)(),getattr(port,method)()):torch.testing.assert_close(a,b)
    def test_student_has_no_velocity_input_but_teacher_and_reward_do(self):
        _, c = port_command(magnitude=25.)
        c.threshold_following = True
        c.asset.data.root_quat_w[:] = torch.tensor([[1., 0., 0., 0.]])
        robot = SimpleNamespace(num_joints=29, data=SimpleNamespace(
            joint_pos=torch.zeros(1, 29), qfrc_actuator=torch.zeros(1, 29)),
            find_bodies=lambda patterns: ([0, 1, 2, 3], []))
        action = SimpleNamespace(target_ids=torch.arange(29), offset=torch.zeros(1, 29),
            base_offset=torch.zeros(1, 29), buffer=torch.zeros(1, 3, 29), applied=torch.zeros(1, 29))
        c.target_joint_pos_obs = lambda: torch.zeros(1, 29)
        c.target_projected_gravity_b = lambda: torch.tensor([[0., 0., -1.]])
        sensor = SimpleNamespace(data=SimpleNamespace(force_history=torch.zeros(1, 2, 4, 3)))
        env = SimpleNamespace(num_envs=1, device='cpu', scene={'robot': robot, 'feet_ground_contact': sensor},
            sim=SimpleNamespace(mj_model=SimpleNamespace(body_mass=torch.tensor([35.]))),
            action_manager=SimpleNamespace(get_term=lambda name: action))
        p = Proprioception(env)
        env.command_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(task=c, proprio=p))
        baseline = proprioception(env)
        teacher = proprioception(env, privileged=True)
        self.assertEqual(baseline.shape, (1, 326))
        self.assertEqual(teacher.shape, (1, 487))
        p.noisy['lin'].fill_(float('nan'))
        p.history['lin'].fill_(12.)
        p.ema_velocity.fill_(7.)
        torch.testing.assert_close(proprioception(env), baseline)
        self.assertFalse(torch.equal(proprioception(env, privileged=True), teacher))
        c.root_vel_ref_w[:] = torch.tensor([[.2, 0., 0.]])
        c.asset.data.root_lin_vel_w.zero_()
        stalled = c.body_velocity_error().clone()
        c.asset.data.root_lin_vel_w[:, 0] = .2
        self.assertGreater(c.body_velocity_error().item(), stalled.item())

    def test_force_schedule_and_rewards_match_source(self):
        for magnitude in (10., 15., 25.):
            source, port = port_command(magnitude=magnitude, start_s=.04, end_s=.12)
            for c in (source, port):
                c.threshold_following = True
                c.following_rewards = False
            for _ in range(12):
                for c in (source, port):
                    c.before_update()
                    for substep in range(4):
                        c.step(substep)
                for name in ("root_vel_ref_w", "force_applied_w", "force_expected_w",
                             "force_keypoint_w", "follow_excess_force_w"):
                    torch.testing.assert_close(getattr(source, name), getattr(port, name))
                for reward in ("force_target_tracking", "force_target_vel_tracking",
                               "force_reward", "force_exd_penalty", "body_yield_velocity",
                               "body_velocity_error", "body_rest_velocity"):
                    torch.testing.assert_close(getattr(source, reward)(), getattr(port, reward)())

    def test_world_force_remains_fixed_after_yaw(self):
        _, c = port_command(magnitude=25.)
        c.asset.data.root_quat_w[:] = torch.tensor([[2**-.5, 0., 0., 2**-.5]])
        c.before_update()
        for substep in range(4):
            c.step(substep)
            torch.testing.assert_close(c.force_apply_buffer.sum(1), torch.tensor([[25., 0., 0.]]))
        torch.testing.assert_close(c.force_applied_b.sum(1), torch.tensor([[0., -25., 0.]]), atol=1e-5, rtol=1e-5)

    def test_opposing_hands_cancel_body_reference(self):
        _, c = port_command()
        c.threshold_following = True
        loads = torch.zeros(1, 6, 3)
        loads[:, 4, 0], loads[:, 5, 0] = 25., -25.
        c._update_body_reference(loads)
        torch.testing.assert_close(c.root_vel_ref_w, torch.zeros(1, 3))
        loads[:, 5, 0] = 25.
        c._update_body_reference(loads)
        self.assertGreater(c.root_vel_ref_w[0, 0].item(), 0.)
        speed = c.root_vel_ref_w.norm().item()
        for _ in range(100):
            c._update_body_reference(torch.zeros_like(loads))
        self.assertLess(c.root_vel_ref_w.norm().item(), speed * .1)

    def test_constructor_recognizes_mjcf_hands(self):
        names = ("pelvis", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
                 "left_wrist_roll_link", "right_wrist_roll_link",
                 "left_wrist_yaw_link", "right_wrist_yaw_link")
        d = SimpleNamespace(default_root_state=torch.zeros(2, 13),
                            default_joint_pos=torch.zeros(2, 1), default_joint_vel=torch.zeros(2, 1))
        robot = SimpleNamespace(data=d, body_names=names, joint_names=("waist_yaw_joint",), num_bodies=7)
        env = SimpleNamespace(num_envs=2, device="cpu", physics_dt=.005, step_dt=.02, scene={"robot": robot})
        c = StandingImpedanceCommand(env, force_body_sampling="balanced_hands",
            body_patterns=[".*shoulder_yaw_link", ".*wrist_roll_link", ".*wrist_yaw_link"])
        self.assertEqual(c.hand_force_indices, [4, 5])

    def test_link_state_and_quaternion_bridge(self):
        d = SimpleNamespace(root_link_pose_w=torch.arange(14.).reshape(2, 7),
                            root_link_vel_w=torch.arange(12.).reshape(2, 6))
        bridge = EntityBridge(SimpleNamespace(data=d))
        self.assertEqual(bridge.data.root_state_w.shape, (2, 13))
        q = torch.nn.functional.normalize(torch.randn(4, 1, 4), dim=-1)
        v = torch.randn(4, 6, 3)
        torch.testing.assert_close(quat_apply_inverse(q, quat_apply(q, v)), v)

    def test_histories_use_absolute_joint_angles_and_partial_reset_is_scoped(self):
        d = SimpleNamespace(root_link_lin_vel_b=torch.zeros(2, 3), root_link_ang_vel_b=torch.zeros(2, 3),
            projected_gravity_b=torch.tensor([[0., 0., -1.]]).expand(2, -1),
            joint_pos=torch.tensor([[.3, .5], [.2, .4]]), default_joint_pos=torch.ones(2, 2))
        action = SimpleNamespace(last_substep_position=d.joint_pos.clone())
        env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": SimpleNamespace(data=d, num_joints=2)},
            action_manager=SimpleNamespace(get_term=lambda name: action))
        p = Proprioception(env)
        p.noise_enabled = False
        p.update(reset_ids=torch.tensor([0, 1]))
        torch.testing.assert_close(p.history["joint"][:, 0], d.joint_pos)
        saved = p.history["joint"][1].clone()
        d.joint_pos[0] += .1
        p.update(env_ids=torch.tensor([0]), reset_ids=torch.tensor([0]))
        torch.testing.assert_close(p.history["joint"][1], saved)
        torch.testing.assert_close(p.history["joint"][0], d.joint_pos[0].expand(9, -1))

    def test_action_substeps_delay_and_world_wrench(self):
        # Execute the production action class against a minimal manager base.
        # This checks tensor shapes and scheduling without importing mjlab.
        class BaseAction:
            def __init__(self, cfg, env):
                self._env, self._entity = env, env.scene["robot"]
                self.cfg, self.num_envs, self.device = cfg, env.num_envs, env.device
                self.action_dim = 2
                self._raw_actions = torch.zeros(env.num_envs, 2)
                self._offset = torch.zeros_like(self._raw_actions)
                self._scale = 1.
                self._target_ids = torch.arange(2)

            def reset(self, env_ids):
                self._raw_actions[env_ids] = 0

        namespace = {"JointPositionAction": BaseAction, "torch": torch}
        tree = ast.parse((ROOT / "gentle_mjlab/task.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SettleAction")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "task.py", "exec"), namespace)
        _, task = port_command(magnitude=25.)
        calls = []
        robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(1, 2), joint_pos=torch.zeros(1, 2),
            encoder_bias=torch.zeros(1, 2), root_link_lin_vel_w=torch.zeros(1, 3)),
            write_external_wrench_to_sim=lambda f, t: calls.append(f.clone()),
            set_joint_position_target=lambda target, **kw: None)
        term = SimpleNamespace(task=task, proprio=SimpleNamespace(ema_velocity=torch.zeros(1, 3)))
        env = SimpleNamespace(num_envs=1, device="cpu", scene={"robot": robot},
            cfg=SimpleNamespace(decimation=4), command_manager=SimpleNamespace(get_term=lambda name: term))
        action = namespace["SettleAction"](SimpleNamespace(max_delay=4, joint_offset_range=(0., 0.)), env)
        action.delay[:] = 4
        action.alpha[:] = 1.
        action.process_actions(torch.ones(1, 2))
        task.before_update()
        for _ in range(4):
            action.apply_actions()
        self.assertEqual(len(calls), 4)
        self.assertEqual(task.eval_force_step.item(), 1)
        torch.testing.assert_close(action.applied, torch.zeros(1, 2))
        for f in calls:
            torch.testing.assert_close(f.sum(1), torch.tensor([[25., 0., 0.]]))
        action.reset(torch.tensor([0]))
        torch.testing.assert_close(action.buffer, torch.zeros_like(action.buffer))

    def test_command_prepares_next_reference_without_advancing_reset_envs(self):
        class BaseCommand:
            @property
            def num_envs(self):
                return 2

        namespace = {"CommandTerm": BaseCommand, "torch": torch}
        tree = ast.parse((ROOT / "gentle_mjlab/task.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SettleCommand")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "task.py", "exec"), namespace)
        cls = namespace["SettleCommand"]
        term = cls.__new__(cls)
        c = SimpleNamespace(state=torch.zeros(2, 1),
            admit=SimpleNamespace(x=torch.zeros(1, 2, 1, 3), v=torch.zeros(1, 2, 1, 3)),
            update=lambda: None, step_schedule=lambda progress: None)
        calls = []

        def prepare():
            calls.append(True)
            c.state.add_(1)
            c.admit.x.add_(1)
            c.admit.v.add_(1)

        c.before_update = prepare
        term.task, term.pending = c, torch.tensor([False, True])
        term._env, term.cfg = SimpleNamespace(common_step_counter=5), SimpleNamespace(curriculum_steps=100)
        term.proprio = SimpleNamespace(update=lambda **kwargs: None)
        term._initialize = lambda ids: term.pending.__setitem__(ids, False)
        term.compute(torch.tensor([.02, 0.]))
        torch.testing.assert_close(c.state, torch.tensor([[1.], [0.]]))
        torch.testing.assert_close(c.admit.x[:, 1], torch.zeros(1, 1, 3))
        self.assertEqual(len(calls), 1)
        # A scoped explicit reset must not advance any next-step reference.
        term.compute(0., env_ids=torch.tensor([1]))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(c.state, torch.tensor([[1.], [0.]]))


if __name__ == "__main__":
    unittest.main()
