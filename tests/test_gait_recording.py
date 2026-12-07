"""CPU diagnostics tests: reference frames, independent sensor ordering, timing."""
import ast
import csv
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gait_recording", ROOT / "scripts/utils/gait_recording.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
GaitRecorder, quaternion_rpy = module.GaitRecorder, module.quaternion_rpy


def fixture(sensor_events=True):
    # Interleave unrelated joints and scramble body/sensor ordering to catch
    # assumptions that torque/action/body/sensor columns share the same order.
    joints = ["left_knee_joint", "right_shoulder_pitch_joint", "right_hip_roll_joint",
              "left_ankle_pitch_joint", "right_knee_joint", "waist_yaw_joint"]
    bodies = ["right_ankle_roll_link", "torso_link", "pelvis", "left_ankle_roll_link"]
    quats = np.zeros((2, 4, 4));quats[..., 0] = 1
    data = SimpleNamespace(
        joint_pos=np.arange(12, dtype=float).reshape(2, 6)/10,
        joint_pos_target=np.arange(12, dtype=float).reshape(2, 6)/10+.25,
        default_joint_pos=np.zeros((2, 6)), joint_vel=np.full((2, 6), .4),
        applied_torque=np.arange(12, dtype=float).reshape(2, 6)+100,
        body_pos_w=np.zeros((2, 4, 3)), body_quat_w=quats,
        body_link_lin_vel_w=np.full((2, 4, 3), .3),
        body_lin_vel_w=np.full((2, 4, 3), 9.), body_ang_vel_w=np.full((2, 4, 3), .2))
    sd = SimpleNamespace(
        current_contact_time=np.full((2, 2), .2), current_air_time=np.zeros((2, 2)),
        last_contact_time=np.full((2, 2), .7), last_air_time=np.full((2, 2), .3),
        net_forces_w=np.array([[[1., 2., 30.], [4., 5., 60.]], [[7., 8., 90.], [10., 11., 120.]]]))
    sensor = SimpleNamespace(body_names=["left_ankle_roll_link", "right_ankle_roll_link"], data=sd)
    if sensor_events:
        sensor.compute_first_contact = lambda dt: np.array([[False, True], [True, False]])
        sensor.compute_first_air = lambda dt: np.array([[False, False], [False, True]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=joints, body_names=bodies, data=data),
                                 "contact_forces": sensor}, step_dt=.02, physics_dt=.005)
    return env, data, sd


class GaitRecordingTests(unittest.TestCase):
    def test_selects_both_legs_and_records_executed_targets_and_torque(self):
        env, data, _ = fixture()
        recorder = GaitRecorder(env, env_index=1)
        recorder.begin_step();recorder.capture(0)
        row = recorder.rows[0]
        self.assertAlmostEqual(row["left_knee_joint_pos_rad"], .6)
        self.assertAlmostEqual(row["left_knee_joint_target_rad"], .85)
        self.assertEqual(row["left_knee_joint_applied_torque_Nm"], 106)
        self.assertEqual(row["right_knee_joint_applied_torque_Nm"], 110)
        self.assertFalse(any(k.startswith(("waist_", "right_shoulder_")) for k in row))
        self.assertAlmostEqual(row["left_foot_lin_vel_w_x_m_s"], .3)
        self.assertNotEqual(row["left_foot_lin_vel_w_x_m_s"], 9.)

    def test_sensor_mapping_and_recorded_contact_timers(self):
        env, _, _ = fixture()
        r = GaitRecorder(env, 1);r.begin_step();r.capture(0)
        row = r.rows[0]
        self.assertEqual(row["left_foot_contact_force_w_z_N"], 90)
        self.assertEqual(row["right_foot_contact_force_w_z_N"], 120)
        self.assertEqual(row["left_foot_touchdown"], 1)
        self.assertEqual(row["right_foot_liftoff"], 1)
        self.assertEqual(row["left_foot_current_contact_time_s"], .2)
        self.assertEqual(row["right_foot_last_air_time_s"], .3)
        self.assertEqual(row["double_support"], 1)

    def test_local_foot_position_and_torso_orientation_under_rotated_pelvis(self):
        env, data, _ = fixture()
        s = math.sqrt(.5)
        data.body_quat_w[0, 2] = [s, 0, 0, s]  # pelvis yaw +90
        data.body_quat_w[0, 1] = [0, 0, 0, 1]  # torso yaw +180
        data.body_quat_w[0, 3] = [s, 0, 0, s]  # left foot aligned to pelvis
        data.body_pos_w[0, 2] = [2, 3, 1]
        data.body_pos_w[0, 3] = [2, 4, .035]
        r = GaitRecorder(env);r.begin_step();r.capture(0)
        row = r.rows[0]
        self.assertAlmostEqual(row["left_foot_pos_pelvis_x_m"], 1)
        self.assertAlmostEqual(row["left_foot_pos_pelvis_y_m"], 0)
        self.assertAlmostEqual(row["left_foot_pelvis_yaw_rad"], 0)
        self.assertAlmostEqual(row["pelvis_w_yaw_rad"], math.pi/2)
        self.assertAlmostEqual(row["torso_pelvis_yaw_rad"], math.pi/2)

    def test_rpy_convention_and_quaternion_normalization(self):
        for i in range(3):
            q = np.zeros(4);q[0] = math.cos(.2);q[i+1] = math.sin(.2)
            target = np.zeros(3);target[i] = .4
            np.testing.assert_allclose(quaternion_rpy(3*q), target, atol=1e-14)
        with self.assertRaises(ValueError):quaternion_rpy([0, 0, 0, 0])

    def test_finite_difference_interval_and_terminal_row_are_preserved(self):
        env, data, _ = fixture()
        r = GaitRecorder(env);r.begin_step()
        data.body_pos_w[0, 3, 0] += .01
        r.capture(0, terminated=True)
        row = r.rows[0]
        self.assertEqual(row["time_s"], .02)
        self.assertEqual(row["interval_start_s"], 0)
        self.assertEqual(row["left_foot_lin_vel_fd_w_x_m_s"], .5)
        self.assertEqual(row["terminated"], 1)
        with self.assertRaises(RuntimeError):r.capture(1)

    def test_fallback_contact_transitions_and_support_phases(self):
        env, _, sd = fixture(sensor_events=False)
        r = GaitRecorder(env)
        for step, contacts in enumerate([[0, .3], [0, 0], [.2, 0]]):
            r.begin_step();sd.current_contact_time[0] = contacts;r.capture(step)
        a, b, c = r.rows
        self.assertEqual(a["left_foot_liftoff"], 1)
        self.assertEqual(a["single_support"], 1)
        self.assertEqual(b["flight"], 1)
        self.assertEqual(c["left_foot_touchdown"], 1)
        self.assertEqual(c["single_support"], 1)

    def test_csv_schema_metadata_and_snapshot_copy(self):
        env, data, _ = fixture()
        r = GaitRecorder(env, metadata={"checkpoint_path": "/model.pt", "seed": 7})
        r.begin_step();r.capture(0)
        before = r.rows[0]["left_knee_joint_pos_rad"]
        data.joint_pos[:] = -30
        r.begin_step();r.capture(1, truncated=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = r.save(tmp, "test")
            with path.open() as stream:rows = list(csv.DictReader(stream))
            meta = json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]["left_knee_joint_pos_rad"]), before)
            self.assertEqual(int(rows[-1]["truncated"]), 1)
            self.assertEqual(meta["source"]["seed"], 7)
            self.assertEqual(meta["rows"], 2)
            self.assertEqual(meta["sample_rate_hz"], 50)
            self.assertIn("not COP", meta["contact_force"])

    def test_settle_evaluation_records_without_render_and_before_stop(self):
        # Inspect entrypoint integration without importing Isaac/TorchRL.
        tree = ast.parse((ROOT / 'scripts/utils/helpers.py').read_text())
        evaluate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
        loop = next(n for n in ast.walk(evaluate) if isinstance(n, ast.For) and
                    isinstance(n.target, ast.Name) and n.target.id == 'i')
        source = ast.unparse(loop)
        self.assertLess(source.index('gait_recorder.begin_step()'), source.index('env.step('))
        self.assertLess(source.index('gait_recorder.capture('), source.index('if render:'))
        self.assertLess(source.index('gait_recorder.capture('), source.rindex('break'))
        capture_if = next(n for n in loop.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'settle_replay')
        self.assertIn('gait_recorder.capture', ast.unparse(capture_if))
        self.assertIn('gait_recorder.save(video_dir, time_str)', ast.unparse(evaluate))


if __name__ == '__main__':unittest.main()
