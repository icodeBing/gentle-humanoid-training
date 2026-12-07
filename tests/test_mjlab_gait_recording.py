"""Gait CSV semantics without mjlab, torch, a checkpoint or GPU."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from gentle_mjlab.gait_recording import GaitLog, quaternion_rpy


def fixture():
    # Deliberately reorder joints, bodies and sensor primaries independently.
    names = ["waist_yaw_joint", *reversed(GaitLog.LEG_JOINTS)]
    bodies = ["right_ankle_roll_link", "torso_link", "left_ankle_roll_link", "pelvis"]
    n = len(names)
    data = SimpleNamespace(
        joint_pos=np.arange(n, dtype=float)[None] * .01,
        joint_pos_target=np.arange(n, dtype=float)[None] * .02,
        default_joint_pos=np.zeros((1, n)), joint_vel=np.arange(n, dtype=float)[None],
        qfrc_actuator=-np.arange(n, dtype=float)[None],
        body_link_pos_w=np.array([[[0., -.1, .1], [0., 0., 1.], [0., .1, .1], [0., 0., .8]]]),
        body_link_quat_w=np.tile([1., 0., 0., 0.], (1, 4, 1)),
        body_link_lin_vel_w=np.zeros((1, 4, 3)), body_link_ang_vel_w=np.zeros((1, 4, 3)),
    )
    # COM velocities differ: a wrong fallback must not silently pass.
    data.body_com_lin_vel_w = np.full((1, 4, 3), 99.)
    sd = SimpleNamespace(force=np.array([[[0., 0., -200.], [3., 4., 0.]]]),
                         current_contact_time=np.array([[.4, 0.]]),
                         current_air_time=np.array([[0., .1]]),
                         last_contact_time=np.array([[.2, .3]]),
                         last_air_time=np.array([[.1, .2]]))
    sensor = SimpleNamespace(
        primary_names=["right_ankle_roll_link", "left_ankle_roll_link"], data=sd,
        cfg=SimpleNamespace(reduce="netforce", num_slots=1, track_air_time=True),
        compute_first_contact=lambda dt: np.array([[False, False]]),
        compute_first_air=lambda dt: np.array([[False, True]]),
    )
    robot = SimpleNamespace(data=data, joint_names=names, body_names=bodies)
    return SimpleNamespace(scene={"robot": robot, "feet_ground_contact": sensor},
                           step_dt=.02, physics_dt=.005)


class GaitTests(unittest.TestCase):
    def test_joint_mapping_actual_targets_and_torque_and_terminal_row(self):
        env = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gait.csv"
            log = GaitLog(path, env, source={"phase": "train"})
            log.begin_step()
            log.write(0, terminated=True)
            log.close()
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            metadata = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(float(row["time_s"]), .02)
        self.assertEqual(row["terminated"], "1")
        self.assertEqual(row["truncated"], "0")
        self.assertEqual(metadata["rows"], 1)
        self.assertEqual(metadata["sample_rate_hz"], 50.)
        self.assertEqual(len(metadata["joint_names"]), 12)
        self.assertEqual(metadata["source"]["phase"], "train")
        for name in GaitLog.LEG_JOINTS:
            jid = env.scene["robot"].joint_names.index(name)
            self.assertAlmostEqual(float(row[name + "_pos_rad"]), jid*.01)
            self.assertAlmostEqual(float(row[name + "_target_rad"]), jid*.02)
            self.assertAlmostEqual(float(row[name + "_vel_rad_s"]), jid)
            self.assertAlmostEqual(float(row[name + "_actuator_torque_Nm"]), -jid)
            self.assertAlmostEqual(float(row[name + "_target_error_rad"]), jid*.01)

    def test_foot_frames_velocity_sensor_order_and_contact_sequence(self):
        env = fixture()
        data, sd = env.scene["robot"].data, env.scene["feet_ground_contact"].data
        data.body_link_quat_w[:] = [2**-.5, 0., 0., 2**-.5]  # 90 deg world yaw
        data.body_link_lin_vel_w[0, 2] = [.2, .3, .4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gait.csv"
            log = GaitLog(path, env)
            log.begin_step()
            data.body_link_pos_w[0, 2, 0] += .01
            snapshot = {k: v.copy() for k, v in vars(data).items()}
            log.write(0)
            for key, original in snapshot.items():
                np.testing.assert_array_equal(getattr(data, key), original)
            log.begin_step()
            sd.current_contact_time[:] = [.42, .005]
            sd.current_air_time[:] = 0.
            env.scene["feet_ground_contact"].compute_first_contact = lambda dt: np.array([[False, True]])
            env.scene["feet_ground_contact"].compute_first_air = lambda dt: np.zeros((1, 2))
            log.write(1)
            log.begin_step()
            sd.current_contact_time[:] = 0.
            sd.current_air_time[:] = .005
            log.write(2, truncated=True)
            log.close()
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
        row = rows[0]
        self.assertAlmostEqual(float(row["left_foot_pos_pelvis_x_m"]), .1)
        self.assertAlmostEqual(float(row["left_foot_pos_pelvis_y_m"]), -.01)
        self.assertAlmostEqual(float(row["pelvis_w_yaw_rad"]), np.pi/2)
        self.assertAlmostEqual(float(row["torso_pelvis_yaw_rad"]), 0.)
        self.assertAlmostEqual(float(row["left_foot_pelvis_yaw_rad"]), 0.)
        self.assertAlmostEqual(float(row["left_foot_lin_vel_w_x_m_s"]), .2)
        self.assertAlmostEqual(float(row["left_foot_lin_vel_fd_w_x_m_s"]), .5)
        self.assertAlmostEqual(float(row["left_foot_contact_force_norm_N"]), 5.)
        self.assertAlmostEqual(float(row["right_foot_contact_force_w_z_N"]), -200.)
        self.assertEqual(row["left_foot_liftoff"], "1")
        self.assertEqual(row["single_support"], "1")
        self.assertEqual(rows[1]["left_foot_touchdown"], "1")
        self.assertEqual(rows[1]["double_support"], "1")
        self.assertEqual(rows[2]["flight"], "1")
        self.assertEqual(rows[2]["truncated"], "1")
        self.assertAlmostEqual(float(row["left_foot_last_contact_time_s"]), .3)

    def test_rpy_convention_invalid_quaternion_and_output_guards(self):
        for axis in range(3):
            q = np.zeros(4)
            q[0], q[axis+1] = np.cos(.15), np.sin(.15)
            expected = np.zeros(3)
            expected[axis] = .3
            np.testing.assert_allclose(quaternion_rpy(q*2), expected, atol=1e-12)
        with self.assertRaises(ValueError):
            quaternion_rpy([0., 0., 0., 0.])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gait.csv"
            log = GaitLog(path, fixture())
            with self.assertRaisesRegex(RuntimeError, "begin_step"):
                log.write(0)
            log.close()
            log.close()
            with self.assertRaises(FileExistsError):
                GaitLog(path, fixture())
        env = fixture()
        env.scene["feet_ground_contact"].cfg.reduce = "maxforce"
        with self.assertRaisesRegex(ValueError, "netforce"):
            GaitLog("unused.csv", env)


if __name__ == "__main__":
    unittest.main()
