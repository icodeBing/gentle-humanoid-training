"""Replay loading, time/force alignment, output and CLI checks without GPU."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from gentle_mjlab.observations import SETTLE_SCHEMA
from gentle_mjlab.replay import (ReplayLog, VideoWriter, checkpoint_phase, configure_load,
                                draw_forces, frame_count, hud_lines, policy_input)
from test_mjlab_settle import port_command


spec = importlib.util.spec_from_file_location("eval_mjlab", Path(__file__).resolve().parents[1] / "scripts/eval_mjlab.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class ReplayTests(unittest.TestCase):
    def test_checkpoint_phase_and_privileged_boundary(self):
        obs = {"policy": torch.zeros(1, 326), "priv": torch.ones(1, 487)}
        for phase in ("train", "adapt", "finetune"):
            state = dict(settle_schema=SETTLE_SCHEMA, settle_phase=phase,
                         joint_names=["joint_a"], actor_state_dict={})
            self.assertEqual(checkpoint_phase(state, ["joint_a"]), phase)
            inputs = policy_input(obs, phase)
            self.assertEqual(set(inputs), {"policy", "priv"} if phase == "train" else {"policy"})
            with self.assertRaisesRegex(ValueError, "order"):
                checkpoint_phase(state, ["joint_b"])
        with self.assertRaisesRegex(ValueError, "schema"):
            checkpoint_phase({"policy": {}}, ["joint_a"])

    def test_cli_and_force_alias_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            ckpt.touch()
            args = cli.parse_args(["--checkpoint", str(ckpt), "--video", "--show-force",
                "--duration", "20", "--settle-force-mode", "stable",
                "--settle-force-magnitude", "10", "--settle-force-direction", "1", "0", "0",
                "--settle-force-bodies", "left_hand_mimic", "--settle-safe-force", "15",
                "--settle-force-start", ".04", "--settle-force-end", ".12", "--settle-force-ramp", ".04"])
        _, c = port_command()
        # Match the MJCF hand proxy names, preserving all other task equations.
        c.asset.body_names[4:6] = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
        self.assertEqual(configure_load(c, args), ["left_wrist_yaw_link"])
        magnitudes = []
        for _ in range(8):
            c.before_update()
            for substep in range(4):
                c.step(substep)
            magnitudes.append(c.force_applied_w.sum(1).norm().item())
        np.testing.assert_allclose(magnitudes, [0., 0., 0., 5., 10., 5., 0., 0.], atol=1e-4)
        self.assertEqual(float(c.safe_force_limit[0, 0]), 10.)  # No reset was performed in this tensor fixture.
        self.assertEqual(c.eval_safe_force, 15.)
        self.assertEqual(c.load_curriculum_scale, 1.)

    def test_csv_logs_executed_reference_not_next_reference(self):
        _, c = port_command(magnitude=25.)
        c.before_update()
        c.step(0)
        reference = torch.tensor([[.1, .2, 0.]])
        c.root_vel_ref_w[:] = 99.
        robot = SimpleNamespace(body_names=c.asset.body_names, data=SimpleNamespace(
            root_link_pos_w=torch.zeros(1, 3), root_link_lin_vel_w=torch.zeros(1, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            log = ReplayLog(Path(tmp) / "forces.csv")
            log.write(.02, c, robot, reference, 1., True, False)
            log.close()
            with (Path(tmp) / "forces.csv").open() as saved:
                rows = list(csv.DictReader(saved))
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(float(rows[0]["ref_vx_m_s"]), .1)
        self.assertEqual(sum(float(row["fx_N"]) for row in rows), 25.)
        self.assertEqual(rows[0]["terminated"], "True")
        self.assertIn("0.100", hud_lines(.02, "train", c, robot, reference)[2])

    def test_csv_preserves_executed_hand_reference_and_velocity_point(self):
        _,c=port_command(magnitude=10.)
        c.threshold_following=c.link_velocity_tracking=True
        c.before_update();held=ReplayLog.capture(c);c.step(0)
        robot=SimpleNamespace(body_names=c.asset.body_names,data=SimpleNamespace(
            root_link_pos_w=torch.zeros(1,3),root_link_lin_vel_w=torch.zeros(1,3)))
        c.asset.data.body_link_lin_vel_w=torch.full((1,7,3),.25)
        c.asset.data.body_lin_vel_w=torch.full((1,7,3),-5.)
        c.asset.data.body_pos_w[0,5,0]=.01
        c.force_keypoint_w.fill_(99)
        with tempfile.TemporaryDirectory() as tmp:
            log=ReplayLog(Path(tmp)/'forces.csv')
            log.write(.02,c,robot,torch.zeros(1,3),1.,False,False,held);log.close()
            with (Path(tmp)/'forces.csv').open() as saved:rows=list(csv.DictReader(saved))
        row=rows[5]
        self.assertEqual(row['hand_velocity_point'],'link')
        self.assertAlmostEqual(float(row['hand_vel_actual_x_m_s']),.25)
        self.assertAlmostEqual(float(row['hand_vel_com_x_m_s']),-5.)
        self.assertAlmostEqual(float(row['hand_vel_fd_x_m_s']),.5)
        self.assertAlmostEqual(float(row['hand_pos_ref_x_m']),held['position'][0,5,0].item())

    def test_random_replay_keeps_stiffness_and_body_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            ckpt.touch()
            args = cli.parse_args(["--checkpoint", str(ckpt), "--settle-force-mode", "random"])
        _, c = port_command()
        self.assertIsNone(configure_load(c, args))
        self.assertIsNone(c.eval_spring_k)
        self.assertIsNone(c.eval_spring_offset)
        self.assertTrue(c.eval_force_body_mask.all())
        self.assertEqual(c.eval_force_schedule["mode"], "random")

    def test_arrows_start_at_com_and_keep_world_direction(self):
        _, c = port_command(magnitude=25.)
        c.before_update()
        c.step(0)
        arrows = []
        robot = SimpleNamespace(body_names=c.asset.body_names, data=SimpleNamespace(
            body_com_pos_w=torch.ones(1, 7, 3)))
        viewer = SimpleNamespace(env_idx=0, add_arrow=lambda start, end, color, **kw: arrows.append((start, end)))
        draw_forces(viewer, c, robot)
        self.assertEqual(len(arrows), 1)
        np.testing.assert_allclose(arrows[0][0], [1., 1., 1.])
        np.testing.assert_allclose(arrows[0][1] - arrows[0][0], [.375, 0., 0.])

    def test_video_encodes_hud_and_exact_frame_count(self):
        import imageio_ffmpeg

        self.assertEqual(frame_count(20., .02), 1000)
        self.assertEqual(frame_count(.021, .02), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.mp4"
            writer = VideoWriter(path, 320, 240, 50.)
            for _ in range(3):
                writer.write(np.zeros((240, 320, 3), dtype=np.uint8), ["train | t=0.02 s", "World force: 10 N"])
            writer.close()
            self.assertEqual(writer.frames, 3)
            count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
            self.assertEqual(count, 3)
            self.assertGreater(path.stat().st_size, 1000)

    def test_viser_cli_arguments_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            ckpt.touch()
            args = cli.parse_args(["--checkpoint", str(ckpt), "--viser", "--viser-port", "8081"])
            self.assertTrue(args.viser)
            self.assertEqual(args.viser_host, "127.0.0.1")
            self.assertEqual(args.viser_port, 8081)
            with self.assertRaises(SystemExit):
                cli.parse_args(["--checkpoint", str(ckpt), "--viser", "--video"])
            with self.assertRaises(SystemExit):
                cli.parse_args(["--checkpoint", str(ckpt), "--viser", "--viser-port", "0"])


if __name__ == "__main__":
    unittest.main()
