"""Server-side SETTLE runtime checks; creates no viewer and runs no training."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from gentle_mjlab.env_cfg import make_env_cfg

    env = ManagerBasedRlEnv(make_env_cfg(num_envs=2, randomize=False), device=args.device)
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        term = env.command_manager.get_term("settle")
        c = term.task
        assert robot.num_joints == 29, robot.joint_names
        assert len(c.hand_force_indices) == 2
        assert env.scene["feet_ground_contact"].data.force_history.shape == (2, 2, 4, 3)
        for value in obs.values():
            assert value.shape[0] == 2 and torch.isfinite(value).all()
        assert obs['policy'].shape == (2, 326)
        assert obs['priv'].shape == (2, 487)
        print(json.dumps({"observations": {k: list(v.shape) for k, v in obs.items()},
            "joint_names": list(robot.joint_names),
            "force_bodies": [robot.body_names[i] for i in c.force_apply_idx_asset.tolist()],
            "physics_dt": env.physics_dt, "control_dt": env.step_dt}, indent=2))

        action = torch.zeros(2, env.action_manager.total_action_dim, device=args.device)
        # Turn the second robot by 90 degrees; the stable load must stay +X.
        pose = robot.data.root_link_pose_w.clone()
        pose[1, 3:7] = torch.tensor([2**-.5, 0., 0., 2**-.5], device=args.device)
        robot.write_root_link_pose_to_sim(pose)
        env.sim.forward()
        c.set_eval_force_schedule("stable")
        c.set_eval_spring(safe_force=10., body_names=["right_wrist_yaw_link"])
        for magnitude in (10., 15., 25.):
            c.set_eval_stable_force(magnitude, [1., 0., 0.])
            # Runtime overrides are applied between control intervals;
            # refresh the reference before executing the newly chosen load.
            c.before_update()
            for _ in range(2):
                obs, reward, terminated, truncated, _ = env.step(action)
                assert not (terminated | truncated).any(), "Robot terminated during short load check"
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in obs.values())
                expected = torch.tensor([[magnitude, 0., 0.]], device=args.device).expand(2, -1)
                torch.testing.assert_close(robot.data.body_external_wrench[..., :3].sum(1), expected)
            assert env.action_manager.get_term("joint_pos").substep == 4

        # Explicit partial reset must not shift another environment's history
        # or advance its deterministic force schedule.
        age = c.eval_force_step[1].clone()
        history = term.proprio.history["joint"][1].clone()
        env.reset(env_ids=torch.tensor([0], device=args.device))
        torch.testing.assert_close(c.eval_force_step[1], age)
        torch.testing.assert_close(term.proprio.history["joint"][1], history)
        assert c.eval_force_step[0] == 0

        c.set_eval_force_schedule("off")
        c.before_update()
        env.step(action)
        torch.testing.assert_close(robot.data.body_external_wrench, torch.zeros_like(robot.data.body_external_wrench))
        print("PASS: reset, finite observations/rewards, world loads, four substeps, partial reset, release")
    finally:
        env.close()


if __name__ == "__main__":
    main()
