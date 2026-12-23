"""Train G1 SETTLE without Isaac: teacher, adaptation, and student fine tuning."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from importlib.metadata import version
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("settle", "carry"),
                        help="Task preset: 'settle' (original baseline) or 'carry' (Plan B adjustable pose + dual-spring carry). Defaults to checkpoint task or 'settle'.")
    parser.add_argument("--phase", choices=("train", "adapt", "finetune"), default="train")
    parser.add_argument("--student-variant", choices=("implicit", "aux", "oracle"),
                        help="Default implicit for adaptation, otherwise inherit checkpoint")
    parser.add_argument("--aux-weight", type=float, help="Adaptation Huber+BCE multiplier (default 0.1)")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--steps-per-env", type=int, default=32)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue the same phase, including optimizers/curriculum")
    parser.add_argument("--warm-start", action="store_true", help="Load same-phase weights with fresh optimizers after task/reward changes")
    parser.add_argument("--warm-start-std", type=float, default=0.35, help="Minimum exploration action std after --warm-start (default 0.35; 0 keeps checkpoint std)")
    parser.add_argument("--learning-rate", type=float, help="Initial rate for fresh/warm-start training (cannot override resume)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--save-interval", type=int, default=150)
    parser.add_argument("--no-randomization", action="store_true",
                        help="Disable model parameters/motor offset randomization; sensor noise and action delay remain")
    args = parser.parse_args()
    if args.phase != "train" and args.checkpoint is None:
        parser.error("--phase adapt/finetune requires --checkpoint from the preceding mjlab phase")
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.warm_start and args.checkpoint is None:
        parser.error("--warm-start requires --checkpoint")
    if args.resume and (args.warm_start or args.learning_rate is not None):
        parser.error("--resume cannot reset weights/learning rate; use --warm-start")
    if args.learning_rate is not None and not 0 < args.learning_rate < 1:
        parser.error("--learning-rate must be between zero and one")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if min(args.num_envs, args.iterations, args.steps_per_env, args.minibatches, args.save_interval) <= 0:
        parser.error("Environment, iteration, rollout, minibatch and save counts must be positive")
    if args.num_envs * args.steps_per_env < args.minibatches:
        parser.error("The rollout must contain at least one sample per minibatch")
    return args


def main():
    args = parse_args()
    import torch
    import yaml
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from gentle_mjlab.env_cfg import make_env_cfg
    from gentle_mjlab.learning import SettleRunner, runner_config
    from gentle_mjlab.task import task_config_path
    from gentle_mjlab.observations import SETTLE_SCHEMA

    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else None
    saved = checkpoint or {}
    saved_task_name = saved.get("settle_task", "settle")
    args.task = args.task or saved_task_name
    if args.checkpoint and not args.warm_start and saved_task_name != args.task:
        raise ValueError(
            f"Checkpoint belongs to task {saved_task_name!r}, not {args.task!r}; "
            "pass --warm-start to transfer weights across tasks"
        )
    task_cfg_file = task_config_path(args.task)
    args.student_variant = args.student_variant or saved.get("student_variant", "implicit")
    if args.phase == "train" and args.student_variant != "implicit":
        raise ValueError("Student variants start at --phase adapt")
    if args.aux_weight is not None and (args.student_variant != "aux" or not 0 < args.aux_weight < float("inf")):
        raise ValueError("--aux-weight requires the aux variant and a positive finite value")
    if args.aux_weight is None:
        args.aux_weight = saved.get("aux_weight", 0.1)
    cfg = make_env_cfg(args.num_envs, args.seed, args.phase != "train",
                       args.iterations * args.steps_per_env, not args.no_randomization,
                       student_variant=args.student_variant, task_name=args.task)
    log_dir = args.log_dir or Path("outputs/mjlab") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}-{args.task}-{args.phase}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
    (log_dir / "task.yaml").write_text(task_cfg_file.read_text())
    (log_dir / "versions.json").write_text(json.dumps({name: version(name) for name in
        ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch")}, indent=2))
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device))
    try:
        agent = runner_config(args.phase, args.iterations, args.steps_per_env, args.minibatches,
                              args.student_variant, args.aux_weight)
        if args.learning_rate is not None:
            agent["algorithm"]["learning_rate"] = args.learning_rate
        agent["save_interval"], agent["seed"] = args.save_interval, args.seed
        runner = SettleRunner(env, agent, str(log_dir), args.device)
        if args.checkpoint:
            if checkpoint.get("settle_schema") != SETTLE_SCHEMA:
                raise ValueError("Expected SETTLE schema 2 without student root velocity; retrain from teacher. Old mjlab/Isaac checkpoints are incompatible.")
            if checkpoint["joint_names"] != list(env.unwrapped.scene["robot"].joint_names):
                raise ValueError("Checkpoint joint order differs from this model")
            previous = checkpoint["settle_phase"]
            expected = args.phase if (args.resume or args.warm_start) else {"adapt": "train", "finetune": "adapt"}.get(args.phase)
            if previous != expected:
                raise ValueError(f"Expected a {expected!r} checkpoint, received {previous!r}")
            if args.resume:
                saved_task = args.checkpoint.parent / "task.yaml"
                if not saved_task.is_file() or yaml.safe_load(saved_task.read_text()) != yaml.safe_load(task_cfg_file.read_text()):
                    raise ValueError("Full resume requires the unchanged task.yaml beside the checkpoint; use --warm-start after task changes")
                runner.load(str(args.checkpoint), map_location=args.device)
                term = env.unwrapped.command_manager.get_term("settle")
                term.cfg.curriculum_steps = checkpoint["curriculum_steps"]
                term.task.step_schedule(env.unwrapped.common_step_counter / max(term.cfg.curriculum_steps, 1))
            else:
                runner.alg.load(checkpoint, {"actor": True, "critic": True}, strict=True)
                if args.warm_start:
                    # Mature weights changing rewards should not silently
                    # restart the gentle-load curriculum from its beginning.
                    term = env.unwrapped.command_manager.get_term("settle")
                    term.cfg.curriculum_steps = 1
                    term.task.step_schedule(1.)
                    if args.warm_start_std is not None and args.warm_start_std > 0.0:
                        dist = runner.alg.actor.distribution
                        with torch.no_grad():
                            if hasattr(dist, "std_param"):
                                dist.std_param.clamp_min_(float(args.warm_start_std))
                            elif hasattr(dist, "log_std_param"):
                                lo = torch.log(torch.tensor(float(args.warm_start_std), device=dist.log_std_param.device))
                                dist.log_std_param.clamp_min_(lo)
        runner.learn(args.iterations, init_at_random_ep_len=False)
        final = log_dir / "checkpoint_final.pt"
        runner.save(str(final))
        if args.phase != "train" and args.student_variant != "oracle":
            student = runner.alg.get_policy().as_jit().eval().cpu()
            torch.jit.script(student).save(str(log_dir / "student_policy.pt"))
        print(f"SETTLE checkpoint: {final.resolve()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
