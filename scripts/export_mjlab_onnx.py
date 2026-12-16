"""Export a trained mjlab SETTLE student checkpoint to policy.onnx + policy.json for CPU MuJoCo sim2sim."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_CFG = ROOT / "cfg/task/G1/G1_settle.yaml"

# Matches gentle_mjlab/robot.py init_state.joint_pos exactly.
G1_DEFAULT_JOINT_POS = {
    r".*_hip_pitch_joint$": -0.28,
    r".*_knee_joint$": 0.5,
    r".*_ankle_pitch_joint$": -0.23,
    r".*_elbow_joint$": 0.87,
    r"^left_shoulder_roll_joint$": 0.16,
    r"^right_shoulder_roll_joint$": -0.16,
    r".*_shoulder_pitch_joint$": 0.35,
}

SENSORLESS_OBS_TERMS = {
    "command": {},
    "heading_command": {},
    "target_joint_pos_obs": {},
    "target_projected_gravity_b": {},
    "root_ang_vel_history": {"history_steps": [0, 1, 2, 3, 4], "noise_std": 0.05},
    "projected_gravity_history": {"history_steps": [0, 1, 2, 3, 4], "noise_std": 0.01},
    "joint_pos_history": {"history_steps": [0, 1, 2, 3, 4, 8], "noise_std": 0.005},
    "prev_actions": {"steps": 3},
}


class StandaloneStudent(nn.Module):
    """Exact mirror of gentle_mjlab.learning.ExportedStudent without rsl_rl/mjlab imports."""

    def __init__(self, state_dict):
        super().__init__()
        self.register_buffer("mean", state_dict["policy_norm._mean"].float().clone())
        self.register_buffer("std", state_dict["policy_norm._std"].float().clone())
        self.estimator = self._build_mlp(state_dict, "estimator.")
        self.head = self._build_mlp(state_dict, "mlp.")

    @staticmethod
    def _build_mlp(state_dict, prefix):
        indices = sorted({
            int(k[len(prefix):].split(".")[0])
            for k in state_dict
            if k.startswith(prefix) and k.endswith(".weight")
        })
        layers = []
        for idx, layer_i in enumerate(indices):
            w = state_dict[f"{prefix}{layer_i}.weight"].float()
            b = state_dict[f"{prefix}{layer_i}.bias"].float()
            lin = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            layers.append(lin)
            if idx < len(indices) - 1:
                layers.append(nn.ELU())
        return nn.Sequential(*layers)

    def forward(self, policy):
        x = (policy - self.mean) / (self.std + 1e-2)
        return self.head(torch.cat([x, self.estimator(x)], dim=-1))


def resolve_pattern_values(joint_names, pattern_map, default=0.0):
    values = []
    for name in joint_names:
        val = default
        for pattern, v in pattern_map.items():
            if re.match(pattern, name):
                val = float(v)
                break
        values.append(val)
    return values


def export_onnx(checkpoint_path: Path, output_dir: Path, student_jit_path: Path | None = None):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("settle_schema") != 2:
        raise ValueError(f"Expected settle_schema=2, got {ckpt.get('settle_schema')!r}")
    if ckpt.get("student_variant") == "oracle":
        raise ValueError("Oracle uses privileged velocity and cannot be deployed sensorlessly")
    phase = ckpt.get("settle_phase")
    if phase not in ("adapt", "finetune"):
        raise ValueError(f"Sim2sim requires an adapt/finetune student checkpoint, got phase={phase!r}")
    joint_names = list(ckpt["joint_names"])
    if len(joint_names) != 29:
        raise ValueError(f"Expected 29 G1 joints, got {len(joint_names)}")

    task_yaml = checkpoint_path.parent / "task.yaml"
    cfg_path = task_yaml if task_yaml.is_file() else DEFAULT_TASK_CFG
    cfg = yaml.safe_load(cfg_path.read_text())

    # Prefer StandaloneStudent from actor_state_dict (clean ONNX graph); cross-check
    # against student_policy.pt JIT if present beside checkpoint.
    model = StandaloneStudent(ckpt["actor_state_dict"]).eval()
    policy_dim = int(model.mean.shape[-1])
    dummy = torch.zeros(1, policy_dim, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(dummy)
    action_dim = int(ref_out.shape[-1])

    jit_path = student_jit_path or (checkpoint_path.parent / "student_policy.pt")
    if jit_path.is_file():
        jit_model = torch.jit.load(str(jit_path), map_location="cpu").eval()
        test_x = torch.randn(4, policy_dim, dtype=torch.float32)
        with torch.no_grad():
            diff = (model(test_x) - jit_model(test_x)).abs().max().item()
        print(f"[Export] Verified StandaloneStudent vs {jit_path.name}: max_abs_diff={diff:.2e}")
        if diff > 1e-4:
            raise RuntimeError(f"StandaloneStudent diverged from {jit_path.name}: max_abs_diff={diff}")

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "policy.onnx"
    export_kwargs = dict(
        input_names=["policy"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(onnx_path), **export_kwargs)

    # Verify ONNX vs PyTorch if onnxruntime is available.
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        test_x = torch.randn(1, policy_dim, dtype=torch.float32)
        with torch.no_grad():
            pt_y = model(test_x).numpy()
        ort_y = sess.run(["action"], {"policy": test_x.numpy()})[0]
        ort_diff = float(np.max(np.abs(pt_y - ort_y)))
        print(f"[Export] Verified ONNX vs PyTorch: max_abs_diff={ort_diff:.2e}")
        if ort_diff > 1e-4:
            raise RuntimeError(f"ONNX output diverged from PyTorch: max_abs_diff={ort_diff}")
    except ImportError:
        print("[Export] onnxruntime not installed in this env; skipped ORT numerical check")

    default_joint_pos = resolve_pattern_values(joint_names, G1_DEFAULT_JOINT_POS, default=0.0)
    action_scaling = resolve_pattern_values(joint_names, cfg["action"]["action_scaling"], default=1.0)
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

    meta = {
        "phase": phase,
        "source": "mjlab",
        "checkpoint": str(checkpoint_path.resolve()),
        "settle_schema": int(ckpt["settle_schema"]),
        "settle_task_revision": int(ckpt.get("settle_task_revision", 0)),
        "in_keys": ["policy"],
        "in_shapes": [[1, policy_dim]],
        "out_keys": ["action"],
        "out_shapes": [[1, action_dim]],
        "normalization_included": True,
        "deterministic": True,
        "root_velocity_point": "link",
        "heading_mode": str(cfg.get("command", {}).get("heading_mode", "fixed")),
        "heading_turn_gain": float(cfg.get("command", {}).get("heading_turn_gain", 1.2)),
        "control_dt": 0.02,
        "isaac_physics_dt": 0.005,
        "joint_names": joint_names,
        "action_joint_names": joint_names,
        "default_joint_pos": default_joint_pos,
        "resolved_action_scaling": action_scaling,
        "observation_terms": SENSORLESS_OBS_TERMS,
        "onnx_sha256": sha256,
    }
    meta_path = output_dir / "policy.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[Export] Saved: {onnx_path}")
    print(f"[Export] Saved: {meta_path}")
    return onnx_path, meta_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to mjlab student checkpoint_final.pt / model_*.pt")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write policy.onnx and policy.json")
    parser.add_argument("--student-jit", type=Path, help="Optional student_policy.pt for cross-verification")
    args = parser.parse_args()
    export_onnx(args.checkpoint, args.output_dir, args.student_jit)


if __name__ == "__main__":
    main()
