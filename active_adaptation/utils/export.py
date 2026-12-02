"""Tensor-only deterministic PPO inference, independent of Isaac at runtime."""

import copy
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn


class DeploymentPolicy(nn.Module):
    """Return raw action means; scaling, delay, filtering and PD are external."""

    def __init__(self, policy, vecnorm):
        super().__init__()
        self.phase = policy.cfg.phase
        self.is_teacher = self.phase == "train"
        if self.phase not in {"train", "adapt", "finetune"}:
            raise ValueError(f"Unsupported export phase: {self.phase}")

        def unwrap(module):
            return module.module if isinstance(module, nn.parallel.DistributedDataParallel) else module

        encoder = policy.encoder_priv if self.is_teacher else policy.adapt_module
        actor = unwrap(policy.actor_teacher if self.is_teacher else policy.actor_student)
        # PPO ProbabilisticActor contains [CatTensors, feature MLP, Actor].
        actor_net = actor.module[0]
        action_head = actor_net[2].module
        if action_head.predict_std:
            raise ValueError("Deployment export requires the PPO fixed-std action head")
        encoder = unwrap(encoder)
        self.encoder = copy.deepcopy(encoder[0].module if self.is_teacher else encoder.module)
        self.actor_mlp = copy.deepcopy(actor_net[1].module)
        self.action_mean = copy.deepcopy(action_head.actor_mean)
        self.input_names = ["policy", "priv"] if self.is_teacher else ["policy"]
        for key in self.input_names:
            self.register_buffer(f"{key}_loc", vecnorm.loc[key].detach().clone())
            self.register_buffer(f"{key}_scale", vecnorm.scale[key].detach().clone())
        self.cpu().eval().requires_grad_(False)

    def forward(self, policy, priv=None):
        obs = (policy - self.policy_loc) / self.policy_scale
        if self.is_teacher:
            latent = self.encoder((priv - self.priv_loc) / self.priv_scale)
        else:
            latent = self.encoder(obs)
        return self.action_mean(self.actor_mlp(torch.cat([obs, latent], dim=-1)))


@torch.inference_mode()
def export_onnx(module, inputs, path, meta=None):
    """Save ONNX/TorchScript after checker and numerical parity pass.

    Use the legacy exporter: the Torch 2.7 dynamo/onnxscript path can fail
    serializing Gemm's boolean transB as an INT attribute.
    """
    import onnx
    import onnxruntime as ort

    path = Path(path)
    if path.suffix != ".onnx":
        raise ValueError(f"Export path must end with .onnx, got {path}.")
    module = module.cpu().eval()
    inputs = tuple(value.detach().cpu() for value in inputs)
    names = list(module.input_names)
    if len(inputs) != len(names):
        raise ValueError(f"Expected inputs {names}, got {len(inputs)} tensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(meta or {})
    metadata.update(
        in_keys=names, out_keys=["action"],
        in_shapes=[list(value.shape) for value in inputs],
        phase=module.phase, deterministic=True, normalization_included=True,
        action_semantics="raw action mean; apply joint scaling, filtering, delay and PD externally",
        torchscript=True, onnx_opset=17, exporter="torch.onnx.export(dynamo=False)",
        versions={"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    )
    # Keep failed or half-written exports out of the final artifact paths.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=path.parent) as tmp:
        tmp_onnx = Path(tmp) / path.name
        torch.onnx.export(
            module, inputs, str(tmp_onnx), dynamo=False, opset_version=17,
            input_names=names, output_names=["action"],
            dynamic_axes={name: {0: "batch"} for name in names + ["action"]},
        )
        onnx.checker.check_model(str(tmp_onnx))
        session = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
        if [item.name for item in session.get_inputs()] != names:
            raise RuntimeError("ONNX input names do not match the deployment observation contract")
        generator = torch.Generator().manual_seed(0)
        cases = [inputs, tuple(getattr(module, f"{key}_loc").expand_as(value).clone()
                               for key, value in zip(names, inputs))]
        for batch in (1, 3):
            cases.append(tuple(
                torch.randn((batch, *value.shape[1:]), generator=generator, dtype=value.dtype)
                * getattr(module, f"{key}_scale") + getattr(module, f"{key}_loc")
                for key, value in zip(names, inputs)
            ))
        traced = torch.jit.trace(module, inputs)
        tmp_pt = Path(tmp) / "policy.pt"
        traced.save(str(tmp_pt))
        reloaded = torch.jit.load(str(tmp_pt)).eval()
        max_error = 0.0
        for values in cases:
            expected = module(*values).numpy()
            actual = session.run(["action"], {k: v.numpy() for k, v in zip(names, values)})[0]
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise RuntimeError("Export verification produced non-finite actions")
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(reloaded(*values).numpy(), expected, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        metadata["out_shapes"] = [list(module(*inputs).shape)]
        metadata["verification"] = dict(cases=len(cases), max_abs_error=max_error, rtol=1e-4, atol=1e-5)
        tmp_json = Path(tmp) / "policy.json"
        tmp_json.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
        os.replace(tmp_onnx, path)
        os.replace(tmp_pt, path.with_suffix(".pt"))
        os.replace(tmp_json, path.with_suffix(".json"))
    print(f"[Export] Numerical parity passed ({len(cases)} cases, max abs error={max_error:.3g})")
    print(f"Exported ONNX model to {path}.")
    print(f"Exported TorchScript model to {path.with_suffix('.pt')}.")
    print(f"Exported metadata to {path.with_suffix('.json')}.")
    return metadata
