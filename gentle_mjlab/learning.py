"""SETTLE teacher -> latent adaptation -> student PPO using upstream RSL-RL."""

from copy import deepcopy
from dataclasses import asdict

import torch
from torch import nn
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, MLP
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg

from .observations import SETTLE_SCHEMA, SETTLE_TASK_REVISION


class SettleActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, phase="train", **kwargs):
        self.policy_dim = obs["policy"].shape[-1]
        self.priv_dim = obs["priv"].shape[-1]
        self.phase = phase
        kwargs["obs_normalization"] = False
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.policy_norm = EmpiricalNormalization(self.policy_dim)
        self.priv_norm = EmpiricalNormalization(self.priv_dim)
        self.encoder_priv = MLP(self.priv_dim, 256, (256,), "elu")
        self.estimator = MLP(self.policy_dim, 256, (512, 256), "elu")
        self.encoder_priv.init_weights(.01)
        self.estimator.init_weights(.01)

    def _get_latent_dim(self):
        return self.policy_dim + 256

    def get_latent(self, obs, masks=None, hidden_state=None):
        policy = self.policy_norm(obs["policy"])
        if self.phase == "train":
            feature = self.encoder_priv(self.priv_norm(obs["priv"]))
        else:
            # Student inference works with ONLY the policy observation group.
            feature = self.estimator(policy)
        return torch.cat([policy, feature], -1)

    def update_normalization(self, obs):
        if self.phase == "train":
            self.policy_norm.update(obs["policy"])
            self.priv_norm.update(obs["priv"])

    def adaptation_loss(self, obs):
        with torch.no_grad():
            target = self.encoder_priv(self.priv_norm(obs["priv"]))
        prediction = self.estimator(self.policy_norm(obs["policy"]))
        return nn.functional.mse_loss(prediction, target)

    def as_jit(self):
        return ExportedStudent(self)


class ExportedStudent(nn.Module):
    """The exported student accepts proprioception only, including its histories."""

    def __init__(self, actor):
        super().__init__()
        self.normalizer = deepcopy(actor.policy_norm)
        self.estimator = deepcopy(actor.estimator)
        self.head = deepcopy(actor.mlp)
        self.output = actor.distribution.as_deterministic_output_module()

    def forward(self, policy):
        x = self.normalizer(policy)
        return self.output(self.head(torch.cat([x, self.estimator(x)], -1)))


class SettlePPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimator_optimizer = torch.optim.Adam(self._raw_actor.estimator.parameters(), lr=self.learning_rate)
        if self._raw_actor.phase == "adapt":
            for name, param in self._raw_actor.named_parameters():
                param.requires_grad_(name.startswith("estimator."))
            self.critic.requires_grad_(False)
        elif self._raw_actor.phase == "finetune":
            self._raw_actor.encoder_priv.requires_grad_(False)

    def update(self):
        actor = self._raw_actor
        loss_value = 0.
        if actor.phase in {"train", "adapt"}:
            count = 0
            for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
                loss = actor.adaptation_loss(batch.observations)
                self.estimator_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.estimator.parameters(), self.max_grad_norm)
                self.estimator_optimizer.step()
                loss_value += loss.detach().item()
                count += 1
            loss_value /= max(count, 1)
        if actor.phase == "adapt":
            self.storage.clear()
            return {"adaptation": loss_value, **self._tracking_diagnostics()}
        result = super().update()
        result["adaptation"] = loss_value
        result.update(self._tracking_diagnostics())
        return result

    def _tracking_diagnostics(self):
        provider = getattr(self, "settle_diagnostics", None)
        return provider() if provider is not None else {}

    def process_env_step(self, obs, rewards, dones, extras):
        if self._raw_actor.phase != "train":
            # Frozen teacher-era critic normalization during adaptation/fine tune.
            self.critic.obs_normalizer.eval()
        return super().process_env_step(obs, rewards, dones, extras)

    def save(self):
        state = super().save()
        state["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        state["settle_phase"] = self._raw_actor.phase
        state["settle_schema"] = SETTLE_SCHEMA
        state["settle_task_revision"] = SETTLE_TASK_REVISION
        return state

    def load(self, loaded_dict, load_cfg=None, strict=True):
        if loaded_dict.get("settle_schema") != SETTLE_SCHEMA:
            raise ValueError(
                "Expected SETTLE schema 2 (student without root linear velocity). "
                "Schema 1/Isaac checkpoints are incompatible; retrain teacher -> adapt -> finetune."
            )
        restore_optimizers = load_cfg is None or load_cfg.get("optimizer", False)
        if restore_optimizers:
            if loaded_dict.get("settle_phase") != self._raw_actor.phase:
                raise ValueError("Full resume requires the same phase")
            if loaded_dict.get("settle_task_revision") != SETTLE_TASK_REVISION:
                raise ValueError("Task/reward revision changed; use --warm-start, not --resume")
            if "estimator_optimizer_state_dict" not in loaded_dict:
                raise ValueError("Cannot resume without the estimator optimizer state")
        result = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer", False):
            if "estimator_optimizer_state_dict" in loaded_dict:
                self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        if restore_optimizers:
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
        return result


def runner_config(phase="train", iterations=30_000, steps=32, minibatches=8):
    cfg = RslRlOnPolicyRunnerCfg()
    cfg.experiment_name = "g1_settle_mjlab"
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.num_steps_per_env, cfg.max_iterations = steps, iterations
    cfg.obs_groups = {"actor": ("policy", "priv"), "critic": ("policy", "priv", "priv_critic")}
    cfg.actor.class_name = "gentle_mjlab.learning:SettleActor"
    cfg.actor.hidden_dims = (512, 512, 256)
    cfg.actor.distribution_cfg = {"class_name": "GaussianDistribution", "init_std": 1., "std_type": "log"}
    cfg.critic.hidden_dims = (512, 512, 256)
    cfg.critic.obs_normalization = True
    cfg.algorithm.class_name = "gentle_mjlab.learning:SettlePPO"
    cfg.algorithm.learning_rate = 1.e-4 if phase == "finetune" else 3.e-4
    cfg.algorithm.desired_kl = .02
    cfg.algorithm.num_mini_batches = minibatches
    cfg.algorithm.entropy_coef = .002 if phase == "finetune" else .005
    result = asdict(cfg)
    result["actor"]["phase"] = phase
    return result


class SettleRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.alg.settle_diagnostics = self._settle_diagnostics

    def _settle_diagnostics(self):
        env = self.env.unwrapped
        diagnostics = env.command_manager.get_term("settle").task.tracking_diagnostics()
        if "gait" in env.reward_manager.active_terms:
            gait = env.reward_manager.get_term_cfg("gait").func
            diagnostics.update(gait.tracking_diagnostics())
        return diagnostics

    def save(self, path, infos=None):
        # Avoid the stock flat-MLP ONNX exporter: this actor has an encoder.
        model = self.alg.save()
        # RSL stores the last zero-based index during learn(); resume must
        # start at the next update, including the final explicit save.
        model.update(iter=self.current_learning_iteration + 1,
                     infos={**(infos or {}), "env_state": {"common_step_counter": self.env.unwrapped.common_step_counter}},
                     settle_schema=SETTLE_SCHEMA, settle_task_revision=SETTLE_TASK_REVISION,
                     joint_names=list(self.env.unwrapped.scene["robot"].joint_names),
                     curriculum_steps=self.env.unwrapped.command_manager.get_term("settle").cfg.curriculum_steps)
        torch.save(model, path)
