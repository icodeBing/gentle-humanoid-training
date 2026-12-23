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
from .symmetry import G1SettleMirrorHelper


class SettleActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, phase="train",
                 student_variant="implicit", aux_weight=0.1, **kwargs):
        if student_variant not in ("implicit", "aux", "oracle") or (phase == "train" and student_variant != "implicit"):
            raise ValueError("Use the shared implicit teacher before selecting a student variant")
        self.student_variant = student_variant
        self.aux_weight = aux_weight
        self.policy_dim = obs["policy"].shape[-1]
        self.priv_dim = obs["priv"].shape[-1]
        self.phase = phase
        kwargs["obs_normalization"] = False
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.policy_norm = EmpiricalNormalization(self.policy_dim)
        self.priv_norm = EmpiricalNormalization(self.priv_dim)
        self.encoder_priv = MLP(self.priv_dim, 256, (256,), "elu")
        self.estimator = MLP(self.policy_dim + (3 if student_variant == "oracle" else 0), 256, (512, 256), "elu")
        self.encoder_priv.init_weights(.01)
        self.estimator.init_weights(.01)
        self.aux_head = None
        if student_variant == "aux":
            self.aux_head = MLP(256, 6, (128,), "elu")
            self.register_buffer("aux_scale", torch.tensor([10., 10., 10., .5, .5]), persistent=False)

    def student_feature(self, policy, obs):
        if self.student_variant == "oracle":
            policy = torch.cat((policy, obs["oracle_velocity"]), dim=-1)
        return self.estimator(policy)

    def predict_aux(self, policy):
        """Return N, m/s and probability from raw 326D observations only."""
        raw = self.aux_head(self.estimator(self.policy_norm(policy)))
        return torch.cat((raw[..., :5] * self.aux_scale, raw[..., 5:].sigmoid()), dim=-1)

    def initialize_student(self, teacher_state):
        # Keep strict loading for every shared key, including normalization.
        state = teacher_state.copy()
        if self.aux_head is not None:
            state.update({"aux_head." + k: v for k, v in self.aux_head.state_dict().items()})
        if self.student_variant == "oracle":
            state["estimator.0.weight"] = nn.functional.pad(state["estimator.0.weight"], (0, 3))
        return state

    def _get_latent_dim(self):
        return self.policy_dim + 256

    def get_latent(self, obs, masks=None, hidden_state=None):
        policy = self.policy_norm(obs["policy"])
        if self.phase == "train":
            feature = self.encoder_priv(self.priv_norm(obs["priv"]))
        else:
            feature = self.student_feature(policy, obs)
        return torch.cat([policy, feature], -1)

    def update_normalization(self, obs):
        if self.phase == "train":
            self.policy_norm.update(obs["policy"])
            self.priv_norm.update(obs["priv"])

    def adaptation_terms(self, obs):
        with torch.no_grad():
            target = self.encoder_priv(self.priv_norm(obs["priv"]))
        feature = self.student_feature(self.policy_norm(obs["policy"]), obs)
        latent = nn.functional.mse_loss(feature, target)
        if self.aux_head is None:
            return {"adaptation": latent}
        raw = self.aux_head(feature)
        labels = obs["aux_target"].detach()
        regression = nn.functional.huber_loss(raw[..., :5], labels[..., :5] / self.aux_scale)
        classification = nn.functional.binary_cross_entropy_with_logits(raw[..., 5], labels[..., 5])
        return {"adaptation": latent + self.aux_weight * (regression + classification),
                "latent_mse": latent, "aux_huber": regression, "aux_bce": classification}

    def adaptation_loss(self, obs):
        return self.adaptation_terms(obs)["adaptation"]

    def as_jit(self):
        if self.student_variant == "oracle":
            raise ValueError("Oracle requires true velocity and cannot be exported as a sensorless student")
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
    def __init__(self, *args, mirror_loss_coef=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.mirror_loss_coef = float(mirror_loss_coef)
        self.mirror_helper = None
        actor = self._raw_actor
        self.adaptation_params = list(actor.estimator.parameters())
        if actor.aux_head is not None:
            self.adaptation_params.extend(actor.aux_head.parameters())
        self.estimator_optimizer = torch.optim.Adam(self.adaptation_params, lr=self.learning_rate)
        if self._raw_actor.phase == "adapt":
            for name, param in self._raw_actor.named_parameters():
                param.requires_grad_(name.startswith(("estimator.", "aux_head.")))
            self.critic.requires_grad_(False)
        elif self._raw_actor.phase == "finetune":
            actor.encoder_priv.requires_grad_(False)
            if actor.aux_head is not None:
                actor.estimator.requires_grad_(False)
                actor.aux_head.requires_grad_(False)

    def update(self):
        actor = self._raw_actor
        metrics = {"adaptation": 0.}
        if actor.phase in {"train", "adapt"}:
            count = 0
            for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
                terms = actor.adaptation_terms(batch.observations)
                self.estimator_optimizer.zero_grad()
                terms["adaptation"].backward()
                nn.utils.clip_grad_norm_(self.adaptation_params, self.max_grad_norm)
                self.estimator_optimizer.step()
                for name, value in terms.items():
                    metrics[name] = metrics.get(name, 0.) + value.detach()
                count += 1
            metrics = {k: float(v / max(count, 1)) for k, v in metrics.items()}
        if actor.phase == "adapt":
            self.storage.clear()
            return {**metrics, **self._tracking_diagnostics()}
        if self.mirror_helper is not None and self.mirror_loss_coef > 0.0:
            sym_sum, sym_count = 0.0, 0
            for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
                obs_b = batch.observations
                obs_m = self.mirror_helper.mirror_obs(obs_b)
                mu = actor(obs_b, stochastic_output=False)
                mu_m = actor(obs_m, stochastic_output=False)
                sym_loss = 0.5 * nn.functional.mse_loss(mu_m, self.mirror_helper.mirror_actions(mu))
                self.optimizer.zero_grad()
                (self.mirror_loss_coef * sym_loss).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
                self.optimizer.step()
                sym_sum += float(sym_loss.detach())
                sym_count += 1
            metrics["symmetry"] = sym_sum / max(sym_count, 1)
        result = super().update()
        result.update(metrics)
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
        state["student_variant"] = getattr(self._raw_actor, "student_variant", "implicit")
        state["aux_weight"] = getattr(self._raw_actor, "aux_weight", 0.1)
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
        actor = self._raw_actor
        variant = getattr(actor, "student_variant", "implicit")
        if not restore_optimizers and actor.phase == "adapt" and loaded_dict.get("settle_phase") == "train":
            loaded_dict = dict(loaded_dict, actor_state_dict=actor.initialize_student(loaded_dict["actor_state_dict"]))
        elif loaded_dict.get("student_variant", "implicit") != variant:
            raise ValueError("Checkpoint student variant mismatch")
        if restore_optimizers:
            if variant == "aux" and loaded_dict["aux_weight"] != actor.aux_weight:
                raise ValueError("Full resume requires the same auxiliary loss weight")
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


def runner_config(phase="train", iterations=30_000, steps=32, minibatches=8, student_variant="implicit", aux_weight=0.1):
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
    result["actor"].update(phase=phase, student_variant=student_variant, aux_weight=aux_weight)
    result["algorithm"]["mirror_loss_coef"] = 0.5
    return result


class SettleRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.alg.settle_diagnostics = self._settle_diagnostics
        self.alg.mirror_helper = G1SettleMirrorHelper.from_env(self.env.unwrapped, device=self.device)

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
                     settle_task=self.env.unwrapped.command_manager.get_term("settle").cfg.task_name,
                     joint_names=list(self.env.unwrapped.scene["robot"].joint_names),
                     curriculum_steps=self.env.unwrapped.command_manager.get_term("settle").cfg.curriculum_steps)
        torch.save(model, path)
