"""Core Cell-Free DeSCA optimization logic."""

import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

from .buffer import RolloutBuffer
from .config import DeSCAConfig
from .interfaces import (
    ActionMasks,
    EnvSpec,
    JointAction,
    Observation,
    ObservationBuilder,
)
from .networks import (
    AccessActor,
    ActionCritic,
    FeederActor,
    PowerActor,
    TensorDict,
    ValueCritic,
    feeder_class_to_onehot,
)


@dataclass(frozen=True)
class ActionSample:
    """Rollout-only data associated with one public joint action."""

    action: JointAction
    feeder_class: np.ndarray
    log_probabilities: Tuple[float, float, float]
    value: float


class DeSCACore:
    """Networks, action sampling, credit assignment and policy updates.

    The canonical agent order is fixed to access, power and feeder.  DeSCA's
    actor objective always uses PPO with the cumulative prefix-ratio factor.
    """

    AGENT_ORDER: Sequence[int] = (0, 1, 2)

    def __init__(
        self,
        spec: EnvSpec,
        observation_builder: ObservationBuilder,
        config: Optional[DeSCAConfig] = None,
    ) -> None:
        self.spec = spec
        self.observation_builder = observation_builder
        self.config = config or DeSCAConfig()
        self.device = torch.device(self.config.device)
        self.training_episode = 0

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

        self.access_actor = AccessActor(
            self.config,
            spec.access_obs_dim,
            spec.user_count,
            spec.sap_count,
        ).to(self.device)
        self.power_actor = PowerActor(
            self.config, spec.power_obs_dim, spec.user_count
        ).to(self.device)
        self.feeder_actor = FeederActor(
            self.config,
            spec.feeder_obs_dim,
            spec.sap_count,
            spec.gateway_count,
        ).to(self.device)
        self.value_critic = ValueCritic(
            self.config, spec.state_dim
        ).to(self.device)

        action_summary_dim = (
            self.access_actor.summary_dim
            + self.power_actor.summary_dim
            + self.feeder_actor.summary_dim
        )
        self.action_critic = ActionCritic(
            self.config, spec.state_dim, action_summary_dim
        ).to(self.device)

        self.actor_optimizers = (
            torch.optim.Adam(
                self.access_actor.parameters(),
                lr=self.config.actor_learning_rate,
                eps=self.config.adam_epsilon,
            ),
            torch.optim.Adam(
                self.power_actor.parameters(),
                lr=self.config.actor_learning_rate,
                eps=self.config.adam_epsilon,
            ),
            torch.optim.Adam(
                self.feeder_actor.parameters(),
                lr=self.config.actor_learning_rate,
                eps=self.config.adam_epsilon,
            ),
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_critic.parameters(),
            lr=self.config.critic_learning_rate,
            eps=self.config.adam_epsilon,
        )
        self.action_critic_optimizer = torch.optim.Adam(
            self.action_critic.parameters(),
            lr=self.config.critic_learning_rate,
            eps=self.config.adam_epsilon,
        )
        self.buffer = RolloutBuffer()

    @property
    def actors(self) -> Tuple[nn.Module, nn.Module, nn.Module]:
        return self.access_actor, self.power_actor, self.feeder_actor

    @staticmethod
    def assert_finite(name: str, tensor: torch.Tensor) -> None:
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"DeSCA detected non-finite {name}")

    def _validate_observation(self, observation: Observation) -> None:
        expected_shapes = {
            "state": (self.spec.state_dim,),
            "access_obs": (self.spec.access_obs_dim,),
            "feeder_context": (self.spec.feeder_context_dim,),
            "pending mask": (self.spec.user_count,),
            "access mask": (self.spec.user_count, self.spec.sap_count),
            "feeder mask": (self.spec.sap_count, self.spec.gateway_count),
        }
        actual_shapes = {
            "state": np.asarray(observation.state).shape,
            "access_obs": np.asarray(observation.access_obs).shape,
            "feeder_context": np.asarray(observation.feeder_context).shape,
            "pending mask": np.asarray(observation.masks.pending).shape,
            "access mask": np.asarray(observation.masks.access).shape,
            "feeder mask": np.asarray(observation.masks.feeder).shape,
        }
        errors = [
            f"{name}: expected {expected_shapes[name]}, got {shape}"
            for name, shape in actual_shapes.items()
            if shape != expected_shapes[name]
        ]
        if errors:
            raise ValueError("invalid observation shapes: " + "; ".join(errors))

    def _tensor_masks(self, masks: ActionMasks) -> TensorDict:
        return {
            "pending": torch.as_tensor(
                masks.pending, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "access": torch.as_tensor(
                masks.access, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "feeder": torch.as_tensor(
                masks.feeder, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
        }

    def _sample_action(
        self, observation: Observation, deterministic: bool = False
    ) -> ActionSample:
        self._validate_observation(observation)
        state = torch.as_tensor(
            observation.state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        access_obs = torch.as_tensor(
            observation.access_obs,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        feeder_context = torch.as_tensor(
            observation.feeder_context,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        masks = self._tensor_masks(observation.masks)

        with torch.no_grad():
            value = self.value_critic(state)
            action0 = self.access_actor.act(
                access_obs, masks, deterministic=deterministic
            )
            power_obs = self.observation_builder.power_observation(
                access_obs, action0["access"]
            )
            self._require_last_dim(
                "power observation", power_obs, self.spec.power_obs_dim
            )
            action1 = self.power_actor.act(
                power_obs,
                action0["access"],
                masks,
                deterministic=deterministic,
            )
            feeder_obs = self.observation_builder.feeder_observation(
                feeder_context, action0["access"]
            )
            self._require_last_dim(
                "feeder observation", feeder_obs, self.spec.feeder_obs_dim
            )
            action2 = self.feeder_actor.act(
                feeder_obs,
                action0["access"],
                masks,
                deterministic=deterministic,
            )

        def array(value: torch.Tensor) -> np.ndarray:
            return value.squeeze(0).detach().cpu().numpy().copy()

        return ActionSample(
            action=JointAction(
                access=array(action0["access"]),
                power=array(action1["power"]),
                feeder=array(action2["feeder"]),
            ),
            feeder_class=array(action2["feeder_class"]).astype(np.int64),
            log_probabilities=(
                float(action0["logp"].item()),
                float(action1["logp"].item()),
                float(action2["logp"].item()),
            ),
            value=float(value.item()),
        )

    def act(
        self, observation: Observation, deterministic: bool = False
    ) -> JointAction:
        """Return one public NumPy joint action."""

        return self._sample_action(observation, deterministic).action

    @staticmethod
    def _require_last_dim(
        name: str, tensor: torch.Tensor, expected: int
    ) -> None:
        if tensor.ndim != 2 or tensor.shape[-1] != expected:
            raise ValueError(
                f"{name} must have shape [batch, {expected}], "
                f"got {tuple(tensor.shape)}"
            )

    @staticmethod
    def _batch_masks(
        batch: Mapping[str, torch.Tensor], index
    ) -> TensorDict:
        return {
            "pending": batch["pending_mask"][index],
            "access": batch["access_mask"][index],
            "feeder": batch["feeder_mask"][index],
        }

    def _compute_gae(
        self, batch: Mapping[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        deltas = (
            batch["reward"]
            + self.config.gamma
            * (1.0 - batch["done"])
            * batch["next_value"]
            - batch["value"]
        )
        advantage = torch.zeros_like(deltas)
        gae = torch.zeros((), dtype=deltas.dtype, device=deltas.device)
        for timestep in reversed(range(deltas.shape[0])):
            gae = (
                deltas[timestep]
                + self.config.gamma
                * self.config.gae_lambda
                * (1.0 - batch["done"][timestep])
                * gae
            )
            advantage[timestep] = gae
        value_target = advantage + batch["value"]
        if self.config.normalize_advantage and advantage.numel() > 1:
            advantage = self._standardize(advantage)
        return advantage.detach(), value_target.detach()

    @staticmethod
    def _standardize(value: torch.Tensor) -> torch.Tensor:
        return (value - value.mean()) / (
            value.std(unbiased=False) + 1.0e-5
        )

    def _clip_credit(self, credit: torch.Tensor) -> torch.Tensor:
        return credit.clamp(
            -self.config.credit_clip, self.config.credit_clip
        )

    def _clip_factor(self, factor: torch.Tensor) -> torch.Tensor:
        return factor.clamp(
            1.0 / self.config.factor_clip, self.config.factor_clip
        )

    def _ppo_loss(
        self,
        new_logp: torch.Tensor,
        old_logp: torch.Tensor,
        credit: torch.Tensor,
        entropy: torch.Tensor,
        factor: torch.Tensor,
    ) -> torch.Tensor:
        ratio = torch.exp(torch.clamp(new_logp - old_logp, -10.0, 10.0))
        weighted_credit = credit.detach() * factor.detach()
        surrogate1 = ratio * weighted_credit
        surrogate2 = torch.clamp(
            ratio,
            1.0 - self.config.ppo_clip,
            1.0 + self.config.ppo_clip,
        ) * weighted_credit
        return -torch.min(surrogate1, surrogate2).mean() - (
            self.config.entropy_coefficient * entropy.mean()
        )

    def _actual_joint_summary(
        self, batch: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return torch.cat(
            [
                self.access_actor.actual_summary(batch["access"]),
                self.power_actor.actual_summary(batch["power"]),
                feeder_class_to_onehot(
                    batch["feeder_class"], self.spec.gateway_count
                ),
            ],
            dim=-1,
        )

    def _policy_components(
        self,
        batch: Mapping[str, torch.Tensor],
        replaced_agents: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        replaced = set(replaced_agents)
        masks: TensorDict = {
            "pending": batch["pending_mask"],
            "access": batch["access_mask"],
            "feeder": batch["feeder_mask"],
        }
        if 0 in replaced:
            access_summary = self.access_actor.actual_summary(batch["access"])
        else:
            access_summary = self.access_actor.policy_summary(
                batch["access_obs"], masks
            )
        access = access_summary.view(
            -1, self.spec.user_count, self.spec.sap_count
        )

        power_obs = self.observation_builder.power_observation(
            batch["access_obs"], access
        )
        self._require_last_dim(
            "power observation", power_obs, self.spec.power_obs_dim
        )
        if 1 in replaced:
            power_summary = self.power_actor.actual_summary(batch["power"])
        else:
            power_summary = self.power_actor.policy_summary(
                power_obs, access, masks
            )

        feeder_obs = self.observation_builder.feeder_observation(
            batch["feeder_context"], access
        )
        self._require_last_dim(
            "feeder observation", feeder_obs, self.spec.feeder_obs_dim
        )
        if 2 in replaced:
            feeder_summary = feeder_class_to_onehot(
                batch["feeder_class"], self.spec.gateway_count
            )
        else:
            feeder_summary = self.feeder_actor.policy_summary(
                feeder_obs, access, masks
            )
        return access_summary, power_summary, feeder_summary

    @staticmethod
    def _join_components(
        components: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        return torch.cat(list(components), dim=-1)

    def _raw_sequential_credits(
        self, batch: Mapping[str, torch.Tensor]
    ) -> Tuple[Dict[int, torch.Tensor], List[torch.Tensor]]:
        """Return raw credits and all prefix values for diagnostics/tests."""

        with torch.no_grad():
            replaced: List[int] = []
            values = [
                self.action_critic(
                    batch["state"],
                    self._join_components(
                        self._policy_components(batch, replaced)
                    ),
                )
            ]
            credits: Dict[int, torch.Tensor] = {}
            for agent_id in self.AGENT_ORDER:
                replaced.append(agent_id)
                current = self.action_critic(
                    batch["state"],
                    self._join_components(
                        self._policy_components(batch, replaced)
                    ),
                )
                credits[agent_id] = current - values[-1]
                values.append(current)
        return credits, values

    def _sequential_credits(
        self, batch: Mapping[str, torch.Tensor]
    ) -> Dict[int, torch.Tensor]:
        raw_credits, _ = self._raw_sequential_credits(batch)
        credits = {}
        for agent_id, credit in raw_credits.items():
            if self.config.normalize_advantage and credit.numel() > 1:
                credit = self._standardize(credit)
            credits[agent_id] = self._clip_credit(credit).detach()
        return credits

    def _evaluate_agent(
        self,
        agent_id: int,
        batch: Mapping[str, torch.Tensor],
        index,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masks = self._batch_masks(batch, index)
        access_obs = batch["access_obs"][index]
        access = batch["access"][index]
        if agent_id == 0:
            return self.access_actor.evaluate_actions(
                access_obs, access, masks
            )
        if agent_id == 1:
            power_obs = self.observation_builder.power_observation(
                access_obs, access
            )
            return self.power_actor.evaluate_actions(
                power_obs, access, batch["power"][index], masks
            )
        feeder_obs = self.observation_builder.feeder_observation(
            batch["feeder_context"][index], access
        )
        return self.feeder_actor.evaluate_actions(
            feeder_obs,
            access,
            batch["feeder_class"][index],
            masks,
        )

    def _mini_batches(self, total_size: int):
        return BatchSampler(
            SubsetRandomSampler(range(total_size)),
            min(self.config.mini_batch_size, total_size),
            False,
        )

    def _update_critic(
        self,
        module: nn.Module,
        optimizer: torch.optim.Optimizer,
        inputs: Tuple[torch.Tensor, ...],
        target: torch.Tensor,
    ) -> float:
        losses: List[float] = []
        total_size = target.shape[0]
        for _ in range(self.config.update_epochs):
            for index in self._mini_batches(total_size):
                prediction = module(*(value[index] for value in inputs))
                loss = F.mse_loss(prediction, target[index])
                self.assert_finite("critic loss", loss)
                optimizer.zero_grad()
                loss.backward()
                self._clip_gradients(module)
                optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses))

    def _clip_gradients(self, module: nn.Module) -> None:
        if self.config.gradient_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                module.parameters(), self.config.gradient_clip_norm
            )

    def update(self) -> Mapping[str, float]:
        """Consume the current rollout buffer and perform one DeSCA update."""

        batch = self.buffer.stack(self.device)
        _, value_target = self._compute_gae(batch)
        value_loss = self._update_critic(
            self.value_critic,
            self.value_optimizer,
            (batch["state"],),
            value_target,
        )
        actual_summary = self._actual_joint_summary(batch).detach()
        action_value_loss = self._update_critic(
            self.action_critic,
            self.action_critic_optimizer,
            (batch["state"], actual_summary),
            value_target,
        )

        credits = self._sequential_credits(batch)
        for agent_id, credit in credits.items():
            self.assert_finite(f"agent {agent_id} credit", credit)

        total_size = batch["reward"].shape[0]
        all_indices = torch.arange(total_size, device=self.device)
        factor = torch.ones(
            total_size, dtype=torch.float32, device=self.device
        )
        actor_losses: Dict[int, List[float]] = {0: [], 1: [], 2: []}

        for agent_id in self.AGENT_ORDER:
            with torch.no_grad():
                pre_logp, _ = self._evaluate_agent(
                    agent_id, batch, all_indices
                )

            for _ in range(self.config.update_epochs):
                for index in self._mini_batches(total_size):
                    logp, entropy = self._evaluate_agent(
                        agent_id, batch, index
                    )
                    loss = self._ppo_loss(
                        logp,
                        batch[f"logp{agent_id}"][index],
                        credits[agent_id][index],
                        entropy,
                        factor[index],
                    )
                    self.assert_finite(f"agent {agent_id} loss", loss)
                    optimizer = self.actor_optimizers[agent_id]
                    module = self.actors[agent_id]
                    optimizer.zero_grad()
                    loss.backward()
                    self._clip_gradients(module)
                    optimizer.step()
                    actor_losses[agent_id].append(float(loss.item()))

            with torch.no_grad():
                post_logp, _ = self._evaluate_agent(
                    agent_id, batch, all_indices
                )
                factor = factor * torch.exp(
                    torch.clamp(post_logp - pre_logp, -5.0, 5.0)
                )
                factor = self._clip_factor(factor)
                self.assert_finite("prefix factor", factor)

        if self.config.use_learning_rate_decay:
            self._decay_learning_rates(self.training_episode)

        metrics: Dict[str, float] = {
            "value_loss": value_loss,
            "action_value_loss": action_value_loss,
            "factor_min": float(factor.min().item()),
            "factor_max": float(factor.max().item()),
        }
        for agent_id in self.AGENT_ORDER:
            metrics[f"actor_{agent_id}_loss"] = float(
                np.mean(actor_losses[agent_id])
            )
            metrics[f"credit_{agent_id}_mean"] = float(
                credits[agent_id].mean().item()
            )
        return metrics

    def _decay_learning_rates(self, episode: int) -> None:
        progress = min(
            float(episode) / float(self.config.max_episodes), 1.0
        )
        actor_lr = self.config.actor_learning_rate * (1.0 - progress)
        critic_lr = self.config.critic_learning_rate * (1.0 - progress)
        for optimizer in self.actor_optimizers:
            for group in optimizer.param_groups:
                group["lr"] = actor_lr
        for optimizer in (
            self.value_optimizer,
            self.action_critic_optimizer,
        ):
            for group in optimizer.param_groups:
                group["lr"] = critic_lr

    def state_dict(self) -> Mapping[str, object]:
        """Return all model and optimizer state needed to resume training."""

        return {
            "version": 1,
            "config": asdict(self.config),
            "spec": asdict(self.spec),
            "training_episode": self.training_episode,
            "access_actor": self.access_actor.state_dict(),
            "power_actor": self.power_actor.state_dict(),
            "feeder_actor": self.feeder_actor.state_dict(),
            "value_critic": self.value_critic.state_dict(),
            "action_critic": self.action_critic.state_dict(),
            "actor_optimizers": [
                optimizer.state_dict() for optimizer in self.actor_optimizers
            ],
            "value_optimizer": self.value_optimizer.state_dict(),
            "action_critic_optimizer": self.action_critic_optimizer.state_dict(),
            "buffer": self.buffer.state_dict(),
        }

    def load_state_dict(
        self, state: Mapping[str, object], strict: bool = True
    ) -> None:
        """Restore a checkpoint produced by :meth:`state_dict`."""

        if state.get("spec") != asdict(self.spec):
            raise ValueError("checkpoint EnvSpec does not match this instance")
        self.access_actor.load_state_dict(state["access_actor"], strict=strict)
        self.power_actor.load_state_dict(state["power_actor"], strict=strict)
        self.feeder_actor.load_state_dict(state["feeder_actor"], strict=strict)
        self.value_critic.load_state_dict(state["value_critic"], strict=strict)
        self.action_critic.load_state_dict(
            state["action_critic"], strict=strict
        )
        optimizer_states = state["actor_optimizers"]
        for optimizer, optimizer_state in zip(
            self.actor_optimizers, optimizer_states
        ):
            optimizer.load_state_dict(optimizer_state)
        self.value_optimizer.load_state_dict(state["value_optimizer"])
        self.action_critic_optimizer.load_state_dict(
            state["action_critic_optimizer"]
        )
        self.buffer.load_state_dict(state["buffer"])
        self.training_episode = int(state.get("training_episode", 0))
