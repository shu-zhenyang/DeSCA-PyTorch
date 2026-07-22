"""Environment rollout and evaluation façade for DeSCA."""

import copy
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np
import torch

from .algorithm import DeSCACore
from .config import DeSCAConfig
from .interfaces import DeSCAEnv, Observation, ObservationBuilder


TrainingCallback = Callable[[int, Mapping[str, float]], None]


class DeSCA(DeSCACore):
    """Standalone Cell-Free DeSCA reference implementation.

    Parameters
    ----------
    env:
        Private environment adapter satisfying :class:`DeSCAEnv`.
    observation_builder:
        Batched torch implementation of the sequential observation features.
    config:
        Algorithm-only configuration.  No environment parser is required.
    evaluation_env:
        Optional separate evaluation environment.  If omitted, ``env`` is
        deep-copied once during construction.
    """

    def __init__(
        self,
        env: DeSCAEnv,
        observation_builder: ObservationBuilder,
        config: Optional[DeSCAConfig] = None,
        evaluation_env: Optional[DeSCAEnv] = None,
    ) -> None:
        self.env = env
        try:
            self.evaluation_env = (
                evaluation_env
                if evaluation_env is not None
                else copy.deepcopy(env)
            )
        except Exception as error:
            raise ValueError(
                "env is not deepcopy-compatible; pass evaluation_env explicitly"
            ) from error
        if self.evaluation_env.spec != env.spec:
            raise ValueError("training and evaluation EnvSpec must match")
        super().__init__(env.spec, observation_builder, config)

    def _next_value(self, observation: Observation) -> float:
        state = torch.as_tensor(
            observation.state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return float(self.value_critic(state).item())

    def _run_training_episode(self) -> None:
        observation = self.env.reset()
        ended = False
        for _ in range(self.spec.horizon):
            sample = self._sample_action(observation, deterministic=False)
            result = self.env.step(sample.action)
            if not result.done and result.observation is None:
                raise ValueError(
                    "environment returned no observation before episode end"
                )
            next_value = (
                0.0
                if result.done
                else self._next_value(result.observation)
            )
            self.buffer.add(
                state=np.asarray(observation.state, dtype=np.float32),
                access_obs=np.asarray(
                    observation.access_obs, dtype=np.float32
                ),
                feeder_context=np.asarray(
                    observation.feeder_context, dtype=np.float32
                ),
                access=np.asarray(sample.action.access, dtype=np.float32),
                power=np.asarray(sample.action.power, dtype=np.float32),
                feeder_class=sample.feeder_class,
                pending_mask=np.asarray(
                    observation.masks.pending, dtype=np.float32
                ),
                access_mask=np.asarray(
                    observation.masks.access, dtype=np.float32
                ),
                feeder_mask=np.asarray(
                    observation.masks.feeder, dtype=np.float32
                ),
                logp0=sample.log_probabilities[0],
                logp1=sample.log_probabilities[1],
                logp2=sample.log_probabilities[2],
                reward=float(result.reward),
                done=float(result.done),
                value=sample.value,
                next_value=next_value,
            )
            if result.done:
                ended = True
                break
            observation = result.observation
        if not ended:
            raise RuntimeError(
                "environment did not terminate or truncate within EnvSpec.horizon"
            )

    def evaluate(
        self, env: Optional[DeSCAEnv] = None
    ) -> Mapping[str, float]:
        """Run one deterministic episode and return environment metrics."""

        evaluation_env = env or self.evaluation_env
        observation = evaluation_env.reset()
        ended = False
        for _ in range(self.spec.horizon):
            action = self.act(observation, deterministic=True)
            result = evaluation_env.step(action)
            if result.done:
                ended = True
                break
            if result.observation is None:
                raise ValueError(
                    "environment returned no observation before episode end"
                )
            observation = result.observation
        if not ended:
            raise RuntimeError(
                "evaluation environment did not end within EnvSpec.horizon"
            )
        return {
            key: float(value)
            for key, value in evaluation_env.episode_metrics().items()
        }

    def train(
        self,
        max_episodes: Optional[int] = None,
        callback: Optional[TrainingCallback] = None,
    ) -> List[Mapping[str, float]]:
        """Train and return one metric record for every policy update."""

        episode_limit = (
            self.config.max_episodes
            if max_episodes is None
            else int(max_episodes)
        )
        if episode_limit <= self.training_episode:
            return []

        history: List[Mapping[str, float]] = []
        if callback is not None and self.training_episode == 0:
            initial = {
                f"eval/{key}": value
                for key, value in self.evaluate().items()
            }
            callback(0, initial)

        while self.training_episode < episode_limit:
            self._run_training_episode()
            self.training_episode += 1
            if self.buffer.count < self.config.batch_size:
                continue

            update_metrics = self.update()
            self.buffer.clear()
            metrics: Dict[str, float] = {
                f"update/{key}": value
                for key, value in update_metrics.items()
            }
            metrics.update(
                {
                    f"eval/{key}": value
                    for key, value in self.evaluate().items()
                }
            )
            history.append(metrics)
            if callback is not None:
                callback(self.training_episode, metrics)
        return history
