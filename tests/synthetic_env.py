"""Small synthetic protocol fixture with no research-environment logic."""

from typing import Mapping

import numpy as np
import torch

from desca import (
    ActionMasks,
    EnvSpec,
    JointAction,
    Observation,
    StepResult,
)


class SyntheticObservationBuilder:
    """Deterministic tensor features used only to exercise the public API."""

    def power_observation(
        self, access_obs: torch.Tensor, access: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat([access_obs, access.flatten(start_dim=1)], dim=-1)

    def feeder_observation(
        self, feeder_context: torch.Tensor, access: torch.Tensor
    ) -> torch.Tensor:
        count = access.sum(dim=1)
        has_action = (count > 1.0e-6).to(access.dtype)
        normalized_count = count / max(float(access.shape[1]), 1.0)
        mean_action = access.mean(dim=1)
        return torch.cat(
            [feeder_context, has_action, normalized_count, mean_action],
            dim=-1,
        )


class SyntheticEnv:
    """Shape-correct deterministic environment for smoke tests only."""

    def __init__(self, horizon: int = 3) -> None:
        self._spec = EnvSpec(
            user_count=2,
            sap_count=3,
            gateway_count=2,
            state_dim=5,
            access_obs_dim=4,
            feeder_context_dim=3,
            power_obs_dim=10,
            feeder_obs_dim=12,
            horizon=horizon,
        )
        self._step = 0
        self._total_reward = 0.0

    @property
    def spec(self) -> EnvSpec:
        return self._spec

    def _observation(self) -> Observation:
        phase = float(self._step) / float(max(self.spec.horizon, 1))
        return Observation(
            state=np.asarray(
                [phase, 1.0 - phase, 0.25, -0.25, 0.5],
                dtype=np.float32,
            ),
            access_obs=np.asarray(
                [phase, 0.2, -0.1, 0.4], dtype=np.float32
            ),
            feeder_context=np.asarray(
                [1.0 - phase, 0.3, -0.2], dtype=np.float32
            ),
            masks=ActionMasks(
                pending=np.asarray([1.0, 1.0], dtype=np.float32),
                access=np.asarray(
                    [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
                    dtype=np.float32,
                ),
                feeder=np.asarray(
                    [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    dtype=np.float32,
                ),
            ),
        )

    def reset(self) -> Observation:
        self._step = 0
        self._total_reward = 0.0
        return self._observation()

    def step(self, action: JointAction) -> StepResult:
        if np.asarray(action.access).shape != (2, 3):
            raise ValueError("invalid access action shape")
        if np.asarray(action.power).shape != (2,):
            raise ValueError("invalid power action shape")
        if np.asarray(action.feeder).shape != (3, 2):
            raise ValueError("invalid feeder action shape")
        reward = float(
            1.0
            - 0.10 * np.asarray(action.access).mean()
            - 0.20 * np.asarray(action.power).mean()
            - 0.10 * np.asarray(action.feeder).mean()
        )
        self._total_reward += reward
        self._step += 1
        done = self._step >= self.spec.horizon
        return StepResult(
            observation=None if done else self._observation(),
            reward=reward,
            terminated=done,
            info={"step": self._step},
        )

    def episode_metrics(self) -> Mapping[str, float]:
        return {
            "return": self._total_reward,
            "length": float(self._step),
        }
