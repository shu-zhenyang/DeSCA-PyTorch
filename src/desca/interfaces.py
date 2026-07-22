"""Public environment boundary for DeSCA.

The research environment is deliberately not part of this package.  Users
provide an object satisfying :class:`DeSCAEnv` and an observation builder that
can reproduce action-conditioned observations during both rollout and update.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

import numpy as np
import torch


@dataclass(frozen=True)
class EnvSpec:
    """Static dimensions required by the three-stage Cell-Free policy."""

    user_count: int
    sap_count: int
    gateway_count: int
    state_dim: int
    access_obs_dim: int
    feeder_context_dim: int
    power_obs_dim: int
    feeder_obs_dim: int
    horizon: int

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")


@dataclass(frozen=True)
class ActionMasks:
    """Legal-action masks for one environment step.

    Shapes are ``pending=[N]``, ``access=[N,S]`` and ``feeder=[S,G]``.
    Values may be boolean or numeric 0/1 arrays.
    """

    pending: np.ndarray
    access: np.ndarray
    feeder: np.ndarray


@dataclass(frozen=True)
class Observation:
    """State and action-independent observation context for one step."""

    state: np.ndarray
    access_obs: np.ndarray
    feeder_context: np.ndarray
    masks: ActionMasks


@dataclass(frozen=True)
class JointAction:
    """Cell-Free joint action returned by DeSCA.

    Shapes are ``access=[N,S]``, ``power=[N]`` and ``feeder=[S,G]``.
    """

    access: np.ndarray
    power: np.ndarray
    feeder: np.ndarray


@dataclass(frozen=True)
class StepResult:
    """Result of applying one joint action."""

    observation: Optional[Observation]
    reward: float
    terminated: bool
    truncated: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return bool(self.terminated or self.truncated)


@runtime_checkable
class ObservationBuilder(Protocol):
    """Build action-conditioned observations using batched torch tensors.

    Implementations must preserve the leading batch dimension and device.
    This boundary keeps private environment feature engineering outside DeSCA.
    """

    def power_observation(
        self, access_obs: torch.Tensor, access: torch.Tensor
    ) -> torch.Tensor:
        """Return ``[batch, power_obs_dim]`` from access context and action."""

    def feeder_observation(
        self, feeder_context: torch.Tensor, access: torch.Tensor
    ) -> torch.Tensor:
        """Return ``[batch, feeder_obs_dim]`` from feeder context and access."""


@runtime_checkable
class DeSCAEnv(Protocol):
    """Minimal environment protocol consumed by :class:`desca.DeSCA`."""

    @property
    def spec(self) -> EnvSpec:
        """Return the immutable environment dimensions."""

    def reset(self) -> Observation:
        """Start an episode and return its first observation."""

    def step(self, action: JointAction) -> StepResult:
        """Apply one joint action."""

    def episode_metrics(self) -> Mapping[str, float]:
        """Return environment-defined scalar metrics for the last episode."""
