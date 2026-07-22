"""Neural networks and action distributions used by Cell-Free DeSCA."""

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Bernoulli, Beta, Categorical

from .config import DeSCAConfig


TensorDict = Dict[str, torch.Tensor]


def _initialize_linear_layers(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.orthogonal_(child.weight, gain=1.0)
            nn.init.constant_(child.bias, 0.0)


def feeder_class_to_matrix(
    feeder_class: torch.Tensor, gateway_count: int
) -> torch.Tensor:
    """Decode class 0=no-op and classes 1..G into an ``[S,G]`` matrix."""

    feeder_class = feeder_class.long()
    matrix = torch.zeros(
        *feeder_class.shape,
        gateway_count,
        dtype=torch.float32,
        device=feeder_class.device,
    )
    selected = feeder_class > 0
    if selected.any():
        matrix.scatter_(
            -1, (feeder_class.clamp_min(1) - 1).unsqueeze(-1), 1.0
        )
        matrix = matrix * selected.unsqueeze(-1).float()
    return matrix


def feeder_class_to_onehot(
    feeder_class: torch.Tensor, gateway_count: int
) -> torch.Tensor:
    return F.one_hot(
        feeder_class.long(), num_classes=gateway_count + 1
    ).float().flatten(start_dim=1)


class AccessActor(nn.Module):
    """Agent 0: masked Bernoulli UE-to-SAP association policy."""

    def __init__(
        self,
        config: DeSCAConfig,
        input_dim: int,
        user_count: int,
        sap_count: int,
    ) -> None:
        super().__init__()
        self.user_count = int(user_count)
        self.sap_count = int(sap_count)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.hidden_width),
            nn.ReLU(),
        )
        self.access_head = nn.Linear(
            config.hidden_width, self.user_count * self.sap_count
        )
        if config.orthogonal_initialization:
            _initialize_linear_layers(self)

    @property
    def summary_dim(self) -> int:
        return self.user_count * self.sap_count

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(obs)
        return self.access_head(hidden).view(
            obs.shape[0], self.user_count, self.sap_count
        )

    def act(
        self, obs: torch.Tensor, masks: TensorDict, deterministic: bool = False
    ) -> TensorDict:
        logits = self.forward(obs)
        access_mask = masks["access"].to(dtype=obs.dtype)
        distribution = Bernoulli(logits=logits)
        if deterministic:
            access = (torch.sigmoid(logits) > 0.5).to(obs.dtype)
        else:
            access = distribution.sample()
        access = access * access_mask
        log_probability, entropy = self.evaluate_actions(obs, access, masks)
        return {
            "access": access,
            "logp": log_probability,
            "entropy": entropy,
            "summary": self.actual_summary(access),
        }

    def evaluate_actions(
        self, obs: torch.Tensor, access: torch.Tensor, masks: TensorDict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(obs)
        access_mask = masks["access"].to(dtype=obs.dtype)
        distribution = Bernoulli(logits=logits)
        log_probability = (
            distribution.log_prob(access) * access_mask
        ).sum(dim=(1, 2))
        entropy = (distribution.entropy() * access_mask).sum(dim=(1, 2))
        entropy = entropy / access_mask.sum(dim=(1, 2)).clamp_min(1.0)
        return log_probability, entropy

    def policy_summary(
        self, obs: torch.Tensor, masks: TensorDict
    ) -> torch.Tensor:
        access_mask = masks["access"].to(dtype=obs.dtype)
        return (
            torch.sigmoid(self.forward(obs)) * access_mask
        ).flatten(start_dim=1)

    @staticmethod
    def actual_summary(access: torch.Tensor) -> torch.Tensor:
        return access.flatten(start_dim=1)


class PowerActor(nn.Module):
    """Agent 1: masked beta policy conditioned on the access decision."""

    def __init__(
        self, config: DeSCAConfig, input_dim: int, user_count: int
    ) -> None:
        super().__init__()
        self.user_count = int(user_count)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.hidden_width),
            nn.ReLU(),
        )
        self.power_head = nn.Linear(config.hidden_width, self.user_count * 2)
        if config.orthogonal_initialization:
            _initialize_linear_layers(self)

    @property
    def summary_dim(self) -> int:
        return self.user_count

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        parameters = F.softplus(
            self.power_head(self.encoder(obs)).view(
                obs.shape[0], self.user_count, 2
            )
        ) + 1.0e-4
        return parameters[..., 0], parameters[..., 1]

    @staticmethod
    def _valid_power(
        pending_mask: torch.Tensor, access: torch.Tensor
    ) -> torch.Tensor:
        return (pending_mask > 0.5) & (access.sum(dim=-1) > 1.0e-6)

    def act(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        masks: TensorDict,
        deterministic: bool = False,
    ) -> TensorDict:
        alpha, beta = self.forward(obs)
        distribution = Beta(alpha, beta)
        if deterministic:
            power = (alpha / (alpha + beta)).clamp(1.0e-6, 1.0 - 1.0e-6)
        else:
            power = distribution.sample().clamp(1.0e-6, 1.0 - 1.0e-6)
        valid = self._valid_power(masks["pending"], access)
        power = power * valid.to(dtype=obs.dtype)
        log_probability, entropy = self.evaluate_actions(
            obs, access, power, masks
        )
        return {
            "power": power,
            "logp": log_probability,
            "entropy": entropy,
            "summary": self.actual_summary(power),
        }

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        power: torch.Tensor,
        masks: TensorDict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, beta = self.forward(obs)
        valid = self._valid_power(masks["pending"], access).to(obs.dtype)
        distribution = Beta(alpha, beta)
        safe_power = torch.where(
            valid.bool(),
            power.clamp(1.0e-6, 1.0 - 1.0e-6),
            torch.full_like(power, 0.5),
        )
        log_probability = (distribution.log_prob(safe_power) * valid).sum(dim=1)
        entropy = (distribution.entropy() * valid).sum(dim=1)
        entropy = entropy / valid.sum(dim=1).clamp_min(1.0)
        return log_probability, entropy

    def policy_summary(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        masks: TensorDict,
    ) -> torch.Tensor:
        alpha, beta = self.forward(obs)
        valid = self._valid_power(masks["pending"], access).to(obs.dtype)
        return (alpha / (alpha + beta)).clamp(0.0, 1.0) * valid

    @staticmethod
    def actual_summary(power: torch.Tensor) -> torch.Tensor:
        return power


class FeederActor(nn.Module):
    """Agent 2: masked categorical SAP-to-gateway policy."""

    def __init__(
        self,
        config: DeSCAConfig,
        input_dim: int,
        sap_count: int,
        gateway_count: int,
    ) -> None:
        super().__init__()
        self.sap_count = int(sap_count)
        self.gateway_count = int(gateway_count)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.hidden_width),
            nn.ReLU(),
        )
        self.feeder_head = nn.Linear(
            config.hidden_width,
            self.sap_count * (self.gateway_count + 1),
        )
        if config.orthogonal_initialization:
            _initialize_linear_layers(self)

    @property
    def summary_dim(self) -> int:
        return self.sap_count * (self.gateway_count + 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.feeder_head(self.encoder(obs)).view(
            obs.shape[0], self.sap_count, self.gateway_count + 1
        )

    def _category_mask(
        self, feeder_mask: torch.Tensor, access: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sap_has_load = access.sum(dim=1) > 1.0e-6
        category_mask = torch.zeros(
            feeder_mask.shape[0],
            self.sap_count,
            self.gateway_count + 1,
            dtype=torch.bool,
            device=feeder_mask.device,
        )
        category_mask[..., 0] = True
        category_mask[..., 1:] = (
            feeder_mask.bool() & sap_has_load.unsqueeze(-1)
        )
        return category_mask, sap_has_load

    def act(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        masks: TensorDict,
        deterministic: bool = False,
    ) -> TensorDict:
        logits = self.forward(obs)
        category_mask, sap_has_load = self._category_mask(
            masks["feeder"], access
        )
        distribution = Categorical(
            logits=logits.masked_fill(~category_mask, -1.0e9)
        )
        feeder_class = (
            torch.argmax(distribution.logits, dim=-1)
            if deterministic
            else distribution.sample()
        )
        log_probability, entropy = self.evaluate_actions(
            obs, access, feeder_class, masks
        )
        return {
            "feeder_class": feeder_class,
            "feeder": feeder_class_to_matrix(
                feeder_class, self.gateway_count
            ),
            "logp": log_probability,
            "entropy": entropy,
            "summary": feeder_class_to_onehot(
                feeder_class, self.gateway_count
            ),
            "sap_has_load": sap_has_load,
        }

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        feeder_class: torch.Tensor,
        masks: TensorDict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(obs)
        category_mask, sap_has_load = self._category_mask(
            masks["feeder"], access
        )
        distribution = Categorical(
            logits=logits.masked_fill(~category_mask, -1.0e9)
        )
        active = sap_has_load.to(dtype=obs.dtype)
        log_probability = (
            distribution.log_prob(feeder_class) * active
        ).sum(dim=1)
        entropy = (distribution.entropy() * active).sum(dim=1)
        entropy = entropy / active.sum(dim=1).clamp_min(1.0)
        return log_probability, entropy

    def policy_summary(
        self,
        obs: torch.Tensor,
        access: torch.Tensor,
        masks: TensorDict,
    ) -> torch.Tensor:
        logits = self.forward(obs)
        category_mask, _ = self._category_mask(masks["feeder"], access)
        return torch.softmax(
            logits.masked_fill(~category_mask, -1.0e9), dim=-1
        ).flatten(start_dim=1)


class ValueCritic(nn.Module):
    def __init__(
        self, config: DeSCAConfig, state_dim: int
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, 1),
        )
        if config.orthogonal_initialization:
            _initialize_linear_layers(self)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class ActionCritic(nn.Module):
    def __init__(
        self, config: DeSCAConfig, state_dim: int, action_dim: int
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, config.hidden_width),
            nn.ReLU(),
            nn.Linear(config.hidden_width, 1),
        )
        if config.orthogonal_initialization:
            _initialize_linear_layers(self)

    def forward(
        self, state: torch.Tensor, action_summary: torch.Tensor
    ) -> torch.Tensor:
        return self.net(
            torch.cat([state, action_summary], dim=-1)
        ).squeeze(-1)
