"""Configuration for the DeSCA reference implementation."""

from dataclasses import dataclass


@dataclass
class DeSCAConfig:
    """Algorithm and training hyperparameters.

    The defaults mirror the Cell-Free DeSCA configuration used by the source
    research project.  Environment parameters intentionally do not belong in
    this object.
    """

    hidden_width: int = 512
    batch_size: int = 2048
    mini_batch_size: int = 64
    update_epochs: int = 5
    max_episodes: int = 10_000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    ppo_clip: float = 0.2
    entropy_coefficient: float = 0.01
    normalize_advantage: bool = True
    use_learning_rate_decay: bool = True
    gradient_clip_norm: float = 0.5
    orthogonal_initialization: bool = True
    adam_epsilon: float = 1.0e-5
    factor_clip: float = 10.0
    credit_clip: float = 5.0
    seed: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        positive_ints = {
            "hidden_width": self.hidden_width,
            "batch_size": self.batch_size,
            "mini_batch_size": self.mini_batch_size,
            "update_epochs": self.update_epochs,
            "max_episodes": self.max_episodes,
        }
        for name, value in positive_ints.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if not 0.0 < self.ppo_clip < 1.0:
            raise ValueError("ppo_clip must be in (0, 1)")
        if self.actor_learning_rate <= 0.0 or self.critic_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive")
        if self.adam_epsilon <= 0.0:
            raise ValueError("adam_epsilon must be positive")
        if self.gradient_clip_norm < 0.0:
            raise ValueError("gradient_clip_norm must be non-negative")
        if self.factor_clip <= 1.0:
            raise ValueError("factor_clip must be greater than 1")
        if self.credit_clip <= 0.0:
            raise ValueError("credit_clip must be positive")
