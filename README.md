# DeSCA-PyTorch

Reference PyTorch implementation of **DeSCA**, a three-stage multi-agent
reinforcement-learning algorithm for sequential dependent decisions.

This repository contains the complete Cell-Free DeSCA algorithm, including
masked heterogeneous actors, centralized value estimation, sequential local
credit assignment, and prefix-ratio-corrected PPO updates. The research
environment, datasets, trained checkpoints, and domain-specific feature
engineering are intentionally not included.

> **Usage rights:** Copyright (c) 2026 shuzhenyang. All rights reserved. This
> repository does not currently include an open-source license. Public source
> visibility does not grant permission to reuse, modify, or redistribute the
> code. Contact the author if permission is required.

## Algorithm

DeSCA uses the fixed dependency order

```text
Agent 0: access  ->  Agent 1: power  ->  Agent 2: feeder
```

Two centralized critics are trained from the same on-policy return target:

- `ValueCritic(s)` supplies the value baseline used by GAE.
- `ActionCritic(s, joint_action_summary)` evaluates mixed policy/action
  prefixes for local credit assignment.

For the fixed order `[0, 1, 2]`, DeSCA constructs prefix values

```text
F0 = F(s, pi0, pi1, pi2)
F1 = F(s,  a0, pi1, pi2)
F2 = F(s,  a0,  a1, pi2)
F3 = F(s,  a0,  a1,  a2)
```

and assigns each agent the normalized and clipped local credit

```text
C0 = F1 - F0
C1 = F2 - F1
C2 = F3 - F2
```

The raw credits telescope exactly: `C0 + C1 + C2 = F3 - F0`.

Actors are then updated sequentially. Before updating agent `i`, the prefix
factor contains the probability change of all already-updated agents:

```text
factor_i = product_j<i exp(log pi_j,new(a_j) - log pi_j,pre(a_j))
```

The factor is multiplied into agent `i`'s local credit inside the PPO clipped
surrogate. Credit and factor clipping are retained as numerical-stability
protections.

## Included Components

```text
src/desca/
  algorithm.py    DeSCA credit assignment and sequential PPO update
  buffer.py       on-policy rollout storage
  callbacks.py    optional TensorBoard metric callback
  config.py       algorithm-only dataclass configuration
  interfaces.py   public environment and observation-builder protocols
  networks.py     access, power, feeder actors and centralized critics
  trainer.py      rollout, evaluation, callback, and checkpoint façade
tests/
  synthetic_env.py  non-domain synthetic protocol fixture
  test_*.py         actor, algorithm, checkpoint, and boundary tests
```

The implementation intentionally excludes:

- the original research environment and its reward or constraint logic;
- Single-SAP and All-Visible comparison policies;
- alternative MARL algorithms and ablation entry points;
- datasets, plots, TensorBoard runs, and trained model files;
- the original command-line parameter parser.

## Installation

Python 3.9 or newer is required.

```bash
python -m pip install -e .
```

The core dependency set is limited to NumPy and PyTorch. TensorBoard is an
optional integration:

```bash
python -m pip install -e ".[logging]"
```

```python
from desca import TensorBoardCallback

with TensorBoardCallback("runs/desca") as callback:
    algorithm.train(callback=callback)
```

## Public API

```python
from desca import DeSCA, DeSCAConfig

config = DeSCAConfig(
    hidden_width=512,
    batch_size=2048,
    mini_batch_size=64,
    update_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    ppo_clip=0.2,
    factor_clip=10.0,
    credit_clip=5.0,
)

# `private_env` implements DeSCAEnv.
# `private_observation_builder` implements ObservationBuilder.
algorithm = DeSCA(private_env, private_observation_builder, config)
history = algorithm.train()
metrics = algorithm.evaluate()

checkpoint = algorithm.state_dict()
algorithm.load_state_dict(checkpoint)
```

`DeSCA.act(observation, deterministic=False)` can also be used without the
built-in training loop and returns a NumPy `JointAction`.

## Environment Contract

The algorithm depends only on two public protocols from
`desca.interfaces`.

### `DeSCAEnv`

An adapter must expose an immutable `EnvSpec` and implement:

```python
class MyPrivateEnv:
    @property
    def spec(self) -> EnvSpec: ...
    def reset(self) -> Observation: ...
    def step(self, action: JointAction) -> StepResult: ...
    def episode_metrics(self) -> Mapping[str, float]: ...
```

Action and mask shapes are fixed by `EnvSpec`:

| Value | Shape | Meaning |
| --- | --- | --- |
| `pending` | `[N]` | active-user mask |
| `access` mask/action | `[N, S]` | user-to-access-point decisions |
| `power` action | `[N]` | normalized continuous decisions in `[0,1]` |
| `feeder` mask/action | `[S, G]` | access-point-to-gateway decisions |

The feeder actor internally uses `G+1` categorical classes per access point;
class zero is the no-op action and classes `1..G` select one gateway.

### `ObservationBuilder`

The sequential actors and ActionCritic need to reconstruct observations for
sampled and counterfactual access summaries during an update. Domain-specific
feature construction therefore remains in a user-provided object:

```python
class MyPrivateObservationBuilder:
    def power_observation(self, access_obs, access):
        # Batched torch tensors; preserve batch dimension and device.
        return build_private_power_features(access_obs, access)

    def feeder_observation(self, feeder_context, access):
        return build_private_feeder_features(feeder_context, access)
```

The methods must be differentiable tensor operations and return dimensions
declared by `EnvSpec.power_obs_dim` and `EnvSpec.feeder_obs_dim`. No private
environment formula needs to be placed inside this repository.

## Verification

The test suite uses only Python's standard `unittest` runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

It checks action masks and distributions, sequential-credit telescoping,
credit/factor clipping, finite losses, parameter updates, checkpoint loading,
end-to-end synthetic rollouts, and the absence of private project material.

## Reproducibility Boundary

This repository reproduces the complete DeSCA learning algorithm. Numerical
results from a particular paper additionally depend on the private environment,
feature construction, reward definition, scenario generation, and experiment
configuration. Those components are outside this release.

## Citation and Contact

Software citation metadata is provided in [`CITATION.cff`](CITATION.cff).
Paper metadata can be added after publication without changing the algorithm
release history.

- Academic contact: `shuzhenyang@csu.edu.cn`
- Git contact: `1493406679@qq.com`
