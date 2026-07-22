"""On-policy rollout storage for DeSCA."""

import copy
from typing import Any, Dict, List

import numpy as np
import torch


class RolloutBuffer:
    """A small explicit buffer whose keys match the DeSCA update equations."""

    _FLOAT_FIELDS = (
        "state",
        "access_obs",
        "feeder_context",
        "access",
        "power",
        "pending_mask",
        "access_mask",
        "feeder_mask",
        "logp0",
        "logp1",
        "logp2",
        "reward",
        "done",
        "value",
        "next_value",
    )
    _LONG_FIELDS = ("feeder_class",)

    def __init__(self) -> None:
        self.clear()

    def add(self, **transition: Any) -> None:
        expected = set(self._FLOAT_FIELDS + self._LONG_FIELDS)
        missing = expected.difference(transition)
        extra = set(transition).difference(expected)
        if missing or extra:
            raise ValueError(
                f"invalid transition fields: missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        for key, value in transition.items():
            getattr(self, key).append(value)
        self.count += 1

    def clear(self) -> None:
        for field_name in self._FLOAT_FIELDS + self._LONG_FIELDS:
            setattr(self, field_name, [])
        self.count = 0

    def stack(self, device: torch.device) -> Dict[str, torch.Tensor]:
        if self.count == 0:
            raise ValueError("cannot stack an empty rollout buffer")

        batch: Dict[str, torch.Tensor] = {}
        scalar_fields = {
            "logp0",
            "logp1",
            "logp2",
            "reward",
            "done",
            "value",
            "next_value",
        }
        for field_name in self._FLOAT_FIELDS:
            values: List[Any] = getattr(self, field_name)
            tensor = torch.as_tensor(
                np.asarray(values), dtype=torch.float32, device=device
            )
            batch[field_name] = (
                tensor.reshape(-1) if field_name in scalar_fields else tensor
            )
        for field_name in self._LONG_FIELDS:
            batch[field_name] = torch.as_tensor(
                np.asarray(getattr(self, field_name)),
                dtype=torch.long,
                device=device,
            )
        return batch

    def state_dict(self) -> Dict[str, Any]:
        """Return a copy suitable for inclusion in a training checkpoint."""

        state = {
            field_name: copy.deepcopy(getattr(self, field_name))
            for field_name in self._FLOAT_FIELDS + self._LONG_FIELDS
        }
        state["count"] = self.count
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore transitions saved by :meth:`state_dict`."""

        expected = set(self._FLOAT_FIELDS + self._LONG_FIELDS + ("count",))
        if set(state) != expected:
            raise ValueError("invalid rollout-buffer checkpoint fields")
        count = int(state["count"])
        for field_name in self._FLOAT_FIELDS + self._LONG_FIELDS:
            values = copy.deepcopy(state[field_name])
            if len(values) != count:
                raise ValueError(
                    f"rollout-buffer field {field_name!r} has "
                    f"{len(values)} values, expected {count}"
                )
            setattr(self, field_name, values)
        self.count = count
