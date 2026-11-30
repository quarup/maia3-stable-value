"""The `tower<k>-*` arms: a value tower. The last `k` transformer blocks are copied and the copy is trained for the value alone.

    blocks 1 .. 8-k (shared, frozen) ─┬─> blocks 8-k+1 .. 8 (released) -> policy head             unchanged
                                      └─> copies of those k blocks -> norm -> mean -> norm -> value head

Every part of the tower starts as a copy of the released weights, so the model starts as the released one. The
policy path is not touched and stays bit-identical; the cost is k more blocks per forward pass. It is still one
checkpoint and one forward pass. In a checkpoint the tower's tensors are stored under "value_tower.".
"""

from __future__ import annotations

import copy

import torch
from torch import nn

PREFIX = "value_tower."


class ValueTower(nn.Module):
    def __init__(self, model: nn.Module, k: int):
        """Copies of the last `k` blocks of a loaded Maia-3 model and of everything after them on the value path."""
        super().__init__()
        self.layers = copy.deepcopy(nn.ModuleList(list(model.transformer.layers[-k:])))
        self.norm = copy.deepcopy(model.transformer.norm)
        self.last_ln = copy.deepcopy(model.last_ln)
        self.fc_value_hid = copy.deepcopy(model.fc_value_hid)
        self.fc_value = copy.deepcopy(model.fc_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, 64, d), the input of block 8-k+1 -> (B, 3)
        for blk in self.layers:
            x = blk(x)
        x = self.last_ln(self.norm(x).mean(dim=1))
        return self.fc_value(torch.relu(self.fc_value_hid(x)))


def depth_of(state: dict) -> int:
    return 1 + max(int(key.split(".")[1]) for key in state if key.startswith("layers."))


class _TowerValue(nn.Module):
    """Stands in for `fc_value`: ignores the released value path and returns the tower's logits."""

    def __init__(self, tower: ValueTower):
        super().__init__()
        self.tower = tower
        self.x = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.tower(self.x).to(h.dtype)


def install(model: nn.Module, state: dict) -> None:
    """Add a trained tower to a loaded Maia-3 model, in place. `state` has the keys without the prefix."""
    k = depth_of(state)
    tower = ValueTower(model, k)
    tower.load_state_dict(state)
    tower = tower.to(next(model.parameters()).device).eval()
    wrap = _TowerValue(tower)
    model.transformer.layers[-k - 1].register_forward_hook(lambda mod, inp, out: setattr(wrap, "x", out))
    model.fc_value = wrap


__all__ = ["PREFIX", "ValueTower", "depth_of", "install"]
