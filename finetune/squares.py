"""The `squares-*` arms: a second value path that reads the 64 square vectors, added to the value head's logits.

The released value head sees only the mean of the 64 square vectors. This path sees each square:

    squares (64, d) -> linear d to 32 per square -> flatten 2,048 -> linear to 128 -> ReLU -> linear to 3

Its last layer starts at zero, so the model starts as the released one. The body and the policy are untouched;
it is still one model and one forward pass. In a checkpoint its tensors are stored under "value_squares.".
"""

from __future__ import annotations

import torch
from torch import nn

PREFIX = "value_squares."


class SquaresPath(nn.Module):
    def __init__(self, d: int, per_square: int = 32, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(d, per_square)
        self.hid = nn.Linear(64 * per_square, hidden)
        self.out = nn.Linear(hidden, 3)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, squares: torch.Tensor) -> torch.Tensor:          # (B, 64, d) -> (B, 3)
        z = torch.relu(self.proj(squares)).flatten(1)
        return self.out(self.drop(torch.relu(self.hid(self.drop(z)))))


def path_from_state(state: dict) -> SquaresPath:
    """A SquaresPath with the shapes and weights of `state` (keys without the prefix)."""
    per_square, d = state["proj.weight"].shape
    m = SquaresPath(d, per_square, state["hid.weight"].shape[0])
    m.load_state_dict(state)
    return m.eval()


class _ValueWithSquares(nn.Module):
    """Stands in for `fc_value`: the released last layer plus the squares path."""

    def __init__(self, fc_value: nn.Module, path: SquaresPath):
        super().__init__()
        self.fc_value, self.path = fc_value, path
        self.squares = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc_value(h) + self.path(self.squares.to(h.dtype)).to(h.dtype)


def install(model: nn.Module, state: dict) -> None:
    """Add the squares path to a loaded Maia-3 model, in place. `state` has the keys without the prefix."""
    path = path_from_state(state).to(next(model.parameters()).device)
    wrap = _ValueWithSquares(model.fc_value, path)
    model.transformer.register_forward_hook(lambda mod, inp, out: setattr(wrap, "squares", out))
    model.fc_value = wrap


__all__ = ["PREFIX", "SquaresPath", "path_from_state", "install"]
