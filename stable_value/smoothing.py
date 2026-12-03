"""Smoothed predictions: Maia-3's value corrected by a 707-weight head that also reads the value one ply earlier.

The model is run once per board state, as always. Its own value head gives the *base* value, a function of the
board state alone. The smoothing head then corrects it, reading

    the base (loss, draw, win) probabilities now,
    the base probabilities one board state earlier in the same game (turned to the side now to move),
    and whether that board state exists (a game's first board state has none).

It is not recursive: the head reads base values, never corrected ones, so an error cannot feed on itself. The cost
is one model evaluation per board state, plus one for the board state before it unless that one was evaluated
already (along a game, and inside a tree, it always was). The price is that the value depends on the move that led
to the board state.

The head was trained towards the values of a small tree (`history1-tree` in docs/results.md); its weights ship in
stable_value/heads/<model>.pt as {"k", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"}.
This is the one-ply case (k = 1) of finetune/history.py, which also has the variants that were tried and dropped.
"""

from __future__ import annotations

from importlib import resources

import chess
import numpy as np
import torch

from .engine import Eval

HEADS = ("maia3-5m", "maia3-79m")      # the models a head was trained for


class HistoryHead(torch.nn.Module):
    """Linear (7 -> 64), ReLU, linear (64 -> 3), added to the base logits: 707 weights."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.k = 1
        self.net = torch.nn.Sequential(torch.nn.Linear(3 + 4, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))

    def forward(self, base_logits, h):
        """base_logits (N, 3), (loss, draw, win) for the mover; h (N, 7) from `inputs`."""
        return base_logits + self.net(h)


def from_state(state: dict) -> HistoryHead:
    """A head from its saved tensors (see the module docstring)."""
    w = state["net.0.weight"]
    if int(state["k"]) != 1 or w.shape[1] != 7:
        raise ValueError("only the one-ply smoothing head (k = 1, reading values alone) is supported here")
    m = HistoryHead(w.shape[0])
    m.net.load_state_dict({key[4:]: v for key, v in state.items() if key.startswith("net.")})
    return m.eval()


def load_head(model: str) -> HistoryHead:
    """The smoothing head shipped for `model` ("maia3-5m" or "maia3-79m")."""
    if model not in HEADS:
        raise ValueError(f"no smoothing head for {model!r}: there is one for {', '.join(HEADS)}")
    with resources.files(__package__).joinpath("heads", f"{model}.pt").open("rb") as f:
        return from_state(torch.load(f, map_location="cpu", weights_only=True))


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def inputs(base_logits: np.ndarray, prev_logits: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The head's input, (N, 7).

    base_logits (N, 3)   the base value now, (loss, draw, win) for the side to move
    prev_logits (N, 3)   the base value one board state earlier, for the side to move THEN (the opponent)
    ok          (N,)     whether that board state exists
    The earlier triple is reversed to the side now to move; a missing one is filled with the value now and
    flagged 0."""
    now = softmax(base_logits.astype(np.float64))
    p = softmax(prev_logits.astype(np.float64))[:, ::-1]
    p = np.where(ok[:, None], p, now)
    return np.concatenate([now, p, ok[:, None].astype(np.float64)], axis=1).astype(np.float32)


def _logits(e: Eval) -> np.ndarray:
    """(loss, draw, win) log-probabilities of an Eval: the base value's logits up to a constant."""
    return np.log(np.clip(np.array([e.loss, e.draw, e.win]), 1e-12, 1))


class SmoothedMaia:
    """An evaluator (see `engine.Maia`) whose value is the smoothed one; the policy is the model's own.

    The board one ply earlier is the board with its last move undone: in a tree that is the parent node, so the
    smoothing costs no model evaluation beyond the tree's own. Base evaluations are kept in `base` until
    `reset()`; the caller resets between games."""

    LIMIT = 300_000          # base evaluations kept at most, as a safety stop

    def __init__(self, maia, head: HistoryHead):
        self.maia, self.head = maia, head
        self.base: dict[tuple, Eval | None] = {}

    @property
    def evals(self) -> int:
        return self.maia.evals

    def reset(self) -> None:
        self.base.clear()

    @staticmethod
    def _key(b: chess.Board, me: int, op: int) -> tuple:
        return (b.root().fen(), tuple(m.uci() for m in b.move_stack), int(me), int(op))

    def evaluate(self, boards, self_elos, oppo_elos) -> list[Eval | None]:
        n = len(boards)
        se = [int(self_elos)] * n if np.isscalar(self_elos) else [int(x) for x in self_elos]
        oe = [int(oppo_elos)] * n if np.isscalar(oppo_elos) else [int(x) for x in oppo_elos]
        pairs = []                                               # per board: itself, and the board before it
        for b, me, op in zip(boards, se, oe):
            prev = None
            if b.move_stack:
                pb = b.copy()
                pb.pop()
                prev = (pb, op, me)                              # the other side was to move
            pairs.append(((b, me, op), prev))
        if len(self.base) > self.LIMIT:
            self.base.clear()
        todo = {}
        for now, prev in pairs:
            for x in (now, prev):
                if x is not None:
                    k = self._key(*x)
                    if k not in self.base and k not in todo:
                        todo[k] = x
        if todo:
            ks = list(todo)
            ev = self.maia.evaluate([todo[k][0] for k in ks], [todo[k][1] for k in ks], [todo[k][2] for k in ks])
            self.base.update(zip(ks, ev))
        out: list[Eval | None] = [None] * n
        live = [i for i in range(n) if self.base[self._key(*pairs[i][0])] is not None]
        if not live:
            return out
        now = np.stack([_logits(self.base[self._key(*pairs[i][0])]) for i in live])
        prev = np.zeros((len(live), 3), np.float32)              # float32, as in training
        ok = np.zeros(len(live), bool)
        for r, i in enumerate(live):
            if pairs[i][1] is not None:
                e = self.base[self._key(*pairs[i][1])]
                if e is not None:                                # (a finished game has no move after it)
                    prev[r], ok[r] = _logits(e), True
        with torch.no_grad():
            z = self.head(torch.from_numpy(now.astype(np.float32)), torch.from_numpy(inputs(now, prev, ok)))
        p = softmax(z.double().numpy())
        for r, i in enumerate(live):
            e = self.base[self._key(*pairs[i][0])]
            out[i] = Eval(e.policy, float(p[r, 2]), float(p[r, 1]), float(p[r, 0]))
        return out
