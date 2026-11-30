"""A value head that also sees the value's own recent history (the user's idea of 29 November 2026).

The model is run once per board state, as always. Its ordinary value head gives the *base* value, a function of
the position alone. The history head then corrects it, reading

    the base (loss, draw, win) probabilities now,
    the base probabilities at the up to K board states before in the same game (turned to the side now to move),
    which of those exist (a game's first plies have fewer), and
    optionally the 256 features the base head reads.

It is not recursive: the history is of base values, never of corrected ones, so an error cannot feed on itself
and a caller only has to keep the base outputs of the last K board states. With no history at all (a position
given cold) every "exists" flag is 0. The last layer starts at zero, so training starts from the base head.

The cost is one model evaluation per board state; the price is that the value depends on how the position was
reached. In a checkpoint the tensors live under "value_history.".
"""

from __future__ import annotations

import chess
import numpy as np
import torch

from .data import HIST

PREFIX = "value_history."


class HistoryHead(torch.nn.Module):
    def __init__(self, k: int = HIST, d_feat: int = 0, hidden: int = 64):
        super().__init__()
        self.k, self.d_feat = k, d_feat
        self.net = torch.nn.Sequential(torch.nn.Linear(3 + 4 * k + d_feat, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))
        torch.nn.init.zeros_(self.net[2].weight)
        torch.nn.init.zeros_(self.net[2].bias)

    def forward(self, base_logits, h, feat=None):
        """base_logits (N, 3) for the mover; h (N, 3 + 4K) from `inputs`; feat (N, d_feat) if the head reads it."""
        x = h if self.d_feat == 0 else torch.cat([h, feat], dim=1)
        return base_logits + self.net(x)


def from_state(state: dict) -> HistoryHead:
    w = state["net.0.weight"]
    k = int(state["k"])
    m = HistoryHead(k, w.shape[1] - 3 - 4 * k, w.shape[0])
    m.net.load_state_dict({key[4:]: v for key, v in state.items() if key.startswith("net.")})
    return m.eval()


def to_state(m: HistoryHead) -> dict:
    return {"k": torch.tensor(m.k), **{f"net.{key}": v.detach().cpu().clone() for key, v in m.net.state_dict().items()}}


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def inputs(base_logits: np.ndarray, hist: np.ndarray, ok: np.ndarray, k: int = HIST) -> np.ndarray:
    """The history head's own input, (N, 3 + 4k).

    base_logits (N, 3)       the base head now, (loss, draw, win) for the side to move
    hist        (N, K, 3)    the base head's logits 1, 2, ... K board states ago, each for the side to move THEN
    ok          (N, K)       whether that board state exists
    Only the first k of the K are used. A board state an odd number of plies ago had the other side to move, so its
    triple is reversed. Missing ones are filled with the value now and flagged 0."""
    now = softmax(base_logits.astype(np.float64))
    p = softmax(hist[:, :k].astype(np.float64))
    p[:, 0::2] = p[:, 0::2, ::-1]                                   # 1, 3, 5, ... plies ago: the opponent was to move
    okk = ok[:, :k]
    p = np.where(okk[:, :, None], p, now[:, None, :])
    return np.concatenate([now, p.reshape(len(now), -1), okk.astype(np.float64)], axis=1).astype(np.float32)


def lookup(table: dict, source: dict, k: int = HIST) -> tuple[np.ndarray, np.ndarray]:
    """For each row of `table`, the base logits at the k board states before it, read from `source` (a table of
    the same model holding those board states: a *_hist table, or the table itself when it has whole games).
    Returns (hist (N, k, 3), ok (N, k)); every board state from ply 0 on must be found."""
    num = {g: i for i, g in enumerate(table["ids"].tolist())}
    sg = np.array([num.get(g, -1) for g in source["ids"].tolist()])[source["game"]]
    keep = sg >= 0
    skey = sg[keep].astype(np.int64) * 4096 + source["ply"][keep]
    order = np.argsort(skey)
    skey, slog = skey[order], source["vlogits"][keep][order]
    hist = np.zeros((len(table["ply"]), k, 3), np.float32)
    ok = np.zeros((len(table["ply"]), k), bool)
    for j in range(1, k + 1):
        t = table["ply"].astype(np.int64) - j
        want = t >= 0
        key = table["game"].astype(np.int64) * 4096 + t
        pos = np.clip(np.searchsorted(skey, key), 0, len(skey) - 1)
        found = skey[pos] == key
        assert found[want].all(), f"{int((want & ~found).sum())} board states {j} plies back are not in the source table"
        hist[want, j - 1] = slog[pos[want]]
        ok[:, j - 1] = want
    return hist, ok


def apply(state: dict, table: dict, source: dict, base_logits: np.ndarray | None = None) -> np.ndarray:
    """The corrected (loss, draw, win) logits for the mover on every row of `table`."""
    m = from_state(state)
    base = table["vlogits"] if base_logits is None else base_logits
    hist, ok = lookup(table, source, m.k)
    with torch.no_grad():
        z = m(torch.from_numpy(base.astype(np.float32)), torch.from_numpy(inputs(base, hist, ok, m.k)),
              torch.from_numpy(table["feat"]) if m.d_feat else None)
    return z.numpy()


class Runner:
    """Base logits and features of live board states through a `Maia`, and the corrected value along a game."""

    def __init__(self, maia, state: dict):
        self.maia, self.head = maia, from_state(state)
        self._feat = self._logits = None
        maia.model.last_ln.register_forward_hook(lambda mod, inp, out: setattr(self, "_feat", out))

    def base(self, boards, self_elos, oppo_elos):
        """(logits (N, 3), feat (N, d)) of boards that are not over, one model call per `maia.batch`."""
        logits, feats = [], []
        m = self.maia
        keep, m.batch = m.batch, 10 ** 9
        try:
            for s in range(0, len(boards), 256):
                part = boards[s:s + 256]
                sl = slice(s, s + 256)
                ev = m.evaluate(part, self_elos if np.isscalar(self_elos) else self_elos[sl],
                                oppo_elos if np.isscalar(oppo_elos) else oppo_elos[sl])
                assert all(e is not None for e in ev)
                w = np.array([[e.loss, e.draw, e.win] for e in ev], np.float64)
                logits.append(np.log(np.clip(w, 1e-12, 1)))                  # logits up to a constant per row
                feats.append(self._feat.float().cpu().numpy())
        finally:
            m.batch = keep
        return np.concatenate(logits), np.concatenate(feats)

    def correct(self, base_logits, feat, hist, ok):
        """Corrected mover's (loss, draw, win) probabilities."""
        with torch.no_grad():
            z = self.head(torch.from_numpy(base_logits.astype(np.float32)),
                          torch.from_numpy(inputs(base_logits, hist, ok, self.head.k)),
                          torch.from_numpy(feat.astype(np.float32)) if self.head.d_feat else None)
        return softmax(z.double().numpy())


def before(game: dict, ply: int, k: int = HIST) -> list[tuple[chess.Board, int, int]]:
    """(board, mover's rating, opponent's rating) at ply - 1, ply - 2, ... down to ply - k or the start."""
    moves = game["moves"].split()
    out = []
    b = chess.Board()
    boards = []
    for t in range(ply):
        boards.append(b.copy())
        b.push_uci(moves[t])
    for j in range(1, k + 1):
        if ply - j < 0:
            break
        pb = boards[ply - j]
        white = pb.turn == chess.WHITE
        out.append((pb, game["white_elo"] if white else game["black_elo"], game["black_elo"] if white else game["white_elo"]))
    return out


class HistoryMaia:
    """A `Maia` whose value is corrected by a history head, for use wherever a plain evaluator goes (the deep
    value's tree, scripts/one_move_step.py). The board one ply back is the board with its last move undone: in a
    tree that is the parent node, so the correction costs no model evaluation beyond the tree's own (base
    evaluations are kept). Heads that read the 256 features are not supported here."""

    def __init__(self, maia, state: dict):
        self.maia, self.head = maia, from_state(state)
        assert self.head.d_feat == 0, "only history heads that read values alone (history1-*, history8-*, not history8-features-*)"
        self.name, self.device = maia.name, maia.device
        self.base: dict[tuple, object] = {}

    @property
    def evals(self):
        return self.maia.evals

    @staticmethod
    def _key(b, me, op):
        return (b.root().fen(), tuple(m.uci() for m in b.move_stack), int(me), int(op))

    def evaluate(self, boards, self_elos, oppo_elos):
        n = len(boards)
        se = [int(self_elos)] * n if np.isscalar(self_elos) else [int(x) for x in self_elos]
        oe = [int(oppo_elos)] * n if np.isscalar(oppo_elos) else [int(x) for x in oppo_elos]
        K = self.head.k
        chains = []                                              # per board: itself, then up to K boards before it
        for b, me, op in zip(boards, se, oe):
            chain, cur, a, o = [(b, me, op)], b, me, op
            for _ in range(K):
                if not cur.move_stack:
                    break
                cur = cur.copy()
                cur.pop()
                a, o = o, a
                chain.append((cur, a, o))
            chains.append(chain)
        if len(self.base) > 300_000:                             # kept only to save evaluations
            self.base.clear()
        todo = {}
        for chain in chains:
            for b, me, op in chain:
                k = self._key(b, me, op)
                if k not in self.base and k not in todo:
                    todo[k] = (b, me, op)
        if todo:
            ks = list(todo)
            ev = self.maia.evaluate([todo[k][0] for k in ks], [todo[k][1] for k in ks], [todo[k][2] for k in ks])
            self.base.update(zip(ks, ev))
        out = [None] * n
        live = [i for i in range(n) if self.base[self._key(*chains[i][0])] is not None]
        if not live:
            return out
        lg = lambda e: np.log(np.clip(np.array([e.loss, e.draw, e.win]), 1e-12, 1))
        now = np.stack([lg(self.base[self._key(*chains[i][0])]) for i in live])
        hist = np.zeros((len(live), K, 3), np.float32)
        ok = np.zeros((len(live), K), bool)
        for r, i in enumerate(live):
            for j, c in enumerate(chains[i][1:]):
                hist[r, j], ok[r, j] = lg(self.base[self._key(*c)]), True
        with torch.no_grad():
            z = self.head(torch.from_numpy(now.astype(np.float32)), torch.from_numpy(inputs(now, hist, ok, K)))
        p = softmax(z.double().numpy())
        from deep_value.engine import Eval
        for r, i in enumerate(live):
            e = self.base[self._key(*chains[i][0])]
            out[i] = Eval(e.policy, float(p[r, 2]), float(p[r, 1]), float(p[r, 0]))
        return out
