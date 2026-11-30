"""The three measures of docs/plan.md: stability along whole games, value accuracy against results, policy accuracy.

Values here are White's win + draw / 2, between 0 and 1, unless a name says "mover". Probabilities are
(win, draw, loss) for White, the order of the maia3-deep-value result files.
"""

from __future__ import annotations

import numpy as np

RNG_SEED = 0
N_BOOT = 1000


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def white_wdl(mover_logits: np.ndarray, white_to_move: np.ndarray) -> np.ndarray:
    """(loss, draw, win) logits for the mover -> (win, draw, loss) probabilities for White."""
    p = softmax(mover_logits)
    return np.where(white_to_move[:, None], p[:, ::-1], p)


def value(wdl: np.ndarray) -> np.ndarray:
    return wdl[:, 0] + 0.5 * wdl[:, 1]


def boot(per_game: list, stat, n: int = N_BOOT, seed: int = RNG_SEED) -> tuple[float, float]:
    """95% interval of `stat(list of per-game items)` from resampling whole games."""
    rng = np.random.default_rng(seed)
    G = len(per_game)
    out = [stat([per_game[i] for i in rng.integers(0, G, G)]) for _ in range(n)]
    return tuple(np.percentile(out, [2.5, 97.5]))


# --- stability ------------------------------------------------------------------------------------------------

def game_changes(v: np.ndarray, ply: np.ndarray) -> dict:
    """One whole game (`v` White's value at consecutive plies starting at `ply[0]`): the change over each move in
    points, the mover's drop over it, and pairs of successive changes, each tagged with the ply before the move."""
    c = np.diff(v) * 100
    t = ply[:-1]
    white = t % 2 == 0
    return {"ply": t, "change": c, "drop": np.where(white, -c, c), "pair": np.c_[c[:-1], c[1:]], "pair_ply": t[:-1]}


def stability(games: list[dict], lo: int = 0, hi: int = 10 ** 6) -> dict:
    """Stability over the moves made from plies lo..hi-1 of the given games (output of game_changes)."""
    ch = np.concatenate([g["change"][(g["ply"] >= lo) & (g["ply"] < hi)] for g in games])
    dr = np.concatenate([g["drop"][(g["ply"] >= lo) & (g["ply"] < hi)] for g in games])
    pr = np.concatenate([g["pair"][(g["pair_ply"] >= lo) & (g["pair_ply"] < hi)] for g in games])
    return {"n": len(ch), "sd": ch.std(), "corr": np.corrcoef(pr[:, 0], pr[:, 1])[0, 1],
            "share5": np.mean(np.abs(ch) >= 5) * 100, "drop": dr.mean()}


def stability_table(v: np.ndarray, game: np.ndarray, ply: np.ndarray, with_intervals: bool = True) -> dict:
    """Stability for all moves, moves before ply 60 and moves from ply 60 on, with intervals over games."""
    games = []
    for g in np.unique(game):
        m = game == g
        o = np.argsort(ply[m])
        games.append(game_changes(v[m][o], ply[m][o]))
    out = {}
    for name, (lo, hi) in {"all": (0, 10 ** 6), "early": (0, 60), "late": (60, 10 ** 6)}.items():
        s = stability(games, lo, hi)
        if with_intervals:
            keep = [g for g in games if ((g["pair_ply"] >= lo) & (g["pair_ply"] < hi)).any()]
            for k in ("sd", "corr", "share5", "drop"):
                s[k + "_ci"] = boot(keep, lambda gs: stability(gs, lo, hi)[k], n=300)
        out[name] = s
    return out


# --- value accuracy ---------------------------------------------------------------------------------------------

def value_losses(wdl: np.ndarray, result: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per board state: squared error of the value, and cross-entropy with probabilities clipped at 1e-4 and
    renormalised (as maia3-deep-value/evals/report.py, so an exact 0 from a mate in the tree stays finite)."""
    se = (value(wdl) - result) ** 2
    p = np.clip(wdl, 1e-4, 1)
    p = p / p.sum(axis=1, keepdims=True)
    col = np.where(result == 1, 0, np.where(result == 0.5, 1, 2))
    return se, -np.log(p[np.arange(len(result)), col])


def paired(x: np.ndarray, base: np.ndarray | None, game: np.ndarray, n: int = N_BOOT) -> dict:
    """Mean of x, and the mean and 95% interval of x - base, resampling whole games."""
    rng = np.random.default_rng(RNG_SEED)
    ids, inv = np.unique(game, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    sx = np.bincount(inv, x)
    out = {"mean": x.mean()}
    pick = rng.integers(0, len(ids), (n, len(ids)))
    out["ci"] = tuple(np.percentile(sx[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5]))
    if base is not None:
        sd = np.bincount(inv, x - base)
        out["diff"] = (x - base).mean()
        out["diff_ci"] = tuple(np.percentile(sd[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5]))
    return out


def mover_bias(wdl: np.ndarray, result: np.ndarray, white_to_move: np.ndarray) -> np.ndarray:
    """Per board state, in points: how far the estimate over-rates the player to move."""
    return np.where(white_to_move, 1, -1) * (value(wdl) - result) * 100


# --- `offset`: the fitted piece-count offset ----------------------------------------------------------------------

def _offset_features(pieces: np.ndarray) -> np.ndarray:
    x = (32 - np.asarray(pieces, dtype=float)) / 10
    return np.c_[np.ones(len(x)), x, x * x]


def fit_offset(mover_value: np.ndarray, pieces: np.ndarray, mover_result: np.ndarray) -> np.ndarray:
    """Three numbers: an offset on the logit of the mover's value, quadratic in pieces on the board, fitted by
    logistic regression against results with the slope fixed at 1 (as analysis/piece_count_offset.py)."""
    v = np.clip(mover_value, 1e-4, 1 - 1e-4)
    lg = np.log(v / (1 - v))
    X = _offset_features(pieces)
    w = np.zeros(3)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(lg + X @ w)))
        g = X.T @ (p - mover_result) / len(p)
        H = (X * (p * (1 - p))[:, None]).T @ X / len(p)
        w -= np.linalg.solve(H, g)
    return w


def apply_offset(w: np.ndarray, mover_value: np.ndarray, pieces: np.ndarray) -> np.ndarray:
    v = np.clip(mover_value, 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-(np.log(v / (1 - v)) + _offset_features(pieces) @ w)))
