"""The data builder: games -> board states -> one forward pass of the frozen model -> a cached table.

A table (one .npz in data/cache/) holds, per board state:

    feat      (N, d) float32   the output of `last_ln`: what the value head reads (256 numbers for 5M)
    vlogits   (N, 3) float32   the released value head's logits, ordered (loss, draw, win) for the mover
    top1      (N,)   bool      the policy's likeliest legal move is the move played
    nll       (N,)   float32   -log of the policy's probability (over legal moves) of the move played
    game      (N,)   int32     index into `ids`
    ply, plies, pieces, late, mover_elo, oppo_elo, white_to_move, time_forfeit
    label     (N,)   int8      the game result for the mover: 0 loss, 1 draw, 2 win
    stratum   (N,)   int8      0 drawn uniformly; 1 an extra draw from ply 60 on (training only)
    ids       (G,)   str       game ids

`late` marks board states after either player first had under 30 seconds, so they can be dropped later.
The model's input is not stored: it is rebuilt from the games file and (game, ply) in about a millisecond.
"""

from __future__ import annotations

import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from stable_value.engine import HISTORY, _mirror, _piece_planes

from . import CACHE
from .measures import softmax

FIRST_PLY = 8            # as evals/tree-value/run_eval.py
LATE_PLY = 60            # where the value head's lean starts (docs/findings.md)
LATE_CLOCK = 30          # seconds
SCORE = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
N_MOVES = 4352

_INDEX: dict[str, int] | None = None


def move_index() -> dict[str, int]:
    global _INDEX
    if _INDEX is None:
        from maia3 import utils
        _INDEX = {u: i for i, u in enumerate(utils.get_all_possible_moves())}
    return _INDEX


# --- which board states of a game -----------------------------------------------------------------------

def plies_all(game: dict) -> list[tuple[int, int]]:
    return [(t, 0) for t in range(len(game["moves"].split()))]


def plies_eval(game: dict, k: int = 5) -> list[tuple[int, int]]:
    """The board states evals/tree-value/run_eval.py scores: `k` plies from ply 8 on, seeded by the game id."""
    n = len(game["moves"].split())
    return [(t, 0) for t in sorted(random.Random(game["id"]).sample(range(FIRST_PLY, n), min(k, n - FIRST_PLY)))]


def plies_uniform(game: dict, k: int = 8) -> list[tuple[int, int]]:
    """`k` plies from ply 8 on, uniformly (a different seed from plies_eval)."""
    n = len(game["moves"].split())
    return [(t, 0) for t in sorted(random.Random("u" + game["id"]).sample(range(FIRST_PLY, n), min(k, n - FIRST_PLY)))]


def plies_train(game: dict, k_uniform: int = 2, k_late: int = 2) -> list[tuple[int, int]]:
    """Training draw: `k_uniform` plies uniformly from the whole game (stratum 0), then `k_late` more from ply 60
    on (stratum 1). A game that ends before ply 60 gives only its uniform draws.

    The uniform draw starts at ply 0, not ply 8: the stability measure runs over whole games, and a head trained
    only from ply 8 on came out badly wrong on the first 8 plies (mover drop -6.6 points there)."""
    n = len(game["moves"].split())
    rng = random.Random("t" + game["id"])
    first = rng.sample(range(n), min(k_uniform, n))
    pool = [t for t in range(LATE_PLY, n) if t not in first]
    extra = rng.sample(pool, min(k_late, len(pool)))
    return sorted([(t, 0) for t in first] + [(t, 1) for t in extra])


HIST = 8          # how many earlier board states of the game a history head may see (finetune/history.py)


def _before(plies: list[tuple[int, int]], back: int = HIST) -> list[tuple[int, int]]:
    """The up to `back` board states before each of `plies` (stratum 2): where the value's history is read."""
    return [(s, 2) for s in sorted({t - j for t, _ in plies for j in range(1, back + 1) if t - j >= 0})]


def plies_train_hist(game: dict) -> list[tuple[int, int]]:
    return _before(plies_train(game))


def plies_uniform_hist(game: dict) -> list[tuple[int, int]]:
    return _before(plies_uniform(game))


def plies_eval_hist(game: dict) -> list[tuple[int, int]]:
    return _before(plies_eval(game))


def _one_back(plies):          # a named function, so worker processes can find it
    return lambda game: _before(plies(game), 1)


MODES = {"all": plies_all, "eval": plies_eval, "uniform": plies_uniform, "train": plies_train,
         "train_hist": plies_train_hist, "uniform_hist": plies_uniform_hist, "eval_hist": plies_eval_hist,
         # the same with only the board state one ply before (enough for the `history1-*` arms, an eighth of the cost)
         "train_hist1": _one_back(plies_train), "uniform_hist1": _one_back(plies_uniform), "eval_hist1": _one_back(plies_eval)}


# --- one game -> arrays ---------------------------------------------------------------------------------

def encode_game(game: dict, plies: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    """The model's input and the labels for the given (ply, stratum) of one game."""
    index = move_index()
    moves, clocks = game["moves"].split(), game["clocks"]
    res = SCORE[game["result"]]
    want = dict(plies)
    planes_at = {max(s, 0) for t in want for s in range(t - HISTORY + 1, t + 1)}
    planes: dict[int, np.ndarray] = {}
    k = len(want)
    out = {"x": np.zeros((k, 64, 12 * HISTORY), np.uint8), "legal": np.zeros((k, N_MOVES), bool),
           "played": np.zeros(k, np.int16), "ply": np.zeros(k, np.int16), "plies": np.full(k, len(moves), np.int16),
           "pieces": np.zeros(k, np.int8), "late": np.zeros(k, bool), "mover_elo": np.zeros(k, np.int16),
           "oppo_elo": np.zeros(k, np.int16), "white_to_move": np.zeros(k, bool), "label": np.zeros(k, np.int8),
           "stratum": np.zeros(k, np.int8),
           "time_forfeit": np.full(k, game["termination"] != "Normal", bool)}
    b = chess.Board()
    low = 10 ** 9                  # the lowest clock either player has shown before this ply
    row = 0
    for t in range(max(want, default=-1) + 1):
        if t in planes_at:
            planes[t] = _piece_planes(b)
        if t in want:
            # oldest first, the current board last, padded at the front with the earliest position
            out["x"][row] = np.concatenate([planes[max(s, 0)] for s in range(t - HISTORY + 1, t + 1)], axis=1)
            white = b.turn == chess.WHITE
            frame = (lambda u: u) if white else _mirror
            out["legal"][row, [index[frame(m.uci())] for m in b.legal_moves]] = True
            out["played"][row] = index[frame(moves[t])]
            out["ply"][row] = t
            out["pieces"][row] = chess.popcount(b.occupied)
            out["late"][row] = low < LATE_CLOCK
            out["mover_elo"][row] = game["white_elo"] if white else game["black_elo"]
            out["oppo_elo"][row] = game["black_elo"] if white else game["white_elo"]
            out["white_to_move"][row] = white
            out["label"][row] = round(2 * (res if white else 1 - res))
            out["stratum"][row] = want[t]
            row += 1
        b.push_uci(moves[t])
        low = min(low, clocks[t])
    return out


def _encode_chunk(job):
    mode, games = job
    parts = [encode_game(g, MODES[mode](g)) for g in games]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["legal"] = np.packbits(out["legal"], axis=1)
    out["game_local"] = np.concatenate([np.full(len(p["ply"]), i, np.int32) for i, p in enumerate(parts)])
    return out


def encoded_chunks(games: list[dict], mode: str, workers: int = 6, chunk: int = 64):
    """Encoded arrays for `games`, a chunk of games at a time, in order. `game` indexes into `games`."""
    jobs = [(mode, games[s:s + chunk]) for s in range(0, len(games), chunk)]
    if workers <= 1:
        it = map(_encode_chunk, jobs)
        pool = None
    else:
        pool = Pool(workers)
        it = pool.imap(_encode_chunk, jobs)
    try:
        for n, out in enumerate(it):
            out["game"] = out.pop("game_local") + n * chunk
            out["legal"] = np.unpackbits(out["legal"], axis=1, count=N_MOVES).astype(bool)
            yield out
    finally:
        if pool is not None:
            pool.terminate()


# --- the frozen model -----------------------------------------------------------------------------------

class Forward:
    """One pass of a Maia-3 model that also returns the output of `last_ln` (the value head's input)."""

    def __init__(self, maia):
        self.maia, self.torch = maia, maia.torch
        self._feat = None
        maia.model.last_ln.register_forward_hook(lambda mod, inp, out: setattr(self, "_feat", out))

    def __call__(self, enc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        torch, dev = self.torch, self.maia.device
        with torch.no_grad():
            x = torch.from_numpy(enc["x"]).to(dev).float()
            se = torch.from_numpy(enc["mover_elo"].astype(np.int64)).to(dev)
            oe = torch.from_numpy(enc["oppo_elo"].astype(np.int64)).to(dev)
            logits, value, _ = self.maia.model(x, se, oe)
            masked = logits.float().masked_fill(~torch.from_numpy(enc["legal"]).to(dev), float("-inf"))
            logp = torch.log_softmax(masked, dim=-1)
            played = torch.from_numpy(enc["played"].astype(np.int64)).to(dev)
            nll = -logp.gather(1, played[:, None])[:, 0]
            top1 = masked.argmax(dim=-1) == played
            return {"feat": self._feat.float().cpu().numpy(), "vlogits": value.float().cpu().numpy(),
                    "nll": nll.cpu().numpy(), "top1": top1.cpu().numpy(), "logp": logp.cpu().numpy()}


KEEP = ("ply", "plies", "pieces", "late", "mover_elo", "oppo_elo", "white_to_move", "label", "stratum",
        "time_forfeit", "game")


def build_table(games: list[dict], mode: str, maia, *, batch: int = 512, workers: int = 6, log=print, feat: bool = True) -> dict:
    """Encode the board states of `games`, run the model once over them, and return the table.
    `feat=False` leaves the 256 features out (history tables need only the value logits)."""
    fwd = Forward(maia)
    out_keys = ("feat", "vlogits", "nll", "top1") if feat else ("vlogits", "nll", "top1")
    cols: dict[str, list] = {k: [] for k in KEEP + out_keys}
    pending: list[dict] = []
    n_pending = 0
    t0, done = time.time(), 0

    def flush():
        nonlocal pending, n_pending, done
        if not pending:
            return
        enc = {k: np.concatenate([p[k] for p in pending]) for k in pending[0]}
        for s in range(0, len(enc["ply"]), batch):
            part = {k: v[s:s + batch] for k, v in enc.items()}
            res = fwd(part)
            for k in out_keys:
                cols[k].append(res[k])
        for k in KEEP:
            cols[k].append(enc[k])
        done += len(enc["ply"])
        pending, n_pending = [], 0

    last = t0
    for enc in encoded_chunks(games, mode, workers=workers):
        pending.append(enc)
        n_pending += len(enc["ply"])
        if n_pending >= 8 * batch:
            flush()
            if time.time() - last > 60:
                last = time.time()
                log(f"   {done} board states, {done / (last - t0):.0f}/s", flush=True)
    flush()
    table = {k: np.concatenate(v) for k, v in cols.items()}
    table["ids"] = np.array([g["id"] for g in games])
    log(f"   {done} board states from {len(games)} games in {(time.time() - t0) / 60:.1f} min")
    return table


# --- files ------------------------------------------------------------------------------------------------

def read_games(path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def label_files(name: str) -> list[Path]:
    """The files of one set of deep-value labels: <name>.jsonl and the parts written elsewhere (<name>.part-*.jsonl)."""
    d = CACHE / "deep_labels"
    return [p for p in [d / f"{name}.jsonl"] + sorted(d.glob(f"{name}.part-*.jsonl")) if p.exists()]


def read_labels(name: str) -> dict[tuple[str, int], dict]:
    """(game id, ply) -> the label row of scripts/label_deep.py, over every file of the set. A line cut short
    by an interrupted write is skipped."""
    out = {}
    for path in label_files(name):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[(r["game"], r["ply"])] = r
    return out


def label_order(games: list[dict], states: int) -> list[tuple[int, list[int]]]:
    """(game index, its training plies) in the fixed order the labeller takes them, until `states` board states
    are covered. Every board state of a game goes together, so a smaller `states` is a subset of a larger one."""
    by_game = {i: [t for t, _ in plies_train(g)] for i, g in enumerate(games)}
    order = sorted(i for i, p in by_game.items() if p)
    random.Random(6).shuffle(order)
    out, n = [], 0
    for g in order:
        if n >= states:
            break
        out.append((g, by_game[g]))
        n += len(by_game[g])
    return out


def labelled_rows(table: dict, games: list[dict], states: int) -> np.ndarray:
    """The rows of the `train` table for the first `states` board states of `label_order`, in that order."""
    row = {(i, t): n for n, (i, t) in enumerate(zip(table["ids"][table["game"]].tolist(), table["ply"].tolist()))}
    return np.array([row[(games[g]["id"], t)] for g, plies in label_order(games, states) for t in plies])


def soft_targets(table: dict, name: str, states: int | None = None) -> np.ndarray:
    """(N, 3) deep-value targets of the label set `name` for the rows of a table, ordered (loss, draw, win) for
    the mover; NaN where a row has no label. `states` keeps only the first that many board states of `label_order`."""
    soft = np.full((len(table["ply"]), 3), np.nan, np.float32)
    labels = read_labels(name)
    if not labels:
        return soft
    row = {(i, t): n for n, (i, t) in enumerate(zip(table["ids"][table["game"]].tolist(), table["ply"].tolist()))}
    gap = 0.0
    released = softmax(table["vlogits"])
    keep = None
    if states is not None:
        games = read_games(CACHE / "games_2026-09.jsonl")
        keep = {(games[g]["id"], t) for g, plies in label_order(games, states) for t in plies}
    for r in labels.values():
        if keep is not None and (r["game"], r["ply"]) not in keep:
            continue
        n = row[(r["game"], r["ply"])]
        w, d, l = r["deep"]
        soft[n] = (l, d, w) if table["white_to_move"][n] else (w, d, l)
        z = r["zero_hop"] if table["white_to_move"][n] else r["zero_hop"][::-1]
        gap = max(gap, float(np.abs(np.array(z[::-1]) - released[n]).max()))
    soft /= soft.sum(1, keepdims=True)
    print(f"{name}: {int((~np.isnan(soft[:, 0])).sum())} labelled board states; the labeller's zero-hop against the "
          f"table's value head, largest gap in a probability {gap:.1e}")
    return soft


def table_path(name: str, model: str) -> Path:
    return CACHE / f"{name}_{model.replace('maia3-', '')}.npz"


def save_table(table: dict, name: str, model: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = table_path(name, model)
    np.savez(p, **table)
    return p


def load_table(name: str, model: str = "maia3-5m") -> dict:
    with np.load(table_path(name, model)) as z:
        return {k: z[k] for k in z.files}
