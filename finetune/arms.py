"""What the report scripts read: the value of each arm on a table, and the stored rows of the tree runs.

Everything is read from data/report/ when it is there (the slim copy that scripts/export_report.py writes, kept in
git), and otherwise from where it was made: the cached tables in data/cache/, the checkpoints, and the result
folders of evals/tree-value/results (the plain trees) and evals/results.

A one-evaluation arm's value on a table (scripts/build_tables.py) is made in one of three ways:

    a trained value head            applied to the table's cached features
    more than a head                the table built through that checkpoint (`squares-*`, `tower*`, `all-*`)
    a history head                  applied to the base values of its model, now and at the plies before

Tree arms are rows written by the eval scripts in evals/tree-value, one JSON line per board state.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import CHECKPOINTS, TREE_EVALS, OCT_SAMPLE, REPORT, history
from .data import load_table, read_games, table_path
from .measures import apply_offset, fit_offset, softmax, white_wdl
from .model import HISTORY, head_module

WHOLE_GAMES = REPORT / "whole_games.json"                  # the ids of the whole games the tree runs cover


def slim(model: str) -> str:
    return model.replace("maia3-", "")


def table(name: str, model: str) -> dict:
    """A table of the released `model`: its slim copy (no cached features) if there is one, else the cached table."""
    p = REPORT / "tables" / f"{name}_{slim(model)}.npz"
    if not p.exists():
        return load_table(name, model)
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def arm_file(arm: str, model: str) -> Path:
    """The slim copy of a trained arm: its logits on `oct_large` and `oct_whole`, and its policy's top-1 if it has its own."""
    return REPORT / "arms" / f"{model}-{arm}.npz"


def deep_rows(run: str) -> dict:
    """The rows of a plain-tree run in evals/tree-value/results (`games`, `main-5m`, `tail_deep`, ...)."""
    here = REPORT / "deep-value" / run
    return rows_of(here if here.exists() else TREE_EVALS / "results" / run)


def rows_of(folder: Path) -> dict:
    """The rows of a results folder, by (game id, ply)."""
    out = {}
    for f in sorted(Path(folder).glob("*.jsonl*")):        # .jsonl, or .jsonl.gz in data/report/
        with (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)) as lines:
            for line in lines:
                r = json.loads(line)
                out[(r["game"], r["ply"])] = r
    return out


def result_white(t: dict) -> np.ndarray:
    """The game result for White (1, 0.5 or 0) at each row of a table."""
    return np.where(t["white_to_move"], t["label"], 2 - t["label"]) / 2


def released_wdl(t: dict) -> np.ndarray:
    """White's (win, draw, loss) at each row of a table, from the value head of the model the table was built with."""
    return white_wdl(t["vlogits"], t["white_to_move"])


def available(arm: str, name: str, model: str) -> bool:
    """Whether a trained arm's value on the table `name` can be had: from its slim copy, or from its checkpoint
    and the tables it needs."""
    if arm_file(arm, model).exists():
        return True
    if not (CHECKPOINTS / f"{model}-value-{arm}.pt").exists():
        return False
    if arm.startswith("history"):
        base = model if "-on-" not in arm else f"{model}-{arm.split('-on-')[1]}"
        return all(table_path(n, base).exists() for n in ([name] if name == "oct_whole" else [name, name + "_hist"]))
    return arm.startswith("head-") or table_path(name, f"{model}-{arm}").exists()


def top1(arm: str, model: str) -> np.ndarray:
    """Whether the policy's first choice is the move played, at each row of `oct_large`, for an arm with its own policy."""
    if arm_file(arm, model).exists():
        with np.load(arm_file(arm, model)) as z:
            return z["top1"]
    return load_table("oct_large", f"{model}-{arm}")["top1"]


def trained_wdl(arm: str, name: str, table: dict, model: str) -> np.ndarray:
    """White's (win, draw, loss) of a trained one-evaluation arm at each row of the table `name` of `model`."""
    return white_wdl(trained_logits(arm, name, table, model), table["white_to_move"])


def trained_logits(arm: str, name: str, table: dict, model: str, stored: bool = True) -> np.ndarray:
    """The arm's (loss, draw, win) logits for the mover at each row; `stored=False` makes them afresh from the
    checkpoint and the cached tables even when there is a slim copy."""
    if stored and arm_file(arm, model).exists():
        with np.load(arm_file(arm, model)) as z:
            assert name in z.files, f"{arm} on {name} is not in data/report/: add it to scripts/export_report.py"
            assert len(z[name]) == len(table["ply"]), (arm, name)
            return z[name]
    state = torch.load(CHECKPOINTS / f"{model}-value-{arm}.pt", map_location="cpu", weights_only=True)
    hist = {k[len(HISTORY):]: v for k, v in state.items() if k.startswith(HISTORY)}
    if hist:                                               # base values: the released model's, or those of the model after "-on-"
        base = model if "-on-" not in arm else f"{model}-{arm.split('-on-')[1]}"
        t = load_table(name, base)
        assert np.array_equal(t["ply"], table["ply"]) and np.array_equal(t["game"], table["game"]), name
        source = t if name == "oct_whole" else load_table(name + "_hist", base)
        return history.apply(hist, t, source)
    if table_path(name, f"{model}-{arm}").exists():        # more than a head: a table built through the checkpoint
        t = load_table(name, f"{model}-{arm}")
        assert np.array_equal(t["ply"], table["ply"]) and np.array_equal(t["game"], table["game"]), name
        return t["vlogits"]
    with torch.no_grad():
        return head_module(state).double()(torch.from_numpy(table["feat"]).double()).numpy()


class Offset:
    """`offset`: three numbers added to the logit of the released value, by pieces on the board. Fitted against
    results on the main-run board states of the October games that are not among the whole games."""

    def __init__(self, model: str, whole: dict):
        t = table("oct_main", model)
        mask = ~np.isin(t["ids"][t["game"]], whole["ids"])
        self.w = fit_offset(self._mover(t)[mask], t["pieces"][mask], t["label"][mask] / 2)
        self.positions, self.games = int(mask.sum()), len(set(t["ids"][t["game"]][mask]))

    @staticmethod
    def _mover(t: dict) -> np.ndarray:
        p = softmax(t["vlogits"])
        return p[:, 2] + 0.5 * p[:, 1]

    def mover(self, value, pieces) -> np.ndarray:
        """The offset applied to values given for the player to move."""
        return apply_offset(self.w, np.atleast_1d(np.asarray(value, float)), np.atleast_1d(pieces))

    def value(self, t: dict) -> np.ndarray:
        """White's value at each row of a table (a scalar: the offset has no win, draw and loss)."""
        v = apply_offset(self.w, self._mover(t), t["pieces"])
        return np.where(t["white_to_move"], v, 1 - v)


def whole_game_ids(n: int = 60) -> list[str]:
    if WHOLE_GAMES.exists():
        ids = json.loads(WHOLE_GAMES.read_text())
        assert len(ids) == n
        return ids
    sys.path.insert(0, str(TREE_EVALS))
    from run_eval import balanced
    return [g["id"] for g in balanced(read_games(OCT_SAMPLE), n)]


def in_tree_games(whole: dict, n: int = 60) -> np.ndarray:
    """Which rows of the `oct_whole` table belong to the `n` whole games the tree runs cover (those that
    evals/tree-value/run_games.py takes)."""
    ids = whole_game_ids(n)
    return np.isin(whole["ids"][whole["game"]], ids)
