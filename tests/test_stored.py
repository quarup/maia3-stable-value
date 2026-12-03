"""The package reproduces stored results with the real 79M model, on the README's example stretch: game klZArXVF,
plies 63 to 73 (lichess.org/klZArXVF#63).

    evals/results/games-79m-history1-tree       Stable Value at eps 0.01 (field `deep`) and the smoothed prediction
                                                alone (field `zero_hop`), run with finetune.history.HistoryMaia
    evals/tree-value/results/games              the plain tree at eps 0.002 (`deep`), eps 0.01 (`eps`) and Maia-3's
                                                value head (`zero_hop`), run by maia3-tree-value before the merge

The rows are rounded to 4 decimals. Runs when the 79M weights are already downloaded (or with
STABLE_VALUE_MODEL_TESTS=1, which downloads them); about 15 seconds on a laptop CPU.
"""
import json
import os
from pathlib import Path

import chess
import pytest

ROOT = Path(__file__).resolve().parents[1]
GAME, PLIES = "klZArXVF", range(63, 74)
TOL = 2e-4


def _weights_here() -> bool:
    try:
        from maia3 import model_registry
        model_registry.resolve_checkpoint_path(model_registry.resolve_model_spec("maia3-79m"), local_files_only=True)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not (os.environ.get("STABLE_VALUE_MODEL_TESTS") == "1" or _weights_here()),
                                reason="needs the maia3-79m weights (set STABLE_VALUE_MODEL_TESTS=1 to download them)")


def rows(run: Path) -> dict:
    return {r["ply"]: r for f in sorted(run.glob("*.jsonl")) for r in map(json.loads, open(f)) if r["game"] == GAME}


@pytest.fixture(scope="module")
def game():
    g = next(g for g in map(json.loads, open(ROOT / "evals/tree-value/data/games.jsonl")) if g["id"] == GAME)
    moves = g["moves"].split()

    def board(ply):
        b = chess.Board()
        for u in moves[:ply]:
            b.push_uci(u)
        return b
    return board, g["white_elo"], g["black_elo"]


@pytest.fixture(scope="module")
def maia():
    from stable_value import Maia
    return Maia("maia3-79m")


@pytest.mark.parametrize("eps, field", [(0.01, "deep"), (None, "zero_hop")])
def test_stable_value_and_the_smoothed_prediction_reproduce_the_stored_run(game, maia, eps, field):
    from stable_value import StableValue

    stored = rows(ROOT / "evals/results/games-79m-history1-tree")
    assert json.loads((ROOT / "evals/results/games-79m-history1-tree/run.json").read_text())["eps"] == 0.01
    board, we, be = game
    sv = StableValue("maia3-79m", eps=eps, smoothed=True, evaluator=maia)
    for ply in PLIES:                                      # move by move: one cache for the stretch
        v = sv.value(board(ply), we, be)
        assert v.wdl == pytest.approx(tuple(stored[ply][field]), abs=TOL), ply
        assert v.nodes == (stored[ply]["nodes"] if eps else 1)


def test_a_game_reuses_evaluations_along_the_stretch(game, maia):
    from stable_value import StableValue

    board, we, be = game
    sv = StableValue("maia3-79m", eps=0.01, smoothed=True, evaluator=maia)
    start = sv.evals
    nodes = sum(sv.value(board(ply), we, be).nodes for ply in PLIES)
    assert sv.evals - start < 2 / 3 * nodes                # at least a third saved


def test_tree_value_reproduces_the_stored_plain_tree(game, maia):
    from stable_value import StableValue

    stored = rows(ROOT / "evals/tree-value/results/games")
    assert json.loads((ROOT / "evals/tree-value/results/games/run.json").read_text())["eps"] == 0.002
    board, we, be = game
    ply = PLIES[0]
    for eps, want in ((0.002, stored[ply]["deep"]), (0.01, stored[ply]["eps"]["0.01"]), (None, stored[ply]["zero_hop"])):
        v = StableValue("maia3-79m", eps=eps, smoothed=False, evaluator=maia).value(board(ply), we, be)
        assert v.wdl == pytest.approx(tuple(want), abs=TOL), eps
