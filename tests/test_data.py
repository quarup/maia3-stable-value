"""The data builder without the model: inputs, labels, the late flag, sampling and the split."""
import json
from pathlib import Path

import chess
import numpy as np

from stable_value.engine import history_planes
from finetune.data import encode_game, plies_all, plies_eval, plies_train
from finetune.train import is_val

GAMES = [json.loads(l) for l in open(Path(__file__).parents[1] / "data/samples/games_2024-06.jsonl")][::25]


def test_input_is_the_wrappers_history_planes():
    for g in GAMES:
        enc = encode_game(g, plies_all(g))
        b = chess.Board()
        for t, u in enumerate(g["moves"].split()):
            assert np.array_equal(enc["x"][t], history_planes(b).astype(np.uint8))
            assert enc["legal"][t].sum() == b.legal_moves.count()
            assert enc["legal"][t, enc["played"][t]]
            assert enc["pieces"][t] == len(b.piece_map())
            assert enc["white_to_move"][t] == b.turn
            b.push_uci(u)


def test_label_is_the_result_for_the_mover():
    for g in GAMES:
        enc = encode_game(g, plies_all(g))
        white = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}[g["result"]]
        assert (enc["label"][enc["white_to_move"]] == white).all()
        assert (enc["label"][~enc["white_to_move"]] == 2 - white).all()
        assert (enc["mover_elo"][0], enc["oppo_elo"][0]) == (g["white_elo"], g["black_elo"])
        assert (enc["mover_elo"][1], enc["oppo_elo"][1]) == (g["black_elo"], g["white_elo"])


def test_late_is_after_a_clock_under_30_seconds():
    for g in GAMES:
        enc = encode_game(g, plies_all(g))
        for t in range(len(enc["ply"])):
            assert enc["late"][t] == (t > 0 and min(g["clocks"][:t]) < 30)


def test_a_subset_of_plies_gives_the_same_rows():
    g = GAMES[0]
    full = encode_game(g, plies_all(g))
    some = plies_train(g)
    enc = encode_game(g, some)
    for row, (t, stratum) in enumerate(some):
        assert enc["ply"][row] == t and enc["stratum"][row] == stratum
        assert np.array_equal(enc["x"][row], full["x"][t]) and np.array_equal(enc["legal"][row], full["legal"][t])
        assert enc["late"][row] == full["late"][t] and enc["label"][row] == full["label"][t]


def test_training_draw():
    for g in GAMES:
        n = len(g["moves"].split())
        draw = plies_train(g)
        plies = [t for t, _ in draw]
        assert len(set(plies)) == len(plies) and all(0 <= t < n for t in plies)
        assert all(t >= 60 for t, s in draw if s == 1)
        assert sum(s == 0 for _, s in draw) == 2 and len(draw) == (4 if n >= 64 else len(draw))


def test_eval_draw_matches_run_eval():
    import sys
    from finetune import TREE_EVALS
    sys.path.insert(0, str(TREE_EVALS))
    from run_eval import sampled_plies
    for g in GAMES:
        assert [t for t, _ in plies_eval(g)] == sampled_plies(g, 5)


def test_split_is_by_game_and_stable():
    assert is_val("abc") == is_val("abc")
    share = np.mean([is_val(str(i)) for i in range(20000)])
    assert 0.08 < share < 0.12
