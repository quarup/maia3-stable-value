"""The interface (stable_value.api) and the smoothing head, with a hand-made evaluator in place of Maia-3."""
import chess
import chess.pgn
import io
import numpy as np
import pytest
import torch

from conftest import make_fake, noisy_wdl, peaked_policy, uniform_policy
from stable_value import EVALS, SmoothedMaia, StableValue, TreeValue, Value, load_head
from stable_value.smoothing import HistoryHead, inputs

MOVES = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6".split()


class Counting:
    """A hand-made evaluator that counts the board states it is asked for."""

    def __init__(self, policy=lambda b: uniform_policy(b, 3)):
        self.evals = 0
        self._evaluate = make_fake(policy, noisy_wdl)

    def evaluate(self, boards, self_elos, oppo_elos):
        self.evals += len(boards)
        return self._evaluate(boards, self_elos, oppo_elos)


def board_after(moves):
    b = chess.Board()
    for u in moves:
        b.push_uci(u)
    return b


def sv(eps=0.1, smoothed=True, model="maia3-5m", policy=None):
    return StableValue(model, eps=eps, smoothed=smoothed, evaluator=Counting(*(policy,) if policy else ()))


# --- Value ---------------------------------------------------------------------------------------

def test_white_is_win_plus_half_the_draws():
    v = Value(0.5, 0.2, 0.3)
    assert v.white == pytest.approx(0.6) and v.black == pytest.approx(0.4) and v.wdl == (0.5, 0.2, 0.3)


# --- what is computed ----------------------------------------------------------------------------

def test_plain_with_a_tree_is_the_tree_value():
    s = sv(eps=0.1, smoothed=False)
    ref = TreeValue(make_fake(lambda b: uniform_policy(b, 3), noisy_wdl), eps=0.1)
    b = board_after(MOVES[:3])
    v = s.value(b, 1500, 1400)
    assert v.wdl == pytest.approx(ref.value(b, 1500, 1400).wdl) and v.nodes > 1


def test_no_tree_is_one_inference_of_the_node_value():
    s = sv(eps=None, smoothed=False)
    b = board_after(MOVES[:3])
    v = s.value(b, 1500, 1400)
    e = make_fake(lambda b: uniform_policy(b, 3), noisy_wdl)([b], 1400, 1500)[0]
    assert v.nodes == 1 and s.evals == 1
    assert v.wdl == pytest.approx((e.loss, e.draw, e.win))           # Black to move: White's triple is reversed


def test_smoothed_with_a_tree_puts_the_smoothed_value_at_every_node():
    s = sv(eps=0.1, smoothed=True)
    ref = TreeValue(SmoothedMaia(Counting(), load_head("maia3-5m")), eps=0.1)
    b = board_after(MOVES[:5])
    assert s.value(b, 1500, 1400).wdl == pytest.approx(ref.value(b, 1500, 1400).wdl)
    assert s.value(b, 1500, 1400).wdl != pytest.approx(sv(eps=0.1, smoothed=False).value(b, 1500, 1400).wdl)


def test_a_finished_game_has_its_exact_outcome():
    mated = board_after("f2f3 e7e5 g2g4 d8h4".split())
    for eps in (None, 0.1):
        assert sv(eps=eps).value(mated, 1500, 1500).wdl == (0.0, 0.0, 1.0)


def test_no_head_for_other_models_and_bad_eps_are_refused_before_loading():
    with pytest.raises(ValueError, match="no smoothing head"):
        StableValue("maia3-23m", smoothed=True)
    for eps in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="eps"):
            StableValue("maia3-5m", eps=eps, smoothed=False)


def test_the_eps_table_is_documented():
    assert EVALS == {0.5: 2, 0.2: 4, 0.1: 8, 0.05: 15, 0.02: 38, 0.01: 75}


# --- the cache -----------------------------------------------------------------------------------

def test_a_game_followed_move_by_move_reuses_evaluations():
    s = sv(eps=0.05, policy=peaked_policy)
    for n in range(len(MOVES)):
        s.value(board_after(MOVES[:n]), 1500, 1500)
    fresh = 0
    for n in range(len(MOVES)):
        t = sv(eps=0.05, policy=peaked_policy)
        t.value(board_after(MOVES[:n]), 1500, 1500)
        fresh += t.evals
    assert s.evals < 0.9 * fresh                                # on real games about a third is saved


def test_the_cache_is_cleared_when_another_game_starts():
    s = sv(eps=0.1)
    s.value(board_after(MOVES[:4]), 1500, 1500)
    s.value(board_after(MOVES[:6]), 1500, 1500)                 # the same game, later: kept
    s.value(board_after(MOVES[:2]), 1500, 1500)                 # the same game, earlier: kept
    kept = len(s.tree.cache)
    assert kept > 0 and len(s.evaluator.base) > 0
    s.value(board_after(["d2d4", "d7d5"]), 1500, 1500)          # another game
    assert 0 < len(s.tree.cache) < kept
    other = len(s.tree.cache)
    s.value(board_after(["d2d4", "d7d5"]), 1500, 1600)          # other ratings: another game
    assert len(s.tree.cache) <= other
    s.reset()
    assert len(s.tree.cache) == 0 and len(s.evaluator.base) == 0


def test_values_do_not_depend_on_the_cache():
    s = sv(eps=0.05, policy=peaked_policy)
    along = [s.value(board_after(MOVES[:n]), 1500, 1450).wdl for n in range(len(MOVES) + 1)]
    cold = [sv(eps=0.05, policy=peaked_policy).value(board_after(MOVES[:n]), 1500, 1450).wdl for n in range(len(MOVES) + 1)]
    assert np.array(along) == pytest.approx(np.array(cold))


# --- whole games ---------------------------------------------------------------------------------

def test_a_game_is_every_board_state_and_matches_value():
    s = sv(eps=0.05, policy=peaked_policy)
    out = s.game(MOVES, 1500, 1450)
    assert len(out) == len(MOVES) + 1
    one = sv(eps=0.05, policy=peaked_policy)
    assert np.array([v.wdl for v in out]) == pytest.approx(np.array([one.value(board_after(MOVES[:n]), 1500, 1450).wdl
                                                                      for n in range(len(MOVES) + 1)]))


def test_a_game_can_be_given_as_pgn_a_board_or_moves():
    pgn = '[WhiteElo "1500"]\n[BlackElo "1450"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 *\n'
    wdl = lambda values: np.array([v.wdl for v in values])
    ref = wdl(sv().game(MOVES, 1500, 1450))
    assert wdl(sv().game(pgn)) == pytest.approx(ref)                         # ratings from the headers
    assert wdl(sv().game(chess.pgn.read_game(io.StringIO(pgn)))) == pytest.approx(ref)
    assert wdl(sv().game(board_after(MOVES), 1500, 1450)) == pytest.approx(ref)
    assert wdl(sv().game([chess.Move.from_uci(u) for u in MOVES], 1500, 1450)) == pytest.approx(ref)
    with pytest.raises(ValueError, match="white_elo"):
        sv().game(MOVES)


def test_a_game_starts_a_fresh_cache():
    s = sv(eps=0.1)
    s.game(MOVES, 1500, 1450)
    s.game(["d2d4", "d7d5"], 1500, 1450)
    fresh = sv(eps=0.1)
    fresh.game(["d2d4", "d7d5"], 1500, 1450)
    assert set(s.tree.cache) == set(fresh.tree.cache) and set(s.evaluator.base) == set(fresh.evaluator.base)


# --- the smoothing head --------------------------------------------------------------------------

def test_the_heads_have_707_weights():
    for model in ("maia3-5m", "maia3-79m"):
        head = load_head(model)
        assert isinstance(head, HistoryHead) and sum(p.numel() for p in head.parameters()) == 707


def test_the_head_reads_the_value_one_ply_back_from_the_mover_s_side():
    now = np.log(np.array([[0.2, 0.3, 0.5]]))
    prev = np.log(np.array([[0.6, 0.3, 0.1]]))                  # the opponent's (loss, draw, win)
    x = inputs(now, prev, np.array([True]))
    assert x[0] == pytest.approx([0.2, 0.3, 0.5, 0.1, 0.3, 0.6, 1.0], abs=1e-6)
    x = inputs(now, prev, np.array([False]))                     # none: the value now, flagged 0
    assert x[0] == pytest.approx([0.2, 0.3, 0.5, 0.2, 0.3, 0.5, 0.0], abs=1e-6)


def test_smoothed_maia_is_the_history_head_of_the_experiments():
    """The packaged port gives what finetune.history.HistoryMaia (k = 1), which made the stored results, gives."""
    from finetune.history import HistoryMaia

    state = torch.load("stable_value/heads/maia3-5m.pt", weights_only=True)
    fake = Counting(peaked_policy)
    fake.name, fake.device = "fake", "cpu"
    old, new = HistoryMaia(fake, state), SmoothedMaia(fake, load_head("maia3-5m"))
    boards = [board_after(MOVES[:n]) for n in range(len(MOVES) + 1)]
    for a, b in zip(old.evaluate(boards, 1500, 1450), new.evaluate(boards, 1500, 1450)):
        assert (a.win, a.draw, a.loss) == pytest.approx((b.win, b.draw, b.loss), abs=1e-7) and a.policy == b.policy
