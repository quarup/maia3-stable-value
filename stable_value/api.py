"""The interface: `StableValue`, a value for a chess board state that does not zig-zag from move to move.

    from stable_value import StableValue

    sv = StableValue("maia3-79m", eps=0.01)              # Stable Value at about 75 inferences per board state
    v = sv.value(board, white_elo=1920, black_elo=1939)  # board carries its move stack
    v.win, v.draw, v.loss, v.white                       # White's win/draw/loss, and White's chance (win + draw/2)
    values = sv.game(pgn_game)                           # every board state of a game

Three settings choose what is computed:

    smoothed=True,  eps=<size>   Stable Value: the tree with the smoothed prediction at every node
    smoothed=False, eps=<size>   Tree Value: the tree with Maia-3's own value head at every node
    smoothed=True,  eps=None     the smoothed prediction alone: one inference per board state
    smoothed=False, eps=None     Maia-3's value head as released

`eps` sets the size of the tree: a move is followed while the probability of the line leading to it is at least
eps. Model evaluations ("inferences") per board state, about:

    eps     0.5   0.2   0.1   0.05   0.02   0.01   None
    evals     2     4     8     15     38     75      1

Evaluations are kept for the current game and reused: the trees of consecutive board states overlap, which saves
about a third of them when a game is followed move by move. The cache is cleared between games: by `game()`, by
`reset()`, and by `value()` whenever a board state does not belong to the game it saw last (a different start,
different ratings, or a move history that neither extends nor precedes the last one).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Iterable

import chess
import chess.pgn

from .engine import Maia
from .smoothing import SmoothedMaia, load_head
from .tree import MAX_DEPTH, TreeValue

EVALS = {0.5: 2, 0.2: 4, 0.1: 8, 0.05: 15, 0.02: 38, 0.01: 75}     # eps -> about how many inferences


@dataclass(frozen=True)
class Value:
    """The value of one board state, for White: win, draw and loss probabilities, summing to 1."""
    win: float
    draw: float
    loss: float
    nodes: int = 1           # board states in its tree (1 without a tree)

    @property
    def white(self) -> float:
        """White's chance: win + half of the draws, from 0 to 1."""
        return self.win + 0.5 * self.draw

    @property
    def black(self) -> float:
        """Black's chance: 1 - white."""
        return self.loss + 0.5 * self.draw

    @property
    def wdl(self) -> tuple[float, float, float]:
        return (self.win, self.draw, self.loss)


class StableValue:
    """A Maia-3 model with a value that does not zig-zag; see the module docstring.

    model       "maia3-5m" or "maia3-79m" (with smoothed=False, any Maia-3 model the `maia3` package knows)
    eps         the size of the tree (see the table above); None for no tree, one inference per board state
    smoothed    True for the smoothed prediction at the nodes (Stable Value), False for Maia-3's value head
    device      a torch device: "cpu", "cuda", "mps"
    batch       board states per model call
    The weights are downloaded from Hugging Face on first use."""

    def __init__(self, model: str = "maia3-79m", eps: float | None = 0.01, smoothed: bool = True,
                 device: str = "cpu", batch: int = 128, *, max_depth: int = MAX_DEPTH, evaluator=None):
        if eps is not None and not 0 < eps <= 1:
            raise ValueError(f"eps must be in (0, 1] or None, not {eps}")
        head = load_head(model) if smoothed else None          # refused before the model is loaded
        self.model, self.eps, self.smoothed = model, eps, smoothed
        # `evaluator` stands in for the model (a hand-made one in the tests); it is wrapped like the model
        self.maia = evaluator if evaluator is not None else Maia(model, device=device, batch=batch)
        self.evaluator = SmoothedMaia(self.maia, head) if smoothed else self.maia
        self.tree = TreeValue(self.evaluator, eps=math.inf if eps is None else eps, max_depth=max_depth)
        self._last: tuple | None = None                        # (start, moves, white, black) of the last board state

    @property
    def evals(self) -> int:
        """Model evaluations made so far, over every call."""
        return self.maia.evals

    def reset(self) -> None:
        """Forget the evaluations kept for the current game."""
        self.tree.cache.clear()
        if isinstance(self.evaluator, SmoothedMaia):
            self.evaluator.reset()
        self._last = None

    def value(self, board: chess.Board, white_elo: int, black_elo: int) -> Value:
        """The value of `board` for players of these ratings. The board should carry its move stack: the model
        reads the last 8 board states, and the smoothed prediction the one before."""
        now = (board.root().fen(), tuple(board.move_stack), int(white_elo), int(black_elo))
        if self._last is not None and not _same_game(self._last, now):
            self.reset()
        self._last = now
        return _value(self.tree.value(board, white_elo, black_elo))

    def game(self, game: chess.pgn.Game | chess.Board | str | Iterable, white_elo: int | None = None,
             black_elo: int | None = None) -> list[Value]:
        """The value of every board state of a game, from the start to after its last move.

        `game` is a `chess.pgn.Game` or PGN text (ratings default to its WhiteElo and BlackElo), a `chess.Board`
        whose move stack is the game, or a list of moves (UCI strings or `chess.Move`) from the standard start.
        All board states go through the model together, level by level of their trees."""
        board = _start_and_moves(game)
        if white_elo is None or black_elo is None:
            if not isinstance(game, (chess.pgn.Game, str)):
                raise ValueError("give white_elo and black_elo")
            headers = (game if isinstance(game, chess.pgn.Game) else chess.pgn.read_game(io.StringIO(game))).headers
            white_elo = int(headers["WhiteElo"]) if white_elo is None else white_elo
            black_elo = int(headers["BlackElo"]) if black_elo is None else black_elo
        moves = list(board.move_stack)
        b = board.root()
        boards = [b.copy()]
        for m in moves:
            b.push(m)
            boards.append(b.copy())
        self.reset()
        self._last = (board.root().fen(), tuple(moves), int(white_elo), int(black_elo))
        return [_value(e) for e in self.tree.value_many([(x, white_elo, black_elo) for x in boards])]


def _value(e) -> Value:
    return Value(*(float(x) for x in e.wdl), nodes=e.nodes)


def _same_game(a: tuple, b: tuple) -> bool:
    """Whether two board states (start, moves, white, black) are of one game: one's moves begin the other's."""
    if a[0] != b[0] or a[2:] != b[2:]:
        return False
    n = min(len(a[1]), len(b[1]))
    return a[1][:n] == b[1][:n]


def _start_and_moves(game) -> chess.Board:
    """A board whose root is the game's start and whose move stack is the game."""
    if isinstance(game, str):
        game = chess.pgn.read_game(io.StringIO(game))
        if game is None:
            raise ValueError("no game in the PGN text")
    if isinstance(game, chess.pgn.Game):
        b = game.board()
        for m in game.mainline_moves():
            b.push(m)
        return b
    if isinstance(game, chess.Board):
        return game.copy()
    b = chess.Board()
    for m in game:
        b.push(m if isinstance(m, chess.Move) else chess.Move.from_uci(m))
    return b
