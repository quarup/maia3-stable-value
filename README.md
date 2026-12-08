# maia3-stable-value

By [Quarup Barreirinhas](https://www.linkedin.com/in/quarup/) ([GitHub](https://github.com/quarup))

A stable value for [Maia-3](https://github.com/CSSLab/maia3): an estimate of each board state's outcome that does not unexpectedly jump from move to move.

Maia-3 ([Chessformer, ICLR 2026](https://arxiv.org/abs/2605.19091)) has two output heads: a **policy head** that predicts the move a human of a given rating plays, and a **value head** that predicts the game outcome (win, draw, loss). This repo computes the value in a more stable way.

## The problem

The estimate of Maia-3's value head unexpectedly jumps from one move to the next, for two reasons:

* **A lean towards the player to move.** The value head tends to rate the player to move too high, so along a game the value drops when a player moves and climbs back when the opponent moves, whatever the moves are.
* **Human play is largely unpredictable.** Probably no model can call the result of a single game with high accuracy, so each board state's estimate carries its own error. But an uncertain estimate can still be consistent: a board state's value should match the average value after the moves likely to follow.

The problem shows up when the win/draw/loss chances are tracked through a game. For example, a player makes a neutral move and Maia-3 shows a 20-point drop in their winning chances, misleading them into thinking they made a bad move.

## Example

Here is a stretch of a real game: [lichess.org/klZArXVF#63](https://lichess.org/klZArXVF#63). The game is level throughout the stretch: Stockfish 18 at depth 24 rates every one of the eleven board states between −0.36 and +0.44 pawns (the grey diamonds, on the right axis).

![One stretch of a game, move by move: Maia-3's value jumps at every move, Stable Value does not](docs/example.png)

Maia-3's prediction (79M, at the players' ratings) in blue is White's chance as a percentage (win + half of draws). It says White is ahead whenever White is to move and behind whenever Black is, by up to 24 points from one move to the next, in a stretch that stays level.

Stable Value in orange, the solution from this repository (79M, about 75 inferences per board state), stays within 2 points of 50% through the whole stretch.

This example shows the problem at its most severe. The [results](#results) below are averaged over many games.

## The solution

**Stable Value** predicts much more stable values by combining information from the **previous move** with **likely future moves**:

* **[Smoothed predictions](#smoothed-predictions)**: a tiny 707-parameter network on top of Maia-3 that reads Maia-3's value for the board state and for the one before it, **from the past**.
* **[Tree Value](#tree-value)**: this algorithm traverses the game tree by following the policy head for both players through the likely moves **in the future**. It then estimates the board value by taking a weighted average of the smoothed predictions at the leaf nodes of the traversal.
  * One parameter sets the size of the tree, from about 2 to about 75 inferences per board state: a larger tree is steadier and more accurate, a smaller one is faster. When you follow a game move by move, the inferences made for earlier moves are reused, which saves about a third of them.

This beats **[many other variants](#additional-variants-explored)**, including fine-tuning the whole model and more complex smoothing functions.

## Results

At about 75 inferences per board state, Stable Value improves **value stability** by roughly **10×**, as measured by the [one-move step width](#metric-definitions), while improving **value accuracy** by **0.4 to 0.5 points**.

### 79M model

| Name | Value stability: one-move step width | Value stability: std-dev | Value accuracy error % | Value accuracy error diff (95% CI) |
| --- | --- | --- | --- | --- |
| Maia-3 79M (baseline) | 16.1 | 8.0 | 44.15 | baseline |
| Stable Value @ 4 inferences | 4.5 | **4.8** | 43.84 | −0.31 (−0.40 to −0.22) |
| Stable Value @ 75 inferences | **1.5** | **4.8** | **43.75** | **−0.40 (−0.52 to −0.29)** |

### 5M model

| Name | Value stability: one-move step width | Value stability: std-dev | Value accuracy error % | Value accuracy error diff (95% CI) |
| --- | --- | --- | --- | --- |
| Maia-3 5M (baseline) | 15.3 | 8.7 | 44.46 | baseline |
| Stable Value @ 4 inferences | 4.3 | **4.5** | 44.10 | −0.36 (−0.46 to −0.26) |
| Stable Value @ 75 inferences | **1.7** | 4.8 | **43.93** | **−0.53 (−0.65 to −0.39)** |

Note that **Stable Value 5M @ 4 inferences** is cheaper than **Maia-3 79M** (about two thirds of its time on a laptop CPU), far more value-stable, and about as value-accurate. However, (1) Maia-3 79M still has higher policy accuracy than every variant of 5M (56.60% against 55.17% top-1), and (2) Stable Value needs CPU work for the tree traversal.

### Metric definitions

| Metric | Definition |
| -- | -- |
| Value stability: one-move step width | The 90th minus 10th percentile, over 300 board states, of (b) − (a), where (a) is the value of the board state and (b) is the average of the values after each legal move, weighted by the policy. A perfectly consistent value would always give (a) = (b) and reach zero. Lower is better. |
| Value stability: std-dev | The standard deviation of the change in value over each move played, on 60 whole games. Lower is better, but it can never reach zero, because real games do change in value from move to move. |
| Value accuracy error % | The typical error of White's chance against how the game ended (win 100, draw 50, loss 0): the root of the mean squared error, on 10,000 board states. Lower is better. It stays large for every method because a single game's result is mostly chance. |
| Value accuracy error diff (95% CI) | The change from the Maia-3 baseline on the same board states; the 95% confidence interval comes from resampling whole games. |

Dataset: Lichess games from October 2026, which none of the training used.

### Diagram

![Value stability and value accuracy versus inference cost, 5M and 79M](docs/cost-vs-step.png)

## Detailed solution

### Tree Value

This is a condensed summary; see [docs/tree-value.md](docs/tree-value.md) for the full explanation and analysis.

![The tree behind one tree value](docs/img/tree.svg)

#### Value computation

The picture is a real game from the evaluation set. Black (rated 1365) is about to take a bishop with the queen, the move almost every player at that rating plays. It loses: White castles, and whichever rook then checks on the g-file wins the queen or mates. White won the game.

Every box in the picture shows what the value head says about that board state on its own. The tree value uses the exact outcome where a game ends (black boxes) and the value head only for the moves that are not followed (dashed boxes), then averages back up to the root.

All three estimates are built from the same two model outputs. For a board state $s$, write $v(s)$ for the value head's output and $\pi(a \mid s)$ for the policy head's probability of move $a$. Values below are for White, as one number (win + draw / 2).

**Value head (zero-hop).** One model evaluation, the "value head" number in the root box:

```math
V_0(s) = v(s) = 0.65
```

**One move ahead (one-hop).** The value head on each board state one move later, weighted by the policy. Here one move, Qxg2, has 98% of the policy, and the value head after it says 0.80:

```math
V_1(s) = \sum_a \pi(a \mid s)\, v(s \cdot a) = 0.80
```

**Tree value.** The same average, applied again and again, but only over the moves likely enough to matter. At a board state $n$ reached with path probability $q$, the moves followed are those with $q\,\pi(a \mid n) \ge \varepsilon$; call them $F$. The rest of the policy's weight counts with the value head of $n$ itself, and a finished game has its exact outcome:

```math
D(n, q) =
\begin{cases}
\text{outcome}(n) & \text{if the game is over at } n \\[4pt]
\displaystyle\sum_{a \in F} \pi(a \mid n)\, D\big(n \cdot a,\; q\,\pi(a \mid n)\big) \;+\; \Big(1 - \sum_{a \in F} \pi(a \mid n)\Big)\, v(n) & \text{otherwise}
\end{cases}
\qquad V(s) = D(s, 1)
```

When no move is likely enough ($F$ is empty) this is just $v(n)$: the board state is a leaf.

### Smoothed predictions

We learned a smoothing function from Maia-3's value for the current board state and for the one before it.

![Smoothed prediction: Maia-3's value now, corrected by a 707-weight network that also reads Maia-3's value one move earlier](docs/img/smoothed.svg)

We also tried other smoothing variants, such as reading more previous moves or also reading the 256 features that Maia-3's value head reads. This simpler one beat or tied all of them (see below).

## Additional variants explored

* The [results](docs/results.md) page has the full analysis, including 79M and other metrics.
* The [tree value](docs/tree-value.md) page has further analysis specific to the tree traversal algorithm (on 79M).

Here is a snippet of the results for the **5M model**.

| Variant | Value stability: one-move step width | Result summary |
| -- | -- | -- |
| Maia-3 5M (baseline) | 15.3 | |
| **One inference, reading the board state alone** | | |
| Piece-count offset (3 numbers added to the value, fitted to game results) | 13.4 | Reduces the average lean towards the player to move (+1.4 to +0.3 points against game results); the jumps stay. |
| Value head retrained towards game results | 13.4 | Reduces the average lean (+1.4 to +0.6 points), nearly all of it after move 30; the jumps stay. |
| Value head retrained towards tree values | 11.2 | Better, but stops far short of the tree. |
| Same, with 3× the training positions (300k) | 11.0 | More labels do not help. |
| Added value path reading all 64 squares | 10.9 to 12.2 | More to read does not help. |
| Copy of the last 2 or 4 transformer blocks, for the value only | 11.0 to 11.7 | More capacity does not help, at 1.25× to 1.5× the model size. |
| Every weight fine-tuned towards tree values ("distilled model") | 11.6 | Same as retraining the head alone; policy top-1 drops 0.09 points. |
| Same, with the value loss weighted 0.1 as in the Maia-3 paper | 12.0 | The loss weight makes no difference. |
| Every weight fine-tuned towards game results | 14.1 | Same as retraining the head alone. |
| **One inference, also reading earlier values** | | |
| Smoothed predictions (Maia-3's value now and one move earlier, 707 weights) | 7.9 | The best at one inference; the value depends on the move that led to the position. |
| Same, trained towards game results instead of tree values | 9.0 | Tree values are the better target. |
| Same, reading 8 moves back | 8.6 | More history does not help. |
| Same, 8 moves back plus the 256 features the value head reads | 9.4 | Worse than without the features. |
| Smoothed predictions on the distilled model | 8.7 | Fine-tuning the model first adds nothing. |
| **Trees (several inferences)** | | |
| Tree Value @ 4 inferences | 5.8 | |
| Stable Value @ 4 inferences | 4.3 | Smoothing at the nodes is worth about a doubling of the tree up to 8 inferences. |
| Tree Value @ 75 inferences | 1.9 | |
| Stable Value @ 75 inferences | 1.7 | From about 15 inferences on, the two trees are about the same. |
| Tree with the head retrained towards results at every node | 1.9 | Same as the plain tree: retraining the head at the nodes does not matter once the tree averages. |
| Stable Value on the distilled model @ 4 / 75 inferences | 4.0 / 1.7 | Same as Stable Value on the released model. |

## Usage guidance

| Solution | When to use |
| -- | -- |
| Stable Value 79M @ 75 inferences | When you want the highest stability and accuracy for both value and policy predictions. |
| Stable Value 79M or 5M @ 4 inferences | When processing many games. |
| Smoothed predictions alone (1 inference) | When you can afford only one inference per board state: about half the step width of Maia-3, with no extra model evaluation. |
| Distilled model towards tree values | When you want to keep exactly the architecture of the original Maia-3 models; it is steadier than Maia-3, but much less so than the options above. |

### How to use it

```
pip install https://github.com/quarup/maia3-stable-value/releases/download/v0.1.0/maia3_stable_value-0.1.0-py3-none-any.whl
```

```python
import chess.pgn
from stable_value import StableValue

sv = StableValue("maia3-79m", eps=0.01)            # Stable Value @ about 75 inferences per board state
for v in sv.game(chess.pgn.read_game(open("game.pgn"))):
    print(f"{v.white:.1%}  (win {v.win:.2f}, draw {v.draw:.2f}, loss {v.loss:.2f})")    # White's chance at every board state
```

For one board state, `sv.value(board, white_elo=1500, black_elo=1480)`, with the board carrying its move stack. The model is `"maia3-5m"` or `"maia3-79m"`, downloaded on first use; `device="cuda"` or `"mps"` and `batch=` are plain arguments too. `smoothed=False` gives Tree Value, and `eps=None` drops the tree:

| `eps` | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | `None` |
| -- | -- | -- | -- | -- | -- | -- | -- |
| Inferences per board state, about | 2 | 4 | 8 | 15 | 38 | 75 | 1 |

`eps=None` with `smoothed=True` is the smoothed prediction alone, and with `smoothed=False` it is Maia-3's own value head. Inferences made for earlier board states of the same game are reused, which saves about a third of them when a game is followed move by move. A board state from another game clears that cache, as do `sv.game(...)` and `sv.reset()`. The command line does the same for a PGN file: `stable-value game.pgn --eps 0.01` (add `--plain` for Tree Value).

The package holds only `stable_value/` and the two smoothing heads, and depends on `maia3`, `torch` and `python-chess`. The rest of this repo (`finetune/`, `scripts/`, `evals/`) is the experiment behind the results.

## Fine print

Maia-3 is the work of the CSSLab at the University of Toronto (*Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026). The `maia3` package is AGPL-3, and so is this repo ([LICENSE](LICENSE)). The tree comes from `maia3-tree-value`, now merged here.
