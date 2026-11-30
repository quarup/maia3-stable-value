# Maia-3 architecture, by model size

Read from the released code (`maia3/models.py`, `maia3/model_registry.py`, `maia3/dataset.py`, `maia3/uci.py` at commit `1e13597`). Parameter counts are computed from the layer definitions; the totals and the value-head counts match the loaded 5M and 79M checkpoints exactly.

## The shape in one picture

```mermaid
flowchart TD
    A["Board: last 8 positions, flipped to the mover's side<br/>64 squares x 96 piece planes"] --> C
    B["Two ratings (mover, opponent)<br/>each a 128-number embedding"] --> C
    C["Token projection: one linear layer, 352 to d<br/>gives 64 square vectors of width d"] --> D
    D["8 transformer blocks + final norm<br/>(shared body, 97% of the weights)"] --> E["64 square vectors"]
    E --> P["Policy head<br/>2 linear maps, no hidden layer"]
    E --> M["Mean over the 64 squares, then a norm"]
    M --> V["Value head<br/>linear, ReLU, linear to 3"]
    M --> T["Think-time head<br/>linear, ReLU, linear to 1"]
    P --> PO["4,352 move scores"]
    V --> VO["loss, draw, win"]
```

Everything up to the 64 square vectors is shared by all heads. The heads are thin: together they are about 5% of the weights.

## Sizes

All sizes have 8 transformer blocks, 8 positions of history, an MLP twice the model width, GELU, RMSNorm inside the blocks, and no dropout. They differ in width.

| | 3M (ablation) | 5M | 23M | 79M |
| --- | --- | --- | --- | --- |
| Width `d` (`dim_vit`) | 192 | 256 | 512 | 1024 |
| Attention heads | 6 | 8 | 16 | 32 |
| Head hidden width (`head_hid_dim`) | 192 | 256 | 512 | 1024 |
| Total parameters | 3,152,964 | 5,230,084 | 22,936,580 | 78,899,716 |

Parameters by component:

| Component | Shared or per head | 3M | 5M | 23M | 79M |
| --- | --- | --- | --- | --- | --- |
| Rating embeddings | shared | 256 | 256 | 256 | 256 |
| Token projection | shared | 67,776 | 90,368 | 180,736 | 361,472 |
| Attention-bias table | shared | 262,144 | 262,144 | 524,288 | 524,288 |
| 8 transformer blocks | shared | 2,672,640 | 4,611,584 | 21,175,552 | 73,805,056 |
| Final norms | shared | 768 | 1,024 | 2,048 | 4,096 |
| **Policy head** | policy only | 74,496 | 132,096 | 526,336 | 2,101,248 |
| **Value head** | value only | 37,635 | 66,563 | 264,195 | 1,052,675 |
| Think-time head | think time only | 37,249 | 66,049 | 263,169 | 1,050,625 |
| Value head, share of the model | | 1.2% | 1.3% | 1.2% | 1.3% |

## Shared components

**Input, no learned tokenizer.** The "tokens" are the 64 squares. Each square carries 12 one-hot piece planes (6 piece types, 2 colours) for each of the last 8 positions: 96 numbers. The board is mirrored when Black is to move, so the model always sees the mover playing up the board. There are no planes for castling rights, en passant or the clock.

**Ratings.** There are two learned 128-number vectors, "low" and "high". A rating becomes a blend of the two, weighted by rating / 5000. The mover's blend and the opponent's blend are appended to every square, so each square has 96 + 128 + 128 = 352 numbers.

**Token projection.** One linear layer from 352 to the model width `d`.

**Transformer blocks, 8 of them.** Each block is self-attention over the 64 squares followed by an MLP (`d` to `2d` to `d`), each with a residual connection and a norm after it. One block has 576,448 parameters in the 5M model and 9,225,632 in the 79M.

**Position information comes through the attention.** The released models have no position embedding added to the squares. Each block instead computes, from the current square vectors, a 64 × 64 bias for each attention head and adds it to the attention scores. The bias is built from a table shared by all blocks (the "attention-bias table" above) and a small generator network inside each block. The paper calls this GAB.

**Final norms.** A LayerNorm after the last block, and a second LayerNorm applied after averaging the squares (used by the value and think-time heads only).

## Per-head components

**Policy head: no hidden layer.** Two linear maps without bias turn each square vector into a "from" vector and a "to" vector. The score of moving from square i to square j is the dot product of i's "from" vector and j's "to" vector, scaled. That gives 64 × 64 = 4,096 scores. Promotions add 256 more: for each of the 64 seventh-rank to eighth-rank pairs, the base score plus a bias for queen, rook, bishop or knight, read from the target square. Total 4,352 move scores.

**Value head: two layers.** The 64 square vectors are averaged into one, normed, then linear (`d` to `d`), ReLU, linear (`d` to 3). The three outputs are loss, draw, win for the mover.

**Think-time head: two layers.** Same input as the value head, ending in one number. This repo does not use it.

So no transformer block belongs to one head. The policy reads all 64 square vectors; the value reads only their average.

## What "one model" and "head only" mean for the experiment

- **Head-only fine-tuning** trains the two linear layers of the value head (66,563 weights in 5M) and freezes everything else. The saved file is a complete checkpoint: the released weights with those two layers replaced. One forward pass still gives both policy and value, and the policy is bit-for-bit the released one.
- **Its limit:** the head can only re-read the averaged vector the shared body already produces. If stability needs information the body does not put there, head-only training cannot find it.
- **Whole-model fine-tuning** (the `all-*` arms in the plan) also updates the shared body. Then the policy changes too, because it reads the same body, so both losses must be trained together and the policy measured.
- **The post-average norm** is shared by the value and think-time heads. Leave it frozen in head-only training, or accept that the think-time output changes.

## Legal moves

**The model does not know which moves are legal.** It scores all 4,352 slots for every position, including moves no piece could make.

**Legality is applied outside the model, by a chess library.** `python-chess` generates the legal moves. The UCI engine in `maia3/uci.py` then sets every illegal slot's score to minus infinity before the softmax, so illegal moves get probability zero and the legal ones share the whole probability. `deep_value/engine.py` does the same thing by taking the softmax over the legal slots only.

**The model could not do this exactly on its own.** Its input has no castling rights and no en passant flag, and history reaches back only 8 positions. Whether a king moved 20 moves ago is not visible to it.

**Whether training used the mask is not known.** The released code is inference only.

**Is this easy to put inside a model?** The mask itself is trivial to include: pass it as an extra input and add it to the scores. Computing legality with network layers is the hard and pointless part. Move generation is exact, cheap rule code, and a learned version would be nearly right at best. Masking outside the network is the standard design (AlphaZero and Leela Chess Zero do the same).

How much probability the unmasked policy puts on illegal moves has not been measured here.
