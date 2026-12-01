# maia3-stable-value

An experiment: can fine-tuning the [Maia-3](https://github.com/CSSLab/maia3) value head remove the move-to-move zig-zag that [maia3-deep-value](https://github.com/quarup/maia3-deep-value) removes with a tree of lookahead?

Status: finished. Every arm was run on the 5M model and the main arms on the 79M model, with the same result on both. The conclusions are in [docs/results.md](docs/results.md), which starts with the two models side by side and a table of the arms.

| Document | What is in it |
| --- | --- |
| [docs/findings.md](docs/findings.md) | What was measured before starting, with the numbers |
| [docs/results.md](docs/results.md) | The arms, what each showed, and the choice by inference cost |
| [docs/architecture.md](docs/architecture.md) | The Maia-3 architecture by model size: shared body, heads, legal moves |
| [CLAUDE.md](CLAUDE.md) | Orientation for a coding session picking this up |
| [analysis/](analysis/) | One-off scripts behind the findings and behind single sections of the results |

Maia-3 is the work of the CSSLab at the University of Toronto (*Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026). The `maia3` package is AGPL-3.
