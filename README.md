# maia3-stable-value

An experiment: can fine-tuning the [Maia-3](https://github.com/CSSLab/maia3) value head remove the move-to-move zig-zag that [maia3-deep-value](https://github.com/quarup/maia3-deep-value) removes with a tree of lookahead?

Status: the experiment has run on the 5M model and is being repeated on the 79M model. The conclusions are in [docs/results.md](docs/results.md), which starts with a table of the arms and their names.

| Document | What is in it |
| --- | --- |
| [docs/findings.md](docs/findings.md) | What was measured before starting, with the numbers |
| [docs/results.md](docs/results.md) | The arms, what each showed, and the choice by inference cost |
| [docs/plan.md](docs/plan.md) | The arms to compare, the steps, the checks, and the compute needed |
| [docs/architecture.md](docs/architecture.md) | The Maia-3 architecture by model size: shared body, heads, legal moves |
| [CLAUDE.md](CLAUDE.md) | Orientation for a coding session picking this up |
| [analysis/](analysis/) | The scripts behind the findings |

Maia-3 is the work of the CSSLab at the University of Toronto (*Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026). The `maia3` package is AGPL-3.
