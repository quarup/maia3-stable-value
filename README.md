# maia3-fine-tune

An experiment: can fine-tuning the [Maia-3](https://github.com/CSSLab/maia3) value head remove the move-to-move zig-zag that [maia3-deep-value](https://github.com/quarup/maia3-deep-value) removes with a tree of lookahead?

Status: nothing is trained yet. The repo holds the evidence that motivates the experiment and the plan for it.

| Document | What is in it |
| --- | --- |
| [docs/findings.md](docs/findings.md) | What was measured before starting, with the numbers |
| [docs/plan.md](docs/plan.md) | The arms to compare, the steps, the checks, and the compute needed |
| [docs/architecture.md](docs/architecture.md) | The Maia-3 architecture by model size: shared body, heads, legal moves |
| [CLAUDE.md](CLAUDE.md) | Orientation for a coding session picking this up |
| [analysis/](analysis/) | The scripts behind the findings |

Maia-3 is the work of the CSSLab at the University of Toronto (*Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026). The `maia3` package is AGPL-3.
