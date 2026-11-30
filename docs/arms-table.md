<!-- The source of the arm table in results.md. Edit here, then run: python scripts/arms_table.py -->

| Arm | What is trained | Weights trained | Trained towards | Training positions | Inference cost per position | Value depends on the path | Value stability: one-move step width (points; ideal 0) | Value accuracy: change in typical error from `released`, points (95% interval) | Policy accuracy: change in top-1 from `released`, points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `released` (baseline) | nothing | 0 |  |  | 1 | no | 15.3 | 0 (baseline 44.40; 44.46†) | 0 (baseline 55.17%) |
| `offset` | an offset by piece count on the released value | 3 | results | 11,000 (October) | 1 | no | 13.4 | −0.03 (−0.04 to −0.02) | 0 |
| `head-results` | the value head | 66,563 | results | 623,144 | 1 | no | 13.4 | −0.03 (−0.05 to −0.01) | 0 |
| `head-results-100k` | the value head | 66,563 | results | 100,001 | 1 | no | 14.4 | −0.03 (−0.04 to −0.01) | 0 |
| `head-tree` | the value head | 66,563 | tree labels | 100,001 | 1 | no | 11.2 | −0.04 (−0.06 to −0.02) | 0 |
| `head-tree-300k` | the value head | 66,563 | tree labels | 300,001 | 1 | no | 11.0 | −0.04 (−0.05 to −0.02) | 0 |
| `head-tree-20k` | the value head | 66,563 | tree labels | 20,001 | 1 | no | 11.8 | −0.04 (−0.05 to −0.02) | 0 |
| `head-tree370-20k` | the value head | 66,563 | labels of `tree-370` | 20,001 | 1 | no | 11.8 | −0.03 (−0.04 to −0.01) | 0 |
| `head-mix` | the value head | 66,563 | half tree labels, half results | 100,001 | 1 | no | 12.0 | −0.04 (−0.05 to −0.03) | 0 |
| `squares-tree` | an added path that reads all 64 squares | 270,883 | tree labels | 100,001 | 1 | no | 12.2 | −0.05 (−0.06 to −0.03) | 0 |
| `squares-tree-on-head-tree` | the same path, on top of `head-tree` | 270,883 | tree labels | 100,001 | 1 | no | 10.9 | −0.04 (−0.06 to −0.03) | 0 |
| `tower2-tree` | a copy of the last 2 blocks, for the value only | 1,482,627 | tree labels | 100,001 | 1 (model 1.25 times the size) | no | 11.6 | −0.03 (−0.04 to −0.01) | 0 |
| `tower2-tree-300k` | the same | 1,482,627 | tree labels | 300,001 | 1 (model 1.25 times the size) | no | 11.0 | −0.05 (−0.07 to −0.03) | 0 |
| `tower4-tree` | a copy of the last 4 blocks | 2,635,523 | tree labels | 100,001 | 1 (model 1.5 times the size) | no | 11.7 | +0.00 (−0.02 to +0.02) | 0 |
| `all-tree` | every weight, policy loss kept | 5,230,084 | tree labels | 300,001 | 1 | no | 11.6 | −0.05 (−0.07 to −0.03) | −0.09 (−0.19 to +0.01) |
| `all-results` | every weight, policy loss kept | 5,230,084 | results | 300,001 | 1 | no | 14.1 | −0.04 (−0.06 to −0.02) | −0.09 (−0.19 to +0.02) |
| `history1-tree` | a small head on the released values of this position and the previous one | 707 | tree labels | 300,001 | 1 ‡ | yes | 7.9 | −0.06 (−0.08 to −0.05) | 0 |
| `history1-results` | the same | 707 | results | 300,001 | 1 ‡ | yes | 9.0 | −0.08 (−0.09 to −0.06) | 0 |
| `history8-tree` | the same with 8 plies earlier | 2,499 | tree labels | 300,001 | 1 ‡ | yes | 8.6 | −0.07 (−0.08 to −0.05) | 0 |
| `history8-results` | the same with 8 plies earlier | 2,499 | results | 300,001 | 1 ‡ | yes | 10.0 | −0.08 (−0.09 to −0.06) | 0 |
| `history8-features-tree` | the same with 8 plies, plus the 256 features the value head reads | 18,883 | tree labels | 300,001 | 1 ‡ | yes | 9.4 | −0.07 (−0.08 to −0.05) | 0 |
| `history8-features-results` | the same with 8 plies, plus the 256 features the value head reads | 18,883 | results | 300,001 | 1 ‡ | yes | 12.2 | −0.05 (−0.07 to −0.04) | 0 |
| `history8-features-mix` | the same with 8 plies, plus the 256 features the value head reads | 18,883 | half tree labels, half results | 300,001 | 1 ‡ | yes | 12.0 | −0.07 (−0.08 to −0.05) | 0 |
| `history1-tree-on-all-tree` | the 707-weight head, on top of `all-tree` | 707 | tree labels | 300,001 | 1 ‡ | yes | 8.7 | −0.06 (−0.08 to −0.05) | −0.09 (−0.19 to +0.01) |
| `history1-tree-on-all-results` | the 707-weight head, on top of `all-results` | 707 | tree labels | 300,001 | 1 ‡ | yes | 7.9 | −0.08 (−0.10 to −0.06) | −0.09 (−0.19 to +0.02) |
| `tree-2` | nothing; the tree at eps 0.5 | 0 |  |  | about 2 | no | 9.0 | −0.24† (−0.32 to −0.15) | 0 |
| `tree-4` | nothing; the tree at eps 0.2 | 0 |  |  | about 4 | no | 5.8 | −0.36† (−0.46 to −0.25) | 0 |
| `tree-8` | nothing; the tree at eps 0.1 | 0 |  |  | about 8 | no | 4.3 | −0.43† (−0.54 to −0.32) | 0 |
| `tree-15` | nothing; the tree at eps 0.05 | 0 |  |  | about 15 | no | 3.0 | −0.48† (−0.60 to −0.35) | 0 |
| `tree-38` | nothing; the tree at eps 0.02 | 0 |  |  | about 38 | no | 2.4 | −0.51† (−0.64 to −0.38) | 0 |
| `tree-75` | nothing; the tree at eps 0.01 | 0 |  |  | about 75 | no | 1.9 | −0.54† (−0.67 to −0.40) | 0 |
| `tree-149` | nothing; the tree at eps 0.005 | 0 |  |  | about 149 | no | 1.5 | −0.55† (−0.68 to −0.41) | 0 |
| `tree-370` | nothing; the tree at eps 0.002 | 0 |  |  | about 370 | no | not measured | −0.56† (−0.70 to −0.42) | 0 |
| `tree-370-of-head-results` | same as `head-results`, used at every node of the tree | 66,563 | results | 623,144 | about 370 | no | 1.9 (at about 75) | −0.58† (−0.72 to −0.43) | 0 |
| `tree-2+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 2 ‡ | at the root only | 5.7 | −0.26† (−0.34 to −0.18) | 0 |
| `tree-4+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 4 ‡ | at the root only | 4.3 | −0.36† (−0.46 to −0.26) | 0 |
| `tree-8+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 8 ‡ | at the root only | 3.5 | −0.42† (−0.53 to −0.32) | 0 |
| `tree-15+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 15 ‡ | at the root only | 2.6 | −0.47† (−0.59 to −0.36) | 0 |
| `tree-38+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 38 ‡ | at the root only | 2.1 | −0.50† (−0.62 to −0.37) | 0 |
| `tree-75+history1` | same as `history1-tree`, used at every node of the tree | 707 | tree labels | 300,001 | about 75 ‡ | at the root only | 1.7 | −0.52† (−0.65 to −0.39) | 0 |
