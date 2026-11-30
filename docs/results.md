# Results

What the trained arms showed, with the conclusions drawn from them. [findings.md](findings.md) covers what was measured before any training; the full tables are generated into [results/](../results/) by the scripts and are not repeated here.

All numbers are for the 5M model, tested on October 2026 games. Only weights used for the value are trained, and the policy is bit-identical to the released one in every arm (checked on each checkpoint), except the `all-*` arms.

## Summary of the 5M experiments

- **The zig-zag is not fixed by any value that reads the position alone at one model evaluation.** Training the value head on game results removes the lean but leaves most of the zig-zag. Training it towards the tree is steadier, but stops about a third of the way to the tree. Reading all 64 squares, retraining the last blocks for the value, three times the labels and training every weight all stop at the same place.
- **A history head fixes it at one evaluation.** `history1-tree` (707 weights reading the released value now and one ply earlier, model untouched) makes the change over the move played as steady as the full tree's. The price is a value that depends on how the position was reached.
- **A very small tree fixes it without that price.** About 8 evaluations (`tree-8`) give the full tree's stability over the move played and three quarters of its accuracy gain. With the history head at its nodes, about 2 evaluations are enough for the stability.
- **Accuracy is bought only with evaluations, and little of it.** The trained heads move the value's typical error by about a twentieth of a point, the full tree by about half a point.
- **The policy is untouched in every arm but the all-weights ones**, where it loses about 0.1 point of top-1.

### The main arms

The seven arms that carry the conclusions, taken from the full table below, where every column is explained. The two with `history1` in their name give a value that depends on how the position was reached; the others do not.

<!-- arms-summary:start (generated from docs/arms-table.md by scripts/arms_table.py; edit the source, not this) -->
<table>
<tr><th>Arm</th><th>What is trained</th><th>Weights trained</th><th>Trained towards</th><th>Inference cost per position</th><th>Value stability: one-move step width (points; ideal 0)</th><th>Value accuracy: change in typical error from <code>released</code>, points (95% interval)</th><th>Policy accuracy: change in top-1 from <code>released</code>, points (95% interval)</th></tr>
<tr><td><code>released</code> (baseline)</td><td>nothing</td><td>0</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">15.3</td><td>0 (baseline 44.40; 44.46†)</td><td>0 (baseline 55.17%)</td></tr>
<tr><td><code>head-tree</code></td><td>the value head</td><td>66,563</td><td>tree labels</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.24)">11.2</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td>0</td></tr>
<tr><td><code>all-tree</code></td><td>every weight, policy loss kept</td><td>5,230,084</td><td>tree labels</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.28)">11.6</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.09 (−0.19 to +0.01)</td></tr>
<tr><td><code>history1-tree</code></td><td>a small head on the released values of this position and the previous one</td><td>707</td><td>tree labels</td><td>1 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">7.9</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.05)</td><td>0</td></tr>
<tr><td><code>tree-2+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.23)">5.7</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">−0.26† (−0.34 to −0.18)</td><td>0</td></tr>
<tr><td><code>tree-8</code></td><td>nothing; the tree at eps 0.1</td><td>0</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">−0.43† (−0.54 to −0.32)</td><td>0</td></tr>
<tr><td><code>tree-370</code></td><td>nothing; the tree at eps 0.002</td><td>0</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 370</td><td>not measured</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">−0.56† (−0.70 to −0.42)</td><td>0</td></tr>
</table>
<!-- arms-summary:end -->

‡ Amortised over a game followed move by move, where the previous position's released value is already in hand. For a single position on its own, add one evaluation for the position before it (eight for the `history8` arms). A position with no known previous one is handled by a flag in the head but was not measured.

Accuracy figures marked † are scored on a smaller set of positions than the rest, and `tree-370`'s stability was measured at about 75 evaluations (1.9 points); both are explained under the full table.

- **At 1 evaluation** `history1-tree` halves the one-move step (7.9 points against 15.3). `head-tree` and `all-tree` take off about a quarter, and training every weight does no better than training the head.
- **At about 2 evaluations** `tree-2+history1` is at 5.7 points and has about half of the full tree's accuracy gain.
- **At about 8 evaluations** the plain tree is at 4.3 points, with three quarters of the full tree's accuracy gain, and its value does not depend on the path.
- **Accuracy changes are small everywhere**: half a point of typical error at most, against a baseline of 44 points.

### Every arm: what it is, what it costs, how it scores

A name reads: what is trained, then what it is trained towards. `tree-<n>` is the deep value at about n model evaluations per position (`tree-370` is the full tree, eps 0.002). As a target, `-tree` means the labels of `tree-15` (eps 0.05) of the released model and `-results` how the game ended. A suffix such as `-300k` gives the training positions when they differ from the arm's usual number. `a+b` means used together, `a-on-b` means trained on top of. Training positions are September 2026 ones unless said.

<!-- arms-table:start (generated from docs/arms-table.md by scripts/arms_table.py; edit the source, not this) -->
<table>
<tr><th>Arm</th><th>What is trained</th><th>Weights trained</th><th>Trained towards</th><th>Training positions</th><th>Inference cost per position</th><th>Value depends on the path</th><th>Value stability: one-move step width (points; ideal 0)</th><th>Value accuracy: change in typical error from <code>released</code>, points (95% interval)</th><th>Policy accuracy: change in top-1 from <code>released</code>, points (95% interval)</th></tr>
<tr><td><code>released</code> (baseline)</td><td>nothing</td><td>0</td><td></td><td></td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">15.3</td><td>0 (baseline 44.40; 44.46†)</td><td>0 (baseline 55.17%)</td></tr>
<tr><td><code>offset</code></td><td>an offset by piece count on the released value</td><td>3</td><td>results</td><td>11,000 (October)</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.43)">13.4</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.02)</td><td>0</td></tr>
<tr><td><code>head-results</code></td><td>the value head</td><td>66,563</td><td>results</td><td>623,144</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.43)">13.4</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.05 to −0.01)</td><td>0</td></tr>
<tr><td><code>head-results-100k</code></td><td>the value head</td><td>66,563</td><td>results</td><td>100,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.52)">14.4</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td>0</td></tr>
<tr><td><code>head-tree</code></td><td>the value head</td><td>66,563</td><td>tree labels</td><td>100,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.24)">11.2</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td>0</td></tr>
<tr><td><code>head-tree-300k</code></td><td>the value head</td><td>66,563</td><td>tree labels</td><td>300,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.23)">11.0</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td>0</td></tr>
<tr><td><code>head-tree-20k</code></td><td>the value head</td><td>66,563</td><td>tree labels</td><td>20,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.30)">11.8</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td>0</td></tr>
<tr><td><code>head-tree370-20k</code></td><td>the value head</td><td>66,563</td><td>labels of <code>tree-370</code></td><td>20,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.30)">11.8</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td>0</td></tr>
<tr><td><code>head-mix</code></td><td>the value head</td><td>66,563</td><td>half tree labels, half results</td><td>100,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.31)">12.0</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.03)</td><td>0</td></tr>
<tr><td><code>squares-tree</code></td><td>an added path that reads all 64 squares</td><td>270,883</td><td>tree labels</td><td>100,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.33)">12.2</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td>0</td></tr>
<tr><td><code>squares-tree-on-head-tree</code></td><td>the same path, on top of <code>head-tree</code></td><td>270,883</td><td>tree labels</td><td>100,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.22)">10.9</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.03)</td><td>0</td></tr>
<tr><td><code>tower2-tree</code></td><td>a copy of the last 2 blocks, for the value only</td><td>1,482,627</td><td>tree labels</td><td>100,001</td><td>1 (model 1.25 times the size)</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.28)">11.6</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td>0</td></tr>
<tr><td><code>tower2-tree-300k</code></td><td>the same</td><td>1,482,627</td><td>tree labels</td><td>300,001</td><td>1 (model 1.25 times the size)</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.23)">11.0</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td>0</td></tr>
<tr><td><code>tower4-tree</code></td><td>a copy of the last 4 blocks</td><td>2,635,523</td><td>tree labels</td><td>100,001</td><td>1 (model 1.5 times the size)</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.29)">11.7</td><td>+0.00 (−0.02 to +0.02)</td><td>0</td></tr>
<tr><td><code>all-tree</code></td><td>every weight, policy loss kept</td><td>5,230,084</td><td>tree labels</td><td>300,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.28)">11.6</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.09 (−0.19 to +0.01)</td></tr>
<tr><td><code>all-results</code></td><td>every weight, policy loss kept</td><td>5,230,084</td><td>results</td><td>300,001</td><td>1</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.50)">14.1</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.09 (−0.19 to +0.02)</td></tr>
<tr><td><code>history1-tree</code></td><td>a small head on the released values of this position and the previous one</td><td>707</td><td>tree labels</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">7.9</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.05)</td><td>0</td></tr>
<tr><td><code>history1-results</code></td><td>the same</td><td>707</td><td>results</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.05)">9.0</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.09 to −0.06)</td><td>0</td></tr>
<tr><td><code>history8-tree</code></td><td>the same with 8 plies earlier</td><td>2,499</td><td>tree labels</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.02)">8.6</td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td>0</td></tr>
<tr><td><code>history8-results</code></td><td>the same with 8 plies earlier</td><td>2,499</td><td>results</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">10.0</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.09 to −0.06)</td><td>0</td></tr>
<tr><td><code>history8-features-tree</code></td><td>the same with 8 plies, plus the 256 features the value head reads</td><td>18,883</td><td>tree labels</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.09)">9.4</td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td>0</td></tr>
<tr><td><code>history8-features-results</code></td><td>the same with 8 plies, plus the 256 features the value head reads</td><td>18,883</td><td>results</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.33)">12.2</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.04)</td><td>0</td></tr>
<tr><td><code>history8-features-mix</code></td><td>the same with 8 plies, plus the 256 features the value head reads</td><td>18,883</td><td>half tree labels, half results</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.31)">12.0</td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td>0</td></tr>
<tr><td><code>history1-tree-on-all-tree</code></td><td>the 707-weight head, on top of <code>all-tree</code></td><td>707</td><td>tree labels</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(0, 75%, 45%, 0.03)">8.7</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.05)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.09 (−0.19 to +0.01)</td></tr>
<tr><td><code>history1-tree-on-all-results</code></td><td>the 707-weight head, on top of <code>all-results</code></td><td>707</td><td>tree labels</td><td>300,001</td><td>1 ‡</td><td>yes</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">7.9</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.10 to −0.06)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.09 (−0.19 to +0.02)</td></tr>
<tr><td><code>tree-2</code></td><td>nothing; the tree at eps 0.5</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2</td><td>no</td><td style="background-color: hsla(0, 75%, 45%, 0.05)">9.0</td><td style="background-color: hsla(130, 75%, 45%, 0.25)">−0.24† (−0.32 to −0.15)</td><td>0</td></tr>
<tr><td><code>tree-4</code></td><td>nothing; the tree at eps 0.2</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.23)">5.8</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">−0.36† (−0.46 to −0.25)</td><td>0</td></tr>
<tr><td><code>tree-8</code></td><td>nothing; the tree at eps 0.1</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">−0.43† (−0.54 to −0.32)</td><td>0</td></tr>
<tr><td><code>tree-15</code></td><td>nothing; the tree at eps 0.05</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.27)">about 15</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">3.0</td><td style="background-color: hsla(130, 75%, 45%, 0.50)">−0.48† (−0.60 to −0.35)</td><td>0</td></tr>
<tr><td><code>tree-38</code></td><td>nothing; the tree at eps 0.02</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.37)">about 38</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">2.4</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.51† (−0.64 to −0.38)</td><td>0</td></tr>
<tr><td><code>tree-75</code></td><td>nothing; the tree at eps 0.01</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.44)">about 75</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">1.9</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">−0.54† (−0.67 to −0.40)</td><td>0</td></tr>
<tr><td><code>tree-149</code></td><td>nothing; the tree at eps 0.005</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.51)">about 149</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">1.5</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">−0.55† (−0.68 to −0.41)</td><td>0</td></tr>
<tr><td><code>tree-370</code></td><td>nothing; the tree at eps 0.002</td><td>0</td><td></td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 370</td><td>no</td><td>not measured</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">−0.56† (−0.70 to −0.42)</td><td>0</td></tr>
<tr><td><code>tree-370-of-head-results</code></td><td>same as <code>head-results</code>, used at every node of the tree</td><td>66,563</td><td>results</td><td>623,144</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 370</td><td>no</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">1.9 (at about 75)</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.58† (−0.72 to −0.43)</td><td>0</td></tr>
<tr><td><code>tree-2+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.23)">5.7</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">−0.26† (−0.34 to −0.18)</td><td>0</td></tr>
<tr><td><code>tree-4+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">−0.36† (−0.46 to −0.26)</td><td>0</td></tr>
<tr><td><code>tree-8+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">3.5</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.42† (−0.53 to −0.32)</td><td>0</td></tr>
<tr><td><code>tree-15+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.27)">about 15 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.50)">2.6</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">−0.47† (−0.59 to −0.36)</td><td>0</td></tr>
<tr><td><code>tree-38+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.37)">about 38 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.55)">2.1</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">−0.50† (−0.62 to −0.37)</td><td>0</td></tr>
<tr><td><code>tree-75+history1</code></td><td>same as <code>history1-tree</code>, used at every node of the tree</td><td>707</td><td>tree labels</td><td>300,001</td><td style="background-color: hsla(0, 75%, 45%, 0.44)">about 75 ‡</td><td>at the root only</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.7</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">−0.52† (−0.65 to −0.39)</td><td>0</td></tr>
</table>
<!-- arms-table:end -->

‡ Amortised over a game followed move by move, where the previous position's released value is already in hand. For a single position on its own, add one evaluation for the position before it (eight for the `history8` arms). A position with no known previous one is handled by a flag in the head but was not measured.

### The three measures in the table

The three measures, all on October 2026 games:

- **Value stability** is the one-move step: the value after the move, averaged over the legal moves with the policy as weights, minus the value before. A consistent value gives 0 at every position; the column is the width from the 10th to the 90th percentile over 299 positions. For the `history*` arms and the trees with history, part of the width is the real news in the last move played, so they are not strictly comparable with the rest.
- **Value accuracy** is the typical error of the value against how the game ended (win 100, draw 50, loss 0): the root of the mean squared error, in points, as a change from `released` (negative is better). `released` is typically 44.40 points off, because one game's result is mostly chance: a value that is exactly right about a 60% position is still 40 or 60 points from the result. So every change is small: the full tree improves it by about half a point and the trained heads by a twentieth of a point. One-evaluation arms are scored on 160,000 positions of 20,000 games; rows marked † on the 10,000 positions of the main run, where `released` is at 44.46 and no one-evaluation arm shows a clear change. The sections below give the same thing as MSE ×1000 (197.11 and 197.70 for `released`); the intervals here are those intervals converted.
- **Policy accuracy** is how often the policy's first choice is the move played, on the same 160,000 positions, as a change from `released` in percentage points (positive is better). `released` is at 55.17%. Every arm but the `all-*` ones uses the released policy bit for bit, so its change is exactly 0; a history head on an `all-*` model has that model's policy.

### How the accuracy columns were computed

How the two accuracy columns were computed, and what to keep in mind:

- **Two samples.** One-evaluation arms are scored on 160,000 positions; the † rows on 10,000. A † figure and a plain one are not on the same footing: on the 10,000 positions `head-tree` is at 0.00 and `history1-tree` at −0.01 points, where the larger sample has them at −0.04 and −0.06.
- **Typical error is the root of the mean squared error.** The measure itself is the MSE the rest of this document reports (×1000); the table shows 100·(√(MSE of the arm) − √(MSE of `released`)).
- **The value intervals are converted, not resampled.** Each end of the MSE interval was turned into points with `released` held at its sample MSE. A fresh resampling of the typical error would differ little at two decimals, but these are not that.
- **The value's accuracy is not a hit rate.** How often the value's most likely outcome matches the result would sit closer to the policy's top-1, but it ignores how confident the value is, and `offset` has no win, draw and loss to take a most likely outcome from.
- **The policy's change is exactly 0 where the weights it uses are untouched**, which was checked on each checkpoint, so those cells have no interval. The two `all-*` intervals come from resampling games.
- **The stability column has no interval**: the one-move step width was not resampled. It rests on 299 positions.
- **Cell colours** (they show in the VS Code preview, not on GitHub). Inference cost: redder is more expensive, on a log scale. Stability: green at the smallest width in the table, white halfway, red at the largest. Accuracy: white at 0, green for better than `released` and red for worse, each scaled to the largest change in its column.

## How stability is measured

- **One-move step (the measure to lead with).** The value after the move, averaged over the legal moves with the policy as weights, minus the value before it. A consistent value gives 0 at every board state, so all of its spread is the model's. It is reported as the 10th percentile, median and 90th percentile, and the width between the outer two.
- **Change over the move played.** Its sd and the share of changes of 5 points or more mix real news (the move was better or worse than expected) with model error. The correlation of successive changes separates them on average: 0 is ideal, negative means a change tends to be undone by the next.
- **Lean and zig-zag are different things.** The lean is a bias with a fixed direction: the head over-rates whoever is to move. It causes zig-zag, but zig-zag also comes from error that differs from one board state to the next and averages to no lean. Removing the lean removed about a third of the zig-zag.

The sections from here on go through the experiments in the order they were run.

## Position-only arms at one evaluation, on every stability measure

The arms of steps 5 to 6b next to the two full trees. None comes near the tree, and nothing larger beats `head-tree`.

| Arm | Inference cost per position | One-move step, width 10th to 90th (points) | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 15.3 | 37% | 8.7 | −0.65 | |
| `offset` | 1 | 13.4 | 33% | 7.3 | −0.49 | −0.30 (−0.39 to −0.22) |
| `head-results` | 1 | 13.4 | 33% | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| `head-tree` | 1 | 11.2 | 26% | 6.5 | −0.40 | −0.36 (−0.49 to −0.22) |
| `head-tree-300k` | 1 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `squares-tree` | 1 | 12.2 | 26% | 6.5 | −0.41 | −0.43 (−0.55 to −0.30) |
| `tower2-tree` | 1 | 11.6 | 24% | 6.4 | −0.39 | −0.23 (−0.38 to −0.07) |
| `tower2-tree-300k` | 1 | 11.0 | 24% | 6.8 | −0.42 | −0.44 (−0.60 to −0.25) |
| `tower4-tree` | 1 | 11.7 | 34% | 7.0 | −0.49 | +0.01 (−0.18 to +0.19) |
| `tree-370` | about 370 | 1.9 | 0% | 4.8 | −0.09 | −4.96 (−6.15 to −3.71), main run |
| `tree-370-of-head-results` | about 370 | 1.9 | 0% | 4.8 | −0.10 | −5.11 (−6.38 to −3.80), main run |

The one-move step is on 299 board states, the two change-per-move columns on 60 whole games, and MSE on 160,000 board states of 20,000 games (10,000 board states of the main run for the tree arms). The one-move step of the tree arms is measured at about 75 evaluations.

## Step 5: training the head on game results (`head-results`)

Tables: [results/step5-head-results.md](../results/step5-head-results.md).

- **The lean is gone.** Mover bias against game results from ply 60 on falls from +4.1 to +0.4 points (nobody short of time) and to −0.4 (late). The risk in findings section 4, that a fine-tune reproduces the lean, did not happen.
- **Most of the zig-zag stays.** The correlation of successive changes goes from −0.65 to −0.45. From ply 60 on the one-move step is re-centred (median −8.5 to −1.0) but hardly narrower (17.6 to 15.2 points wide, on 1,844 board states). Before ply 60 nothing changes.
- **It is no better than three numbers.** The piece-count offset (`offset`) lands in the same place on every stability measure.
- **Accuracy is about the same**, slightly better overall. The gain is in late positions (cross-entropy −0.043 after a player was under 30 seconds). Before ply 60 it is very slightly worse (MSE ×1000 +0.17).
- **The deep value does not care which head is at its leaves.** `tree-370-of-head-results` against `tree-370`: MSE ×1000 −0.15 (−0.40 to +0.11).
- **Training without late positions gave nothing**: that variant never beat the released head on validation.
- **Training positions must come from the whole game.** A first head trained from ply 8 on was badly wrong on plies 0 to 7 (mover drop −6.6 there).

## Step 6: training the head towards the deep value (`head-tree`)

Tables: [results/step6-head-tree.md](../results/step6-head-tree.md), which starts with a cheat sheet of the variants.

- **Distillation is steadier than training on results, on the same board states.** Against the control trained on game results with the same 100,001 board states (`head-results-100k`): step width 11.2 against 14.4, steps of 5 points or more 26% against 34%, sd of the change per move 6.5 against 7.4.
- **It is not more accurate.** MSE is about equal (−0.36 against −0.25, intervals overlap) and cross-entropy is worse (−0.0016 against −0.0041). Late positions are the weak spot: after a player was under 30 seconds, `head-tree` under-rates the mover by 1.5 points.
- **Two things differ between the targets, and this experiment does not separate them.** The deep value is a soft target with little noise, where a game result is one draw of a noisy outcome; and it carries what the tree saw by looking ahead.
- **The head cannot fit the tree.** Its mean distance from the small tree's value falls from 4.7 to 3.7 points and stops, on training positions (3.6) as on held-out ones. This is not overfitting and not a shortage of data.
- **Tree size does not matter.** On the same 20,001 board states, targets from the full tree (366 evaluations) and from the small tree (15 evaluations) give the same step width (11.8) and the same accuracy.
- **Label count barely matters.** Five times as many labels moves the width from 11.8 to 11.2.
- **Mixing in game results gives back most of the stability gain.** With half the loss on the result the width is 12.0 and the correlation −0.46, for a cross-entropy as good as `head-results`'s (−0.0047).

Together these suggested the limit is what the head reads, not what it is trained on. Step 6b tested that and it is wrong: see below.

## Step 6b: giving the value more to read (`squares-tree`, `tower2-tree`, `tower4-tree`), and more labels

Tables: [results/step6b-squares-tower.md](../results/step6b-squares-tower.md), which starts with a cheat sheet of the variants. The tower arms were not in the plan; they were added when `squares-tree` showed nothing.

- **`squares-tree`, a path that reads all 64 squares** (270,883 new weights, added to the released head's logits, starting at zero). Trained towards the small tree it ends level with `head-tree` on every measure.
- **`tower2-tree` and `tower4-tree`, a value tower.** A copy of the last k transformer blocks and the value head, all trained, used for the value only; the policy still runs through the released blocks. This is the most a one-evaluation value can change without touching the policy: 1.5 million weights for k = 2, 2.6 million for k = 4. One forward pass costs about k/8 more.
- **Every architecture stops at the same distance from the tree.** Mean distance from the small tree's value on held-out September board states, starting at 4.72 points:

  | Arm | Weights trained | Held-out positions | Training positions |
  | --- | --- | --- | --- |
  | `head-tree` | 66,563 | 3.68 | 3.60 |
  | `squares-tree` | 270,883 | 3.78 | 3.65 |
  | `squares-tree-drop` (dropout 0.3) | 270,883 | 3.74 | 3.69 |
  | `squares-tree-on-head-tree` | 270,883 | 3.67 | 3.57 |
  | `tower2-tree` | 1,482,627 | 3.80 | 3.46 |
  | `tower4-tree` | 2,635,523 | 3.91 | 2.99 |

- **The larger arms overfit instead of improving.** The towers keep fitting their training positions (down to 2.6 points for k = 4) while the held-out distance stays at 3.8 to 3.9. `tower4-tree` is worse than `head-tree` on the October measures and brings part of the lean back (mover drop +2.4).
- **More labels do not help.** With 300,001 labels (three times as many, on one common held-out set): the head 3.73, the two-block tower 3.67. The October measures are unchanged (step width 11.0 for both).
- **The squares path on game results or a mix does not help either**: it stops after one or two epochs, further from the tree (4.2 and 4.0 points) than the plain head.
- **So the mean over squares is not the limit**, which corrects the reading at the end of step 6. About one point of the 4.7 between head and tree can be learned by anything; the remaining 3.7 was not learned by any of these from 300,000 examples.

## What the remaining gap is

- **It has no direction and grows with tactics.** With `head-tree`'s head on 30,000 labelled board states, the mean of deep minus head is about 0 in every group, and the mean distance is 2.9 points in quiet positions (58% of board states), 5.0 after a capture with material to win back, and 5.5 in check. A linear fit on those facts (check, capture, material) explains 0.0% of it. It is error specific to the position, which is what one step of looking ahead resolves.
- **A model 15 times larger has the same gap.** On the 10,000 main-run board states, mean distance in points:

  | Pair | Distance |
  | --- | --- |
  | 5M head to 5M deep value | 4.67 |
  | 79M head to 79M deep value | 4.07 |
  | 79M head to 5M deep value | 4.15 |
  | 5M deep value to 79M deep value | 2.06 |
  | 5M head to 79M head | 3.88 |

  The two trees agree with each other twice as closely as either head agrees with its own tree. The heads' differences from their trees correlate at 0.64 between the two models (0.62 before ply 60, where there is little lean, and 0.62 after). Both sizes miss the same things in the same positions.
- **Reading.** A single evaluation, at 5M or 79M weights and trained on game results, does not compute what a short look ahead computes, and a few hundred thousand tree labels on top of a frozen or partly retrained body do not teach it. This does not prove that a whole model trained towards the tree on millions of positions could not, but nothing here points that way.

## Step 6c: how small can the tree be?

Tables: [results/step6c-tree-sizes.md](../results/step6c-tree-sizes.md), from `scripts/tree_sizes.py`. Stability on whole games and accuracy come from rows already stored by `maia3-deep-value`, which hold the value at every tree size; only the one-move step was run anew. All for the released 5M model.

| Arm | Inference cost per position | One-move step, width 10th to 90th | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) | Distance to the full tree (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 15.3 | 37% | 8.7 | −0.65 | | 4.67 |
| `head-tree` | 1 | 11.2 | 26% | 6.5 | −0.40 | +0.01 (−0.46 to +0.46) | 4.20 |
| `tree-2` (eps 0.5) | about 2 | 9.0 | 21% | 6.2 | −0.30 | −2.11 (−2.85 to −1.36) | 3.73 |
| `tree-4` (eps 0.2) | about 4 | 5.8 | 11% | 5.0 | −0.09 | −3.16 (−4.05 to −2.25) | 2.69 |
| `tree-8` (eps 0.1) | about 8 | 4.3 | 4% | 4.7 | −0.04 | −3.83 (−4.77 to −2.84) | 2.06 |
| `tree-15` (eps 0.05) | about 15 | 3.0 | 1% | 4.7 | −0.05 | −4.25 (−5.28 to −3.14) | 1.56 |
| `tree-38` (eps 0.02) | about 38 | 2.4 | 0% | 4.8 | −0.07 | −4.48 (−5.61 to −3.33) | 1.04 |
| `tree-75` (eps 0.01) | about 75 | 1.9 | 0% | 4.8 | −0.08 | −4.76 (−5.89 to −3.53) | 0.71 |
| `tree-370` (eps 0.002) | about 370 | | | 4.8 | −0.09 | −4.96 (−6.15 to −3.71) | 0 |

The one-move step is on 299 board states, the change per move on 60 whole games, MSE and distance on the 10,000 board states of the main run. Evaluation counts are means; the tree is larger in sharp positions.

- **Two evaluations already beat every trained head.** The smallest tree (the board state plus, on average, one reply) is steadier than `head-tree` on every measure and clearly more accurate, where no head moved accuracy at all on this set.
- **Four to eight evaluations give the full tree's stability over the move played.** From `tree-4` on, the correlation of successive changes is within the interval of the full tree's and the sd is the same.
- **The one-move step keeps narrowing with size**: 5.8 points at 4 evaluations, 4.3 at 8, 3.0 at 15, 1.9 at 75. Steps of 5 points or more are almost gone at 8 evaluations (4%).
- **Accuracy comes mostly early.** Eight evaluations give three quarters of the full tree's gain in MSE, fifteen give 85%.
- **One step ahead with every legal move is not the way**: it costs about 30 evaluations and is no steadier than the head (correlation −0.68), because it moves the lean to the other side (mover drop −4.0). The tree's gain comes from following the likely line a few plies, not from width.
- **This is what the heads could not learn.** `head-tree` is 4.2 points from the full tree on these board states and a 2-evaluation tree 3.7; the single reply carries more than 300,000 labels taught.

## A value that sees its own recent values (not a trained arm)

The user's idea: give the value its predictions at the last few board states of the game. `scripts/history_fit.py` tests the cheapest version on the 60 whole games: a linear fit of the full tree's value on the released head's value now and at the k board states before, fitted on five sixths of the games and scored on the rest.

| Estimate | Distance to the full tree | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results |
| --- | --- | --- | --- | --- | --- |
| `released` | 4.71 | 8.7 | −0.65 | 44% | 179.6 |
| Head, with an offset for the side to move | 4.40 | 7.1 | −0.50 | 37% | 179.6 |
| Head now and at the 1 board state before | 4.05 | 4.4 | −0.04 | 18% | 179.2 |
| Head now and at the 8 before | 4.04 | 4.5 | −0.06 | 19% | 179.2 |
| `tree-8` | 2.01 | 4.7 | −0.04 | 14% | 174.8 |
| `tree-370` | 0 | 4.8 | −0.09 | 14% | 173.3 |

- **One previous value is enough, and it removes the zig-zag over the move played.** The fit is about 0.7 of the value now plus 0.3 of the value one ply ago; values further back get no weight. The lean flips sign each ply, so the two cancel.
- **It does not make the value more accurate.** MSE against results is unchanged, and the distance to the tree falls only as far as the trained heads got (4.0). It hides the error from one ply to the next; it does not remove it.
- **The cost is that the value is no longer a function of the position.** The same position gets a different value depending on the move before, and real news (a blunder) shows only 70% at once. Its one-move step, 8.6 points wide on the 299 board states, is not comparable with the other rows: part of it is the news in the last move.
- **Reading.** As a display filter at one evaluation it is the cheapest fix found. As a way to make distillation work it is unlikely to help: the history carries the lean's sign, not what the tree sees by looking ahead. A network given the history was not trained; the linear fit is a floor for it, not a ceiling.

## The linear history fit applied to trees of each size

The user's framing on 29 November 2026: report the inference cost per position (model evaluations) next to every result, so whoever uses the model can pick (a) the deep value, (b) one evaluation with the value's history, or (c) both. On the 60 whole games, with the history fit of the section above applied to each estimate:

| Option | Inference cost per position | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results | Depends on the path |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 8.7 | −0.65 | 44% | 179.6 | no |
| (b) Head with its value one ply before | 1 | 4.4 | −0.04 | 18% | 179.2 | yes |
| (a) `tree-2` | about 2 | 6.2 | −0.30 | 25% | 177.0 | no |
| (c) The same with history | about 2 | 4.7 | −0.02 | 18% | 177.2 | yes |
| (a) `tree-4` | about 4 | 5.0 | −0.09 | 17% | 175.5 | no |
| (c) The same with history | about 4 | 4.8 | −0.06 | 16% | 175.6 | yes |
| (a) `tree-8` | about 8 | 4.7 | −0.04 | 14% | 174.8 | no |
| (c) The same with history | about 8 | 4.8 | −0.07 | 15% | 174.9 | yes |
| (a) `tree-370` | about 370 | 4.8 | −0.09 | 14% | 173.3 | no |

- **History is worth having at 1 and 2 evaluations and adds nothing from 4 on**, where the tree is already steady.
- **Accuracy is bought only with evaluations.** History never changes MSE.
- The history rows are a linear fit on the October games themselves (cross-validated by game), not a trained model. Step 7 trains it properly.

## Step 7a: a trained history head (the `history*` arms), body frozen

Tables: [results/step7-history.md](../results/step7-history.md). Code: `finetune/history.py`, `scripts/train_history.py`.

The model is run once per board state. Its ordinary head gives the base value; a small history head corrects it from the base values at the board states before in the same game. It never reads its own corrected output, so errors cannot feed on themselves, and a caller only keeps the base outputs of the last plies. Trained on the 300,001 labelled September board states, tested on October. The policy is untouched.

| Arm | Reads | Trained towards | Weights trained | One-move step width | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | | | | 15.3 | 37% | 8.7 | −0.65 | |
| `head-tree-300k` | | tree | 66,563 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `history1-tree` | values, 1 ply back | tree | 707 | 7.9 | 14% | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| `history8-tree` | values, 8 plies back | tree | 2,499 | 8.6 | 15% | 5.0 | −0.10 | −0.61 (−0.74 to −0.48) |
| `history8-features-tree` | values, 8 plies, and the 256 features | tree | 18,883 | 9.4 | 18% | 5.2 | −0.19 | −0.60 (−0.74 to −0.45) |
| `history1-results` | values, 1 ply back | results | 707 | 9.0 | 18% | 5.2 | −0.19 | −0.68 (−0.79 to −0.57) |
| `history8-results` | values, 8 plies back | results | 2,499 | 10.0 | 21% | 5.9 | −0.21 | −0.70 (−0.83 to −0.57) |
| `history8-features-results` | values, 8 plies, features | results | 18,883 | 12.2 | 30% | 7.2 | −0.43 | −0.48 (−0.64 to −0.33) |
| `tree-370` (about 370 evaluations) | | | 0 | 1.9 | 0% | 4.8 | −0.09 | −4.96, main run |

All history arms cost one model evaluation per position. Their one-move step is not strictly comparable with the other rows: part of it is the real news in the last move played.

- **It holds out of sample.** The linear test was fitted on the test games; this is trained on September and tested on October. With one ply of history and 707 weights the change over the move played is as steady as the full tree's (sd 4.9 against 4.8, correlation −0.08 against −0.09).
- **The smallest head is the best.** More plies of history and the position's features each make it less steady; the features let it overfit what the history is there to cancel.
- **The tree is the better target here too.** On the same inputs, training towards the tree gives −0.08 where results give −0.19. Results give the better cross-entropy, mostly in late positions (−0.041 against −0.012).
- **Accuracy improves slightly but really**: MSE ×1000 −0.6 against the released head, about twice the gain of any position-only head, and a thirtieth of the 8-evaluation tree's gain on its own set.
- **It does not bring the value closer to the tree than the other heads**: 3.6 to 3.7 points on held-out board states, the same floor. It is steadier because consecutive errors cancel, not because each value is better.

## Step 7b: all weights trained (`all-tree`, `all-results`), and history on top

Tables: [results/step7-all-weights.md](../results/step7-all-weights.md). Code: `scripts/train_all.py`, `scripts/run_all_weights.sh`.

Every weight of the 5M model trains on the 300,001 labelled September board states: cross-entropy on the move played plus, with weight 1, the value loss (towards the tree in `all-tree`, towards the result in `all-results`). Learning rate 1e-5 for the body and 1e-4 for the value head, 4 passes. The value still reads the position only.

| Arm | Inference cost per position | What is trained | Trained towards | One-move step width | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | | | 15.3 | 8.7 | −0.65 | |
| `head-tree-300k` | 1 | value head | tree | 11.0 | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `all-tree` | 1 | all weights | tree | 11.6 | 6.4 | −0.40 | −0.44 (−0.59 to −0.30) |
| `head-results` | 1 | value head | results | 13.4 | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| `all-results` | 1 | all weights | results | 14.1 | 7.8 | −0.46 | −0.38 (−0.55 to −0.20) |
| `history1-tree` | 1 | history head on the released model | tree | 7.9 | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| `history1-tree-on-all-tree` | 1 | history head on `all-tree` | tree | 8.7 | 5.1 | −0.18 | −0.56 (−0.70 to −0.40) |
| `history1-tree-on-all-results` | 1 | history head on `all-results` | tree | 7.9 | 5.2 | −0.08 | −0.70 (−0.88 to −0.51) |
| `tree-370` | about 370 | | | 1.9 | 4.8 | −0.09 | −4.96, main run |

- **Training the body buys nothing over training the head.** `all-tree` equals `head-tree-300k` and `all-results` equals `head-results` on every measure, within the intervals. On held-out September board states `all-tree` ends 3.72 points from the tree, where the head alone ended 3.73. The frozen body was not the limit.
- **The policy gets very slightly worse, from overfitting.** On 160,000 October board states top-1 goes from 55.17% to 55.09% (`all-tree`; change −0.09, 95% interval −0.19 to +0.01) and 55.08% (`all-results`), and the negative log-likelihood from 1.3728 to 1.3767 (+0.0039, +0.0030 to +0.0048) and 1.3764. The loss is before ply 60; late positions are unchanged. On the board states it trained on, top-1 rose from 56.64% to 57.86% while on held-out September ones it fell from 56.82% to 56.66%: 5 million weights memorising 300,001 positions. The move played is a free label, so a rerun could put the policy loss on millions of positions.
- **The value did not overfit, and still did not move further.** For `all-tree` the distance to the tree is 3.62 points on training positions and 3.72 held-out (from 4.66 and 4.71).
- **A history head on a whole-trained model is no better than on the released one.** The best combination (history towards the tree on `all-results`) matches `history1-tree` for stability and is slightly more accurate, mostly late on (cross-entropy −0.024 after a player was under 30 seconds, against −0.012), at the cost of a changed policy.
- **This was 4 passes over 300,001 board states**, not a long run: more data or a higher learning rate were not tried. But the value moved as far as the head alone moves it and no further, which is the same pattern as the tower arms.

## Step 7c: the deep value with the history head inside (`tree-<n>+history1`, option c)

The tree of the released model, with the corrected value of the history head `history1-tree` at every node in place of the released head's. A node's earlier ply is its parent, so the correction costs no model evaluation; the root's earlier ply is the board state before it in the game. Same trees, same evaluation counts. Table: [results/step7c-tree-history.md](../results/step7c-tree-history.md) (`scripts/run_tree_history.sh`, `scripts/tree_history.py`).

| Arm | Inference cost per position | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | One-move step width | MSE ×1000 against the released head |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 8.7 | −0.65 | 44% | 15.3 | |
| `history1-tree` | 1 | 4.9 | −0.08 | 18% | 7.9 | −0.13 (−0.60 to +0.32) |
| `tree-2` | about 2 | 6.2 | −0.30 | 25% | 9.0 | −2.11 |
| `tree-2+history1` | about 2 | 4.8 | −0.00 | 14% | 5.7 | −2.27 |
| `tree-4` | about 4 | 5.0 | −0.09 | 17% | 5.8 | −3.16 |
| `tree-4+history1` | about 4 | 4.5 | +0.01 | 13% | 4.3 | −3.17 |
| `tree-8` | about 8 | 4.7 | −0.04 | 14% | 4.3 | −3.83 |
| `tree-8+history1` | about 8 | 4.5 | +0.01 | 13% | 3.5 | −3.76 |
| `tree-15` | about 15 | 4.7 | −0.05 | 14% | 3.0 | −4.25 |
| `tree-15+history1` | about 15 | 4.6 | −0.02 | 13% | 2.6 | −4.19 |
| `tree-75` | about 75 | 4.8 | −0.08 | 15% | 1.9 | −4.76 |
| `tree-75+history1` | about 75 | 4.8 | −0.07 | 14% | 1.7 | −4.64 |

Stability is on 60 whole games, the one-move step on 299 board states, accuracy on the 10,000 board states of the main run.

- **The history head makes a tree of about 2 evaluations as steady over the move played as the full tree** (sd 4.8, correlation 0.00, 14% of changes of 5 points or more, against 4.8, −0.09 and 14% at about 370 evaluations). Without it, that takes about 8 evaluations.
- **It adds no accuracy at any size.** The accuracy comes from the tree's size alone: −2.3 at 2 evaluations, −3.2 at 4, −3.8 at 8, with or without the history head. Every difference between the two is far inside the intervals.
- **From about 15 evaluations on the two are the same** on every measure. The tree has already averaged the head's alternating error away, so there is nothing left for the history to cancel.
- **The one-move step is narrower with the history head at every size** (5.7 against 9.0 at 2 evaluations, 3.5 against 4.3 at 8), but those rows are not strictly comparable: with history the step includes part of the real news of the last move.
- **On this smaller sample the history head alone shows no accuracy gain** (−0.13, interval through zero), against −0.57 on the 160,000 board states of step 7a. The two agree within the interval; read it as "no worse than the released head", not as a gain.
- **The value depends on the path only at the root.** Inside the tree every node has its parent. A position given cold has no earlier ply at the root; that case was not measured.

## What is next

The main arms are being repeated on the 79M model (step 8 of [plan.md](plan.md)): `released`, `tree-370`, `tree-8`, `history1-tree`, `tree-2+history1`, `head-tree` and `all-tree`. Not planned: a longer all-weights run, which is the least promising. Still open: how the history head behaves on a position given cold, with no game before it.

## Side results

- **Policy drift at scale: none.** Top-1 from ply 8 is 55.17% on both June 2024 and October 2026 (20,000 games each, intervals about ±0.25). Only the late slice is lower in 2026 (57.5% against 58.6%).
- **Baselines against findings.md: no material disagreement.** On the same 200-game samples the 5M mover drop and policy numbers reproduce, except one figure at +9.7 against +9.8. The 5M tree averages about 350 to 370 evaluations per board state, depending on the sample (the plan said about 390), and the deep value runs at about 1,000 evaluations a second on an idle machine (the plan assumed 1,450).
- **The fitted piece-count offset** (`offset`), added to the logit of the mover's value, with x = (32 − pieces) / 10: −0.0029 + 0.0057·x − 0.0625·x². At a level position it shifts the value by −2.2 points at 20 pieces and −8.6 at 8.
- **The lean by piece count** (released head, mover bias against results, 160,000 board states): +0.4 points at 29 to 32 pieces, +1.9 at 17 to 22, +5.4 at 6 to 10, then back to +2.3 at 2 to 5. The quadratic offset cannot bend back, so it overcorrects below 6 pieces (−3.6), which is 1% of board states.
- **The deep value's −2.4 in late positions (findings section 3) is mostly the sample.** On those 887 board states every arm reads about 1.6 points lower than on 13,995 late board states of the large set. `tree-370-of-head-results`, whose leaves have no lean, gives the same figure as `tree-370`, so it is not the head's lean leaking through the tree.

## Caveats

- **`offset`'s accuracy on the main run is mostly in-sample**: the offset is fitted on the October sample outside the 200 whole games. Its 20,000-game figure is out of sample.
- **The deep value's one-move step is small partly by construction.** Its value is already an average over its moves' subtrees. 1.9 points is what a tree reaches, not a bar a one-evaluation head should be expected to meet.
- **The one-move step from ply 60 on rests on 48 board states** in the five-arm table.
- **The deep-value labels come from the released model's tree**, so a head trained on them inherits whatever that tree gets wrong; the tree's own errors against game results were not studied here.
- **Step 6b's arms were tuned little**: one learning rate each for the towers, early stopping on one held-out tenth. The agreement of six arms on one floor is the evidence, not any one of them.
- **Why the lean exists is still unknown.** Training removes it, which does not explain it.

## Earlier names

The numbered names used until 30 November 2026: 1 `released`, 1b `offset`, 2 `tree-370`, 3a `head-results`, 3b `head-tree`, 3c `squares-tree`, 3d `tower*`, 4 `tree-370-of-head-results`, 5 `all-*`, 6 `history*` (6s-deep-k1 is `history1-tree`).
