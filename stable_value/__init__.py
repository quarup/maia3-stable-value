"""Stable Value: a value for Maia-3 that does not zig-zag from move to move.

    from stable_value import StableValue
    sv = StableValue("maia3-79m", eps=0.01)
    sv.value(board, 1500, 1480).white          # White's chance, win + half of the draws

See stable_value/api.py for the settings, and the README of github.com/quarup/maia3-stable-value for the results.
"""

from .api import EVALS, StableValue, Value
from .engine import Eval, Maia
from .smoothing import SmoothedMaia, load_head
from .tree import EPS, MAX_DEPTH, Estimate, TreeValue, scalar, terminal_wdl

__all__ = ["StableValue", "Value", "EVALS", "TreeValue", "Estimate", "Maia", "Eval", "SmoothedMaia", "load_head",
           "scalar", "terminal_wdl", "EPS", "MAX_DEPTH"]
