"""Loading and saving: a fine-tuned checkpoint is the released state dict with the value head's layers replaced."""

from __future__ import annotations

import types
from pathlib import Path

import torch

from deep_value import Maia

from .squares import PREFIX as SQUARES, install as install_squares
from .tower import PREFIX as TOWER, install as install_tower

HISTORY = "value_history."          # finetune/history.py; not imported here, it needs chess and data

HEAD_KEYS = ("fc_value_hid.weight", "fc_value_hid.bias", "fc_value.weight", "fc_value.bias")


def released_path(model: str) -> str:
    from maia3 import model_registry
    spec = model_registry.resolve_model_spec(model)
    try:
        return model_registry.resolve_checkpoint_path(spec, local_files_only=True)
    except Exception:
        return model_registry.resolve_checkpoint_path(spec)


def released_state(model: str) -> dict:
    """The released file as it is on disk: a flat state dict (with upstream's older "smolgen" key names)."""
    return torch.load(released_path(model), map_location="cpu", weights_only=True)


def save_checkpoint(model: str, head: dict | None, path, squares: dict | None = None, tower: dict | None = None,
                    history: dict | None = None, base=None) -> Path:
    """Write one full checkpoint: every released tensor, with the four value-head tensors taken from `head` (if
    given), and the tensors of a squares path (finetune/squares.py, the `squares-*` arms) added under "value_squares."."""
    state = released_state(model) if base is None else torch.load(base, map_location="cpu", weights_only=True)
    for k, v in (history or {}).items():                     # a history head (finetune/history.py), on top of `base`
        state[HISTORY + k] = v.detach().to("cpu").clone()
    if head is not None:
        assert set(head) == set(HEAD_KEYS), sorted(head)
        for k in HEAD_KEYS:
            assert state[k].shape == head[k].shape, k
            state[k] = head[k].detach().to("cpu", state[k].dtype).clone()
    for k, v in (squares or {}).items():
        state[SQUARES + k] = v.detach().to("cpu", torch.float32).clone()
    for k, v in (tower or {}).items():                       # a value tower (finetune/tower.py, the `tower*` arms)
        state[TOWER + k] = v.detach().to("cpu").clone()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def load_maia(model: str = "maia3-5m", device: str = "cpu", checkpoint=None, batch: int = 128, corrected: bool = False) -> Maia:
    """The `Maia` wrapper of maia3-deep-value, on the released weights or on a checkpoint saved here.
    `corrected=True` on a checkpoint with a history head returns an evaluator whose value is the corrected one
    (finetune.history.HistoryMaia), for trees; otherwise the head is left to the caller in `maia.history_state`."""
    maia = Maia(model, device=device, batch=batch)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        state = {k.replace("smolgen", "gab"): v for k, v in state.items()}      # as maia3.uci.load_model
        squares = {k[len(SQUARES):]: state.pop(k) for k in list(state) if k.startswith(SQUARES)}
        tower = {k[len(TOWER):]: state.pop(k) for k in list(state) if k.startswith(TOWER)}
        history = {k[len(HISTORY):]: state.pop(k).cpu() for k in list(state) if k.startswith(HISTORY)}
        maia.model.load_state_dict(state, strict=True)
        maia.history_state = history or None                 # applied by the caller along a game, not in the forward pass
        if squares:
            install_squares(maia.model, squares)
        if tower:
            install_tower(maia.model, tower)
        maia.model.eval()
        maia.name = f"{maia.name}+{Path(checkpoint).stem}"
        if corrected and maia.history_state:
            from .history import HistoryMaia
            return HistoryMaia(maia, maia.history_state)
    return maia


def head_module(state: dict) -> torch.nn.Module:
    """The value head alone, reading cached `last_ln` features: linear, ReLU, linear to (loss, draw, win)."""
    hid, out = state["fc_value_hid.weight"], state["fc_value.weight"]
    m = torch.nn.Sequential(torch.nn.Linear(hid.shape[1], hid.shape[0]), torch.nn.ReLU(),
                            torch.nn.Linear(out.shape[1], out.shape[0]))
    m[0].weight.data.copy_(hid); m[0].bias.data.copy_(state["fc_value_hid.bias"])
    m[2].weight.data.copy_(out); m[2].bias.data.copy_(state["fc_value.bias"])
    return m


def head_state(m: torch.nn.Module) -> dict:
    return {"fc_value_hid.weight": m[0].weight.data, "fc_value_hid.bias": m[0].bias.data,
            "fc_value.weight": m[2].weight.data, "fc_value.bias": m[2].bias.data}


__all__ = ["HEAD_KEYS", "released_state", "save_checkpoint", "load_maia", "head_module", "head_state", "types"]
