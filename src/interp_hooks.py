"""Forward-hook based activation logger for later interpretability analysis.

We attach hooks to a small fixed set of layers (selected to span the depth)
and record the *post-MLP* activation tensor at the final non-pad position of
the sequence. We aggregate two summaries per layer:

  - mean absolute activation per neuron (L1 magnitude)
  - top-K most active neurons per probe input

For training we keep this very lightweight (only periodically). For eval we
run the model over a fixed probe set so the activations across base and tuned
checkpoints are directly comparable.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import torch
from torch import nn


def _select_layers(model: nn.Module, n: int = 6) -> list[tuple[str, nn.Module]]:
    """Pick `n` evenly spaced transformer block MLP outputs (down_proj)."""
    blocks = None
    for attr in ("model.layers", "model.model.layers", "transformer.h"):
        try:
            cur = model
            for p in attr.split("."):
                cur = getattr(cur, p)
            blocks = cur
            break
        except AttributeError:
            continue
    if blocks is None:
        raise RuntimeError("Could not locate transformer blocks on model")

    L = len(blocks)
    idxs = [int(round(i * (L - 1) / (n - 1))) for i in range(n)]
    out = []
    for i in idxs:
        block = blocks[i]
        # Qwen2 layout: block.mlp.down_proj
        target = None
        for name in ("mlp.down_proj", "feed_forward.down_proj", "mlp.c_proj"):
            cur = block
            ok = True
            for p in name.split("."):
                if hasattr(cur, p):
                    cur = getattr(cur, p)
                else:
                    ok = False
                    break
            if ok:
                target = (f"layer{i}.{name}", cur)
                break
        if target is None:
            raise RuntimeError(f"could not find MLP output projection in block {i}")
        out.append(target)
    return out


class ActivationProbe:
    def __init__(self, model: nn.Module, n_layers: int = 6):
        self.model = model
        self.layers = _select_layers(model, n_layers)
        self._handles: list = []
        self._buffers: dict[str, list[torch.Tensor]] = {}

    def _hook(self, name: str):
        buf = self._buffers.setdefault(name, [])

        def fn(_module, _inp, output):
            # output shape: (batch, seq, hidden) — keep last token of each sample
            if isinstance(output, tuple):
                output = output[0]
            with torch.no_grad():
                last = output[:, -1, :].detach().to("cpu", dtype=torch.float32)
                buf.append(last)

        return fn

    @contextmanager
    def recording(self):
        self._buffers.clear()
        try:
            for name, mod in self.layers:
                self._handles.append(mod.register_forward_hook(self._hook(name)))
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    def summary(self) -> dict:
        out = {}
        for name in self._buffers:
            stacked = torch.cat(self._buffers[name], dim=0)  # (N, hidden)
            mean_abs = stacked.abs().mean(dim=0)  # (hidden,)
            top_vals, top_idx = mean_abs.topk(min(32, mean_abs.numel()))
            out[name] = {
                "n_probes": int(stacked.shape[0]),
                "hidden": int(stacked.shape[1]),
                "mean_abs_overall": float(stacked.abs().mean()),
                "max_abs_overall": float(stacked.abs().max()),
                "top_neurons": [
                    {"idx": int(i), "mean_abs": float(v)}
                    for v, i in zip(top_vals.tolist(), top_idx.tolist())
                ],
                "per_neuron_mean_abs": mean_abs.tolist(),  # full vector for diff later
            }
        return out


def dump_summary(summary: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))


def diff_summaries(base: dict, tuned: dict, out_path: Path, top_k: int = 64) -> dict:
    """Compare per-neuron magnitudes between base and tuned models."""
    diff: dict = {}
    for name in base:
        if name not in tuned:
            continue
        b = torch.tensor(base[name]["per_neuron_mean_abs"])
        t = torch.tensor(tuned[name]["per_neuron_mean_abs"])
        delta = t - b
        rel = delta / (b + 1e-6)
        top_up_v, top_up_i = delta.topk(top_k)
        top_dn_v, top_dn_i = (-delta).topk(top_k)
        diff[name] = {
            "l1_shift": float(delta.abs().mean()),
            "max_pos_shift": float(delta.max()),
            "max_neg_shift": float(delta.min()),
            "top_neurons_strengthened": [
                {"idx": int(i), "delta": float(v), "rel": float(rel[i])}
                for v, i in zip(top_up_v.tolist(), top_up_i.tolist())
            ],
            "top_neurons_weakened": [
                {"idx": int(i), "delta": -float(v), "rel": float(rel[i])}
                for v, i in zip(top_dn_v.tolist(), top_dn_i.tolist())
            ],
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(diff, indent=2))
    return diff


def run_probes(
    model: nn.Module,
    tokenizer,
    probes: Iterable[str],
    device: str,
    max_new: int = 0,
) -> dict:
    """Run a fixed list of probe prompts through the model with hooks attached."""
    model.eval()
    probe = ActivationProbe(model)
    with probe.recording():
        with torch.no_grad():
            for text in probes:
                ids = tokenizer(text, return_tensors="pt").to(device)
                model(**ids)
    return probe.summary()
