"""Diff base vs tuned activation summaries; produce a human-readable report."""

from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ACT = ROOT / "activations"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def main():
    base = json.loads((ACT / "base_activations.json").read_text())
    tuned = json.loads((ACT / "tuned_activations.json").read_text())

    report = {"layers": []}
    md_lines = ["# Interpretability snapshot", ""]
    md_lines.append("Activations captured at the post-MLP `down_proj` output of "
                   "6 evenly-spaced transformer blocks, on a fixed 6-prompt "
                   "probe set (math, planning, factual, translation). Below: "
                   "for each layer, the per-neuron mean-|activation| shift "
                   "(tuned − base), and the indices of the most-strengthened "
                   "and most-weakened neurons.")
    md_lines.append("")

    for name in base:
        if name not in tuned:
            continue
        b = torch.tensor(base[name]["per_neuron_mean_abs"])
        t = torch.tensor(tuned[name]["per_neuron_mean_abs"])
        delta = t - b
        rel = delta / (b.abs() + 1e-6)

        l1 = float(delta.abs().mean())
        cos = float(
            torch.nn.functional.cosine_similarity(b.unsqueeze(0), t.unsqueeze(0))[0]
        )
        n_changed = int((delta.abs() > 0.05 * b.abs().mean()).sum())

        top_up_v, top_up_i = delta.topk(8)
        top_dn_v, top_dn_i = (-delta).topk(8)

        layer_summary = {
            "layer": name,
            "hidden": int(b.numel()),
            "l1_shift": l1,
            "cosine_base_tuned": cos,
            "n_neurons_meaningfully_changed": n_changed,
            "top_strengthened": [
                {"idx": int(i), "delta": float(v), "rel": float(rel[int(i)])}
                for v, i in zip(top_up_v.tolist(), top_up_i.tolist())
            ],
            "top_weakened": [
                {"idx": int(i), "delta": -float(v), "rel": float(rel[int(i)])}
                for v, i in zip(top_dn_v.tolist(), top_dn_i.tolist())
            ],
        }
        report["layers"].append(layer_summary)

        md_lines.append(f"## {name}")
        md_lines.append(f"- hidden dim: {layer_summary['hidden']}")
        md_lines.append(f"- mean |Δactivation| per neuron: {l1:.4f}")
        md_lines.append(f"- cosine(base, tuned) over neuron-magnitudes: {cos:.4f}")
        md_lines.append(f"- neurons changed > 5% of layer-mean magnitude: {n_changed}")
        up_str = ", ".join(
            f"#{x['idx']} (+{x['delta']:.3f}, rel {x['rel']:+.2f})"
            for x in layer_summary["top_strengthened"][:5]
        )
        dn_str = ", ".join(
            f"#{x['idx']} ({x['delta']:.3f}, rel {x['rel']:+.2f})"
            for x in layer_summary["top_weakened"][:5]
        )
        md_lines.append(f"- top strengthened neurons: {up_str}")
        md_lines.append(f"- top weakened neurons: {dn_str}")
        md_lines.append("")

    (RESULTS / "interp_summary.json").write_text(json.dumps(report, indent=2))
    (RESULTS / "interp_summary.md").write_text("\n".join(md_lines))
    print(f"[interp] -> {RESULTS/'interp_summary.json'}")
    print(f"[interp] -> {RESULTS/'interp_summary.md'}")


if __name__ == "__main__":
    main()
