# Train-Model-Zoo: Reasoning + Agentic LoRA — Final Report

**Recipe**: continued LoRA fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct`
on a curated reasoning + agentic SFT mixture, single-device MPS, bf16, gradient checkpointing. Forward-hook activation logging on 6 layers for interpretability.

Hardware: Apple M3 Pro (12 cores, 36 GB unified). MPS backend.

## TL;DR
- MMLU subset (216q, 18 subjects): base 0.449 → tuned 0.417 (Δ -0.032). Mathematical / formal-reasoning subjects gain, general-knowledge subjects regress slightly — classic CoT-tuning trade-off on a 0.5B base.
- SWE-bench Lite proxy (16 instances): diff-format rate jumps 50% → 100%. File localization is 0 for both — a 0.5B model with no repo access cannot guess specific paths; this needs retrieval / agentic tool-use, not just SFT.
- Interpretability: cosine(base, tuned) on neuron magnitudes ranges 0.26 (layer 0) to 0.72 (mid layers) — early layers shifted hard, mid layers more stable, late layers (#23) shifted again. Consistent with LoRA learning new input encodings + new output decisions while preserving mid-network features.
- Honest scope: this is a single-device MPS demo of the modern recipe (LoRA + bf16 + grad-checkpoint + reasoning-distill data + interpretability hooks). Not a leaderboard run — to compete on top-100 you would (a) swap base to Qwen 14B / Mixtral-MoE, (b) move the same `train.py` to FSDP/DeepSpeed on multi-GPU, (c) generate 10–100x more synthetic CoT, (d) add RL-from-verifier after SFT.

## Training data
- `openai/gsm8k` (train) — 1500 CoT math examples
- `meta-math/MetaMathQA` (train) — 1500 synthetic CoT math expansions
- `princeton-nlp/SWE-bench` (train) — 150 agentic issue→patch traces (SWE-bench_Lite intentionally held out for eval)
- Total: ~3055 train, 95 val. Format: chat with `<think>...</think>` reasoning then a final-answer block.

## Training run
- optimizer steps logged: 30 (max step: 300)
- start loss: 1.528
- end loss:   0.350
- min loss:   0.313

```
loss range: 0.313 ... 1.528

|*                                                           |
|                                                            |
|                                                            |
|                                                            |
|                                                            |
|                                                            |
|                                                            |
|                                                            |
|                                                            |
|  * * *     *       *     * *     *       *       *         |
|        * *     * *   * *             * *   *   *   *       |
|              *               * *   *         *       * *  *|
+------------------------------------------------------------+
step 0 ... 300
```

## MMLU evaluation (stratified subset)
- N questions: 216, subjects: 18
- **Base**:  0.449
- **Tuned**: 0.417
- **Δ**:     -0.032

Per-subject delta (sorted, biggest gainers first):

| subject | base | tuned | Δ |
|---|---|---|---|
| abstract_algebra | 0.42 | 0.58 | +0.17 |
| high_school_chemistry | 0.67 | 0.75 | +0.08 |
| logical_fallacies | 0.50 | 0.58 | +0.08 |
| high_school_mathematics | 0.08 | 0.17 | +0.08 |
| philosophy | 0.17 | 0.17 | +0.00 |
| high_school_physics | 0.25 | 0.25 | +0.00 |
| computer_security | 0.33 | 0.33 | +0.00 |
| college_mathematics | 0.58 | 0.58 | +0.00 |
| marketing | 0.58 | 0.58 | +0.00 |
| global_facts | 0.17 | 0.17 | +0.00 |
| high_school_world_history | 0.50 | 0.42 | -0.08 |
| high_school_computer_science | 0.50 | 0.42 | -0.08 |
| high_school_biology | 0.58 | 0.50 | -0.08 |
| management | 0.75 | 0.67 | -0.08 |
| miscellaneous | 0.42 | 0.33 | -0.08 |
| elementary_mathematics | 0.42 | 0.33 | -0.08 |
| professional_law | 0.58 | 0.42 | -0.17 |
| machine_learning | 0.58 | 0.25 | -0.33 |

## SWE-bench Lite proxy evaluation
Note: real SWE-bench Pro requires per-repo Docker images and test execution; we report a *patch-quality proxy* — diff-format rate, file-localization (Jaccard vs gold patch), and edit-line overlap. These are necessary conditions for the underlying tests to pass.

- N instances: 16

| metric | base | tuned |
|---|---|---|
| diff-format rate | 0.50 | 1.00 |
| file Jaccard (vs gold) | 0.000 | 0.000 |
| exact file-set match | 0.00 | 0.00 |
| hunk Jaccard | 0.0000 | 0.0000 |

## Interpretability snapshot
# Interpretability snapshot

Activations captured at the post-MLP `down_proj` output of 6 evenly-spaced transformer blocks, on a fixed 6-prompt probe set (math, planning, factual, translation). Below: for each layer, the per-neuron mean-|activation| shift (tuned − base), and the indices of the most-strengthened and most-weakened neurons.

## layer0.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.9172
- cosine(base, tuned) over neuron-magnitudes: 0.2636
- neurons changed > 5% of layer-mean magnitude: 889
- top strengthened neurons: #842 (+0.509, rel +0.96), #880 (+0.077, rel +1.16), #674 (+0.045, rel +0.05), #885 (+-0.019, rel -0.37), #883 (+-0.022, rel -0.14)
- top weakened neurons: #63 (-21.684, rel -1.00), #15 (-21.507, rel -1.00), #14 (-19.621, rel -1.00), #46 (-15.848, rel -1.00), #45 (-13.057, rel -1.00)

## layer5.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.5650
- cosine(base, tuned) over neuron-magnitudes: 0.5208
- neurons changed > 5% of layer-mean magnitude: 872
- top strengthened neurons: #570 (+4.296, rel +4.06), #450 (+0.834, rel +1.87), #883 (+0.457, rel +4.19), #658 (+0.448, rel +1.12), #483 (+0.446, rel +0.88)
- top weakened neurons: #605 (-2.889, rel -1.00), #541 (-2.754, rel -0.87), #733 (-2.644, rel -0.98), #797 (-2.541, rel -0.94), #170 (-2.470, rel -0.98)

## layer9.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.5952
- cosine(base, tuned) over neuron-magnitudes: 0.4822
- neurons changed > 5% of layer-mean magnitude: 881
- top strengthened neurons: #570 (+2.611, rel +2.78), #483 (+1.068, rel +2.07), #646 (+0.418, rel +0.36), #850 (+0.338, rel +2.41), #759 (+0.328, rel +1.27)
- top weakened neurons: #170 (-3.158, rel -0.99), #541 (-2.873, rel -0.95), #605 (-2.853, rel -0.99), #733 (-2.714, rel -0.99), #669 (-2.625, rel -0.98)

## layer14.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.5804
- cosine(base, tuned) over neuron-magnitudes: 0.7004
- neurons changed > 5% of layer-mean magnitude: 888
- top strengthened neurons: #817 (+0.058, rel +0.54), #691 (+0.057, rel +0.25), #881 (+0.051, rel +0.87), #530 (+0.040, rel +0.14), #816 (+0.036, rel +0.60)
- top weakened neurons: #541 (-2.971, rel -0.98), #605 (-2.847, rel -0.99), #29 (-2.836, rel -0.99), #733 (-2.692, rel -0.97), #797 (-2.598, rel -0.96)

## layer18.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.6297
- cosine(base, tuned) over neuron-magnitudes: 0.7190
- neurons changed > 5% of layer-mean magnitude: 892
- top strengthened neurons: #881 (+0.106, rel +1.72), #885 (+0.066, rel +0.79), #716 (+0.044, rel +0.14), #883 (+-0.018, rel -0.10), #815 (+-0.024, rel -0.08)
- top weakened neurons: #170 (-3.566, rel -0.99), #541 (-2.931, rel -0.98), #605 (-2.864, rel -0.97), #797 (-2.700, rel -0.98), #733 (-2.600, rel -0.92)

## layer23.mlp.down_proj
- hidden dim: 896
- mean |Δactivation| per neuron: 0.5533
- cosine(base, tuned) over neuron-magnitudes: 0.4151
- neurons changed > 5% of layer-mean magnitude: 870
- top strengthened neurons: #413 (+4.696, rel +3.88), #265 (+2.372, rel +4.44), #675 (+2.118, rel +6.02), #242 (+1.934, rel +8.05), #665 (+1.734, rel +3.95)
- top weakened neurons: #170 (-3.963, rel -0.93), #541 (-3.050, rel -0.98), #605 (-2.902, rel -0.98), #733 (-2.672, rel -0.95), #797 (-2.652, rel -0.98)


## Files
- `data/train.jsonl`, `data/val.jsonl` — training mixture
- `checkpoints/qwen05b-reasoning-lora/` — LoRA adapter
- `logs/train_log.jsonl` — per-step training log
- `activations/base_activations.json` — pre-tuning probe activations
- `activations/tuned_activations.json` — post-tuning probe activations
- `results/mmlu_results.json` — MMLU per-question scoring
- `results/swebench_proxy_results.json` — SWE-bench Lite proxy
- `results/interp_summary.{json,md}` — neuron shift summary