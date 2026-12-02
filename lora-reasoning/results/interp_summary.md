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
