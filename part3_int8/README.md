# Part 3: INT8 Quantization of the Linear Layers

Post-training quantization of the 30 linear layers of the encoder: Q, K, V, FC1 and FC2 in each
of the six blocks. LayerNorm, softmax, GELU, the two attention products and the classifier stay
in 16-bit fixed point. The code is `ELEC415_515_ViT_Project/python/quantize_ptq.py`; its three
TODOs in this repository compute the same scales as the ones used for the runs below.

The scheme is symmetric, with zero point 0 and integers in [-127, 127]:

- weights get one scale per output channel, `s_w = max|W_row| / 127`. One scale per matrix
  (`--per_tensor_weights`) was tried for comparison;
- activations get one scale per layer, `s_x = max|x| / 127`, where `max|x|` is the largest input
  the layer sees on 8 batches of 256 training images with every head kept.

## Accuracy

All 10,000 test images, every head kept:

| model | test accuracy (%) |
|---|---|
| float | 99.46 |
| 16-bit hardware (Q4.12) | 99.46 |
| INT8 hardware, per-channel weight scales | 99.45 |
| INT8 hardware, per-tensor weight scales | 99.48 |

Per-tensor scales come out 3 images ahead of per-channel. With a model this small the difference
is within rounding noise. On every pruning mask below, INT8 stays within 0.13 points of the 16-bit
accuracy.

## Speed

Latency is `latency_single_image` and "between" is `cycles_between_results`, both in clock
cycles. Every simulation passed bit-exactly. The speed-up is the ratio of the latencies.

| mask | 16-bit acc. | latency | between | INT8 acc. | latency | between | speed-up |
|---|---|---|---|---|---|---|---|
| keep_all | 99.46 | 4311 | 719 | 99.45 | 2979 | 497 | 1.45x |
| prune2 | 99.19 | 4005 | 719 | 99.16 | 2747 | 497 | 1.46x |
| prune4 | 99.00 | 3699 | 719 | 99.02 | 2515 | 497 | 1.47x |
| prune6 | 98.01 | 3393 | 719 | 98.04 | 2283 | 497 | 1.49x |
| prune8 | 92.49 | 3087 | 719 | 92.62 | 2051 | 497 | 1.51x |
| prune12 | 75.06 | 2475 | 566 | 74.98 | 1587 | 381 | 1.56x |
| least1_per_block | 93.91 | 3393 | 566 | 93.93 | 2283 | 381 | 1.49x |
| least2_per_block | 72.45 | 2475 | 413 | 72.32 | 1587 | 265 | 1.56x |
| prune4, fine-tuned | 99.37 | 3699 | 719 | 99.34 | 2515 | 497 | 1.47x |
| least1_per_block, fine-tuned | 99.27 | 3393 | 566 | 99.28 | 2283 | 381 | 1.49x |
| least2_per_block, fine-tuned | 98.86 | 2475 | 413 | 98.78 | 1587 | 265 | 1.56x |

The INT8 numbers follow the cycle formulas of Part 1 with L = 13 instead of 50: the latency is
`195 + 116 K` for K kept heads, and the interval is `33 + 116 * (most heads kept in one block)`.
The best result is `least2_per_block` after fine-tuning: 98.78% at 1587 cycles, 2.7 times faster
than the baseline.

`results.csv` has every run, including the float and Q4.12 accuracy and `latency_all_images`.

## Why the speed-up is 1.45 and not 4

The INT8 build has four copies of each linear unit, so H1, FC1 and FC2 take ceil(50/4) = 13
cycles instead of 50. Nothing else gets faster. The two attention products, Q K^T in H2 and P V in
H6, multiply activations by activations, stay at 16 bits and have one unit each, so they still
take 50 cycles per head.

In a 16-bit block with all four heads kept, the linear layers take 4 * 50 + 2 * 50 = 300 of the
719 cycles. The other 419 cycles are 400 for H2 and H6 and 19 single-cycle steps. With 13 cycles
per linear layer the block needs 419 + 6 * 13 = 497 cycles, and 719 / 497 = 1.45. After
quantization the attention products are 400 of the 497 cycles. Pruning raises the speed-up a
little, because the fixed part of a block (107 to 33 cycles, mostly FC1 and FC2) shrinks more
than the per-head part (153 to 116 cycles).

## Head masks

`head_masks/` has the masks used here that are not in the main project folder:

- `prune2.txt` and `prune12.txt` come from `python head_pruning.py --prune 2` and `--prune 12`.
  The greedy masks are nested, and `prune4`, `prune6` and `prune8` are the same files as in
  `ELEC415_515_ViT_Project/head_masks/`;
- `least1_per_block.txt` removes the least important head of every block, and
  `least2_per_block.txt` the two least important ones, using the scores of `head_pruning.py`.
  Removing the same number of heads from every block lowers `cycles_between_results`, which the
  greedy masks only do from nine pruned heads on.

To use them, copy them into `ELEC415_515_ViT_Project/head_masks/`.

## How to reproduce

From `ELEC415_515_ViT_Project/`:

```text
cd python
python quantize_ptq.py
python export_rtl_data.py --samples 20 --int8
python eval_fixed.py --int8
cd ..
./run_sim.sh --int8

# per-tensor weight scales
cd python
python quantize_ptq.py --per_tensor_weights --out scales_ptq_per_tensor.npz
python export_rtl_data.py --samples 20 --int8 scales_ptq_per_tensor
python eval_fixed.py --int8 scales_ptq_per_tensor

# with a head mask, for example prune4 (per-channel scales again)
python export_rtl_data.py --samples 20 --int8
python eval_fixed.py --case prune4 --int8
cd ..
./run_sim.sh --int8 prune4
```

The fine-tuned rows used `finetune.py` with its defaults, 3 epochs with the mask applied, and INT8
scales calibrated on the fine-tuned checkpoint:

```text
cd python
python finetune.py --mask least2_per_block --out_checkpoint ViT_model_ft_least2_per_block.pt
python export_float_weights.py --checkpoint ViT_model_ft_least2_per_block.pt
python quantize_ptq.py --checkpoint ViT_model_ft_least2_per_block.pt --out scales_ft_least2_per_block.npz
python export_rtl_data.py --samples 20 --int8 scales_ft_least2_per_block
python eval_fixed.py --case least2_per_block --int8 scales_ft_least2_per_block
cd ..
./run_sim.sh --int8 least2_per_block
```

The fine-tuned checkpoints are not included.

These runs used an earlier copy of the project files. The version in this repository changes
error messages, comments and the testbench timeout, but the model weights, the lookup tables and
the datapath RTL are the same.
