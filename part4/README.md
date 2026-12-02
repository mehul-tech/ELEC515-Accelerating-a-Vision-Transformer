# Part 4: Making the Accelerator as Fast as Possible

This folder is a full copy of the project with the Part 4 changes, so it builds and runs on its
own. Only the INT8 build changed. The 16-bit build and the testbench are the same as in
`ELEC415_515_ViT_Project`, so `latency_single_image` is measured exactly as in Parts 0 to 3.

The numbers below were measured on an earlier copy of the project files, before the Part 4
changes were moved onto the version in this repository. That version only changes error
messages, comments and the testbench timeout; the model weights, the lookup tables and the
datapath RTL are the same.

Blocks are numbered 1 to 6 in the order the image passes through them, like the
`weights/blockN/` folders. The code counts from 0 (`BLOCK_IDX`, `encoder.<i>`, `--mlp_blocks`), so
block 1 is index 0. Heads are numbered 0 to 3.

## Result

| design | heads kept | MLP width, blocks 1 to 6 | accuracy | latency | between |
|---|---|---|---|---|---|
| provided 16-bit build | 24 | 128 each | 99.46% (Q4.12) | 4311 | 719 |
| provided INT8 build | 24 | 128 each | 99.45% | 2979 | 497 |
| this hardware, provided model | 24 | 128 each | 99.45% | 245 | 45 |
| final design | 2 | 64, 0, 0, 128, 0, 0 | 99.05% | 35 | 20 |

Accuracy is the INT8 accuracy of `eval_fixed.py --int8` on all 10,000 test images. Latency is
`latency_single_image` and "between" is `cycles_between_results`, in clock cycles. Every row
passes the simulation bit-exactly; the last two rows were simulated on 1000 test images, the most
the testbench takes.

The final design is `head_masks/b4x2.txt`, which keeps heads 0 and 3 of block 4, with
`checkpoint/p4_r6_b4x2_w64_0_0_128.pt`. Block 1 keeps 64 of its 128 MLP channels, block 4 keeps its
full MLP, and blocks 2, 3, 5 and 6 have no head and no MLP left, so they only pass the image on.
That is 123 times faster than the provided 16-bit build and 85 times faster than the provided INT8
build. `results/final_design.txt` has the output of the evaluation and of the simulation.

The interval between results improves less than the latency, because almost all the work is now
in block 4, which needs 20 cycles per image.

## Hardware changes, model unchanged

| change | latency |
|---|---|
| provided INT8 build | 2979 |
| one shared multiplier pool per block | 315 |
| next head's Q, K, V and scores during the softmax, LN1 in the accept cycle, packed PV tails | 266 |
| GELU and the FC2 input quantizer as one table | 260 |
| after the last attention, only token 0 | 244 |
| block 1 registers its input before LN1 | 245 |

Each row is the provided model simulated on the hardware after that change, with
`golden_mismatch_count = 0`. None of the changes alters the logits, so the accuracy stays 99.45%.

### One shared multiplier pool

In the provided block every multiplier array belongs to one step:
the FC1 units work only in FC1, the attention units only in H2 and H6. During H2, for example, 800
of the block's 21,056 multipliers (16-bit equivalent) are busy. `rtl/transformer_block_pooled.sv`
puts them into one pool of 1316 x 16 x 4 = 84,224 signed 8x8 multipliers. That is the provided
block's 77,824 INT8 multipliers plus its 1600 16x16 attention multipliers, which count as 6400
8x8 multipliers by the handout's rule.

The attention products need 16-bit operands, so one 16-bit product uses four 8x8 multipliers
through an exact digit split. With `a - 128 = 256 ah + al`, where `ah` and `al` are signed 8-bit,
and the same for `b`:

```text
a b = 65536 ah bh + 256 (ah bl + al bh) + al bl + 128 (a - 128) + 128 (b - 128) + 16384
```

The offset of 128 makes every signed 16-bit value fit into two signed 8-bit digits. The extra cost
is adders, shifts and the multiplexers that feed the pool. Each step of a block now runs on the
pool:

| step | per cycle | pool rows used of 1316 | cycles |
|---|---|---|---|
| Q, K, V of the first kept head | 17 tokens | 816 (8-bit) | 3 |
| Q, K, V of a later head | 26 tokens | 1248 (8-bit) | 2, during the softmax |
| scores `S = Q K^T / 4` | 26 query rows | 1300 (16-bit) | 2 |
| context `P V` | 26 query rows | 1300 (16-bit) | 2 |
| FC1 (64 to 128) | 10 tokens | 1280 (8-bit) | 5 |
| FC2 (128 to 64) | 10 tokens | 1280 (8-bit) | 5 |

### Keeping the pool busy

While the softmax unit works on head h, the pool computes Q, K and V of
the next kept head and its first 26 rows of scores; V is double-buffered. A kept head then costs 6
cycles instead of 8. A context value is a sum of 50 terms, three full rows of 16 plus 2, and the
2-term tails of eight outputs share one row, so PV takes 2 cycles instead of 3. In blocks 2 to 6
and the final stage, the first LayerNorm runs in the accept cycle on the previous stage's output
register. Block 1 gets its input from the testbench, so it keeps the provided behaviour: it
registers the image first and starts LN1 one cycle later. Nothing is computed before the
testbench starts counting.

### GELU and quantization in one table

FC2 needs int8 inputs. The export writes a table of GELU
followed by the FC2 input quantizer for each block (`quant/blockN/gelu_q8.txt`, 64K int8 entries),
so FC2 needs no quantizers and takes 5 cycles instead of 6. The values are identical to GELU
followed by quantization.

### Only token 0 after the last attention

The classifier reads only token 0, and LayerNorm, the
MLP and the residual additions work on each token separately. Once no later block keeps a head,
tokens 1 to 49 cannot reach the logits, so the scores, PV, FC1 and FC2 of those blocks keep only
row 0 and take one pass each. Q, K and V are still computed for every token, because row 0
attends to all of them. The golden model does the same (`cls_tail` in `vit_fixed.py`).
`scripts/check_cls_tail.py` compares the logits with and without this shortcut; it found no
difference on 500 test images for each of 5 masks.

## A smaller model

The hardware skips three things, only when they are exactly zero:

- a pruned head (the head mask of Part 2);
- the upper half of an MLP (`mlp_width = 64`): if rows 64 to 127 of FC1 have all-zero int8
  weights and bias, their output is 0, the GELU table maps 0 to 0, and FC1 and FC2 take 3 cycles
  each instead of 5;
- a whole MLP (`mlp_width = 0`): if every hidden channel is dead and the FC2 bias is zero, the
  block ends after RES1. A block with no head and no MLP passes the image on in one cycle.

`export_rtl_data.py` finds these cases in the exported weights and writes
`quant/blockN/mlp_width.txt`.

`python/finetune_part4.py` fine-tunes the provided model with a head mask and distills from the
unpruned model (weight 0.7, temperature 4), with AdamW at lr 3e-4, a one-cycle schedule, batch 256
and seed 0. It holds out 5000 training images and keeps the checkpoint with the best accuracy on
them. To prune MLP channels it ranks them by mean |GELU output| times the norm of their FC2 column,
masks the rest during training and zeroes them in the saved checkpoint. The INT8 scales are
calibrated with the head mask applied (`quantize_ptq.py --mask`).

There were 38 fine-tuning runs of 20 to 80 epochs each. `scripts/runs.txt` lists them and
`results/part4_runs.csv` has their validation accuracy, INT8 test accuracy and cycle count. The
cycles in that table come from `scripts/latency.py`; the four designs that were simulated matched
it. The final design took three runs: 40 epochs with mask `b4x2`, then 80 epochs with the final MLP
widths, then 80 more.

The rule was to take the fastest design with at least 98.9% validation accuracy. Faster designs
missed it: 23 cycles (one head, validation 96.16%), 31 cycles (one head, 98.18% and 97.76%), and a
one-head design at 35 cycles (98.30%). Two runs of the final architecture reached 35 cycles with
98.98% and 99.14%, and the final design is the second one, which continued the first for 80 more
epochs.

The validation accuracy is optimistic: it was above the test accuracy in 32 of the 38 runs, by up
to 0.53 points. A likely reason is that the provided model, the starting point and teacher, was
trained on the full training set. Several designs were also checked on the test set along the way,
the first 35-cycle run included, so the final choice is not blind to the test set. The final design
is 0.55 points above the 98.5% limit.

## Where the 35 cycles go

A block's output cycle is also the accept cycle of the next block, so it is counted once.

| stage | cycles | steps |
|---|---|---|
| block 1 | 10 | registers the image in the accept cycle, then LN2, FC1 (3), GELU, FC2 (3), RES2, output |
| blocks 2, 3 | 1 + 1 | pass the image on |
| block 4 | 19 | Q, K, V (3), scores (1), softmax (3), PV (1); second head (4); RES1, LN2, FC1, GELU, FC2, RES2 for token 0 (1 each); output |
| blocks 5, 6 | 1 + 1 | pass the image on |
| final stage | 2 | model LayerNorm and classifier |

Occupancy of a block, in cycles, with k kept heads. "Token 0 only" applies when no later block
keeps a head. Block 1 needs one cycle more.

| MLP width | k > 0 | k = 0 | token 0 only, k > 0 | token 0 only, k = 0 |
|---|---|---|---|---|
| 128 | 20 + 6k | 14 | 12 + 4k | 6 |
| 64 | 16 + 6k | 10 | 12 + 4k | 6 |
| none | 7 + 6k | 2 | 7 + 4k | 2 |

The latency is the sum over the six blocks of (occupancy - 1), plus 2 for the final stage. The
interval between results is the largest occupancy.

## Why it is valid

| resource per block | provided INT8 block | this design |
|---|---|---|
| multipliers | 77,824 8x8 and 1600 16x16 | 84,224 signed 8x8 |
| counted as 8x8 by the handout's rule | 84,224 | 84,224 |
| INT8 input quantizers | 1536 | 1088 |
| INT8 rescalers | 704 of 21 bits, 256 of 22 bits | 640 of 21 bits, 640 of 22 bits |
| quantizer and rescaler operand bits | 44,992 | 44,928 |
| LayerNorm units | 2 | 2 |
| softmax unit | 1 | 1 |
| GELU table | 64K x 16 bits | 64K x 8 bits |

The multipliers are the same under the handout's rule. There are fewer quantizers and more
rescalers; together they are slightly smaller in operand bits, and each also has a 31-bit
operand. The multiplexers that route five kinds of steps into the pool are not in the table.
`initial` checks in the RTL stop the simulation if a step does not fit these numbers.

- A cycle does one element-wise step, or one pass through the pool with its quantizers and
  rescalers, which is what a provided linear unit does in one cycle, or two of these side by side
  on different data. No single-cycle steps were merged. The accept cycle now computes one
  LayerNorm, except in block 1.
- Nothing is computed before the accept, `in_ready` behaves as before, and `tb/tb_vit.sv` is the
  original testbench.
- The head mask travels with the image: block 1 samples all six rows and every block passes them
  on, so an image always sees one consistent mask.
- `vit_fixed.py` changes only where the hardware changed: Q, K and V share one input quantizer
  (the code checks that their `x_mult` is equal), the token-0 tail, and the GELU-and-quantize
  table, whose values match the two steps it replaces.

## How to reproduce

Run from this folder with the course environment. The first `quantize_ptq.py` downloads MNIST into
`data/mnist`.

```text
# final design: export, calibrate, evaluate on 10,000 images, simulate 1000 images
scripts/finalize.sh r6_b4x2_w64_0_0_128 b4x2

# provided model on this hardware
cd python
python export_float_weights.py
python quantize_ptq.py
python export_rtl_data.py --samples 1000 --int8 --cases keep_all
python eval_fixed.py --int8
cd ..
./run_sim.sh --int8 keep_all

# predicted cycles of a mask and MLP widths
python scripts/latency.py head_masks/b4x2.txt --mlp 64,0,0,128,0,0

# retrain the final design (needs a GPU, about 200 epochs in total)
scripts/train.sh b4x2_e40 r5_b4x2_w64_0_0_128 r6_b4x2_w64_0_0_128
```

`finalize.sh` runs the same steps as Parts 2 and 3 and writes `logs/final_<tag>.log`.

## Files changed from the provided project

- `rtl/transformer_block_pooled.sv`: new encoder block for the INT8 build
- `rtl/vit_top.sv`, `rtl/final_stage.sv`, `rtl/vit_quant_memory.sv`: use the new block, pass the
  head mask along with the image, LayerNorm in the accept cycle, load `gelu_q8` and `mlp_width`
- `run_sim.sh`: compiles the new file
- `python/vit_fixed.py`, `python/export_rtl_data.py`: shared Q/K/V quantizer, token-0 tail,
  GELU-and-quantize table, MLP width detection
- `python/quantize_ptq.py`: `--mask`, and scale 1/127 for all-zero rows and inputs
- `python/finetune_part4.py`: new
- `scripts/`, `head_masks/` (the Part 4 masks), `checkpoint/p4_r6_b4x2_w64_0_0_128.pt`, `results/`
