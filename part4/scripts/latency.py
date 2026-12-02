"""Cycle count of the Part 4 INT8 design, from its schedule.

Block occupancy (cycles from accepting an image to accepting the next one), K kept heads:
    MLP width 128:  20 + 6 K  (K > 0),  14 (K = 0)
    MLP width 64:   16 + 6 K  (K > 0),  10 (K = 0)
    no MLP (0):      7 + 6 K  (K > 0),   2 (K = 0)
CLS-only blocks (no later block keeps a head) compute token 0 only after the attention:
    K > 0:  12 + 4 K  (MLP width 128 or 64),  7 + 4 K  (no MLP)
    K = 0:  6  (MLP width 128 or 64),  2  (no MLP)
Block 0 registers the image first and starts one cycle later (state LN0): add 1.
Latency of an image alone in the accelerator: sum over the blocks of (occupancy - 1), plus 1
for block 0, plus 2 for the final stage (its LayerNorm starts in the accept cycle).
The simulation is the ground truth; this is for choosing configurations quickly.

    python scripts/latency.py head_masks/top1.txt [--mlp 128,128,64,64,0,128]
"""

import argparse
from pathlib import Path

import numpy as np

BASE = {128: (20, 14), 64: (16, 10), 0: (7, 2)}


def occupancy(kept: int, width: int = 128, cls_only: bool = False) -> int:
    if cls_only:
        if kept > 0:
            return (7 if width == 0 else 12) + 4 * kept
        return 2 if width == 0 else 6
    with_heads, without = BASE[width]
    return with_heads + 6 * kept if kept > 0 else without


def latency(mask: np.ndarray, widths=(128,) * 6) -> int:
    kept = mask.sum(axis=1)
    return sum(occupancy(int(kept[b]), widths[b], not kept[b + 1:].any()) - 1 for b in range(6)) + 1 + 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("masks", nargs="+")
    ap.add_argument("--mlp", default="128,128,128,128,128,128", help="MLP width of each block")
    args = ap.parse_args()
    widths = [int(w) for w in args.mlp.split(",")]
    for arg in args.masks:
        mask = np.array([int(v) for v in Path(arg).read_text().split()]).reshape(6, 4)
        print(f"{Path(arg).stem:16s} kept={int(mask.sum()):2d}  per block={mask.sum(axis=1).tolist()}  "
              f"mlp={widths}  latency={latency(mask, widths)}")


if __name__ == "__main__":
    main()
