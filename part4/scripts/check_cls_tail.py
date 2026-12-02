"""Part 4 check: the CLS-only tail does not change any logit.

For each head mask, runs the INT8 golden model on the first N test images twice, with and
without cls_tail, and requires identical logits.
    python scripts/check_cls_tail.py --scales scales_ptq --samples 500 keep_all top1 b4h3
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from vit_fixed import (FixedPointViT, embed, find_input, fixed_weights, load_float_weights,  # noqa: E402
                       load_mnist_test, load_scales, quantize_layers, read_head_mask, to_fixed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("masks", nargs="+")
    ap.add_argument("--scales", default="scales_ptq")
    ap.add_argument("--samples", type=int, default=500)
    args = ap.parse_args()
    w = load_float_weights()
    wq = fixed_weights(w)
    quant = quantize_layers(w, load_scales(find_input(args.scales, "quant", ".npz")))
    tail, full = FixedPointViT(wq, quant, cls_tail=True), FixedPointViT(wq, quant, cls_tail=False)
    images, _ = load_mnist_test(args.samples)
    x = to_fixed(embed(images, w))
    bad = 0
    for name in args.masks:
        mask = read_head_mask(find_input(name, "head_masks", ".txt"))
        diff = sum(int(np.any(tail.forward(xi, mask)[0] != full.forward(xi, mask)[0])) for xi in x)
        print(f"{name}: {diff} of {len(x)} images with different logits")
        bad += diff
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
