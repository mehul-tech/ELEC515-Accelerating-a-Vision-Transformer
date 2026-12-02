"""Part 4: fine-tune a pruned model longer, with knowledge distillation and a validation split.

Differences from finetune.py:
  * --val training images (a random split fixed by --seed, no augmentation) are held out as
    a validation set; the checkpoint with the best validation accuracy is kept, and the test
    set is not used to choose anything here. Note that the initial checkpoint and the teacher
    were trained on all 60,000 training images, so the validation accuracy is optimistic;
  * optional knowledge distillation from the unpruned model (--teacher, --alpha, --temp);
  * runs on a GPU when one is available;
  * optional MLP pruning (--mlp_keep 64): in the chosen blocks only the 64 most important
    hidden channels of the MLP stay (importance = mean |GELU output| on training images times
    the norm of the channel's FC2 column); the others are masked during training and, in the
    saved checkpoint, moved to positions 64 .. 127 with their FC1 rows, FC1 biases and FC2
    columns set to zero, so the hardware can skip them exactly (mlp_width = 64).
The head mask is applied during training exactly as finetune.py does (model.set_head_mask).

  python finetune_part4.py --mask top1 --out_checkpoint ViT_model_p4_top1.pt --epochs 20
"""

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchvision import datasets, transforms

from data import DATA_ROOT, evaluate
from model import build_mnist_vit
from vit_fixed import find_input, output_path, read_head_mask


def loaders(batch_size, n_val, seed, workers):
    norm = [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    train_tf = transforms.Compose([transforms.RandomCrop(28, padding=2, padding_mode="edge"), *norm])
    plain_tf = transforms.Compose(norm)
    train_aug = datasets.MNIST(str(DATA_ROOT), train=True, download=False, transform=train_tf)
    train_plain = datasets.MNIST(str(DATA_ROOT), train=True, download=False, transform=plain_tf)
    test = datasets.MNIST(str(DATA_ROOT), train=False, download=False, transform=plain_tf)
    perm = np.random.RandomState(seed).permutation(len(train_aug))
    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_aug, train_idx), batch_size=batch_size,
                                               shuffle=True, drop_last=True, generator=g, **kw)
    val_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_plain, val_idx), batch_size=1024, **kw)
    test_loader = torch.utils.data.DataLoader(test, batch_size=1024, **kw)
    return train_loader, val_loader, test_loader


# Mean |GELU output| per hidden channel, times the norm of its FC2 column.
def neuron_importance(model, loader, device, blocks, n_batches=20):
    acts = {b: torch.zeros(model.encoder[b].fc1.out_features, device=device) for b in blocks}
    hooks = [model.encoder[b].activation.register_forward_hook(
        lambda m, i, o, b=b: acts[b].add_(o.detach().abs().mean(dim=(0, 1)))) for b in blocks]
    model.eval()
    with torch.no_grad():
        for k, (x, _) in enumerate(loader):
            if k >= n_batches:
                break
            model(x.to(device))
    for h in hooks:
        h.remove()
    return {b: acts[b] * model.encoder[b].fc2.weight.detach().norm(dim=0) for b in blocks}


# Kept channels first (in their original order), pruned ones after them with zero weights.
def compact_mlp(state, keep):
    state = {k: v.clone() for k, v in state.items()}
    for b, kept in keep.items():
        p = f"encoder.{b}."
        n = state[p + "fc1.bias"].numel()
        pruned = [j for j in range(n) if j not in set(kept)]
        order = torch.tensor(list(kept) + pruned)
        state[p + "fc1.weight"] = state[p + "fc1.weight"][order]
        state[p + "fc1.bias"] = state[p + "fc1.bias"][order]
        state[p + "fc2.weight"] = state[p + "fc2.weight"][:, order]
        state[p + "fc1.weight"][len(kept):] = 0
        state[p + "fc1.bias"][len(kept):] = 0
        state[p + "fc2.weight"][:, len(kept):] = 0
    return state


def main():
    p = argparse.ArgumentParser(description="Fine-tune a pruned model (Part 4).")
    p.add_argument("--mask", required=True)
    p.add_argument("--checkpoint", default="ViT_model.pt", help="initial weights")
    p.add_argument("--teacher", default="ViT_model.pt", help="unpruned teacher; '' disables distillation")
    p.add_argument("--out_checkpoint", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--alpha", type=float, default=0.7, help="weight of the distillation loss")
    p.add_argument("--temp", type=float, default=4.0)
    p.add_argument("--val", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log", default="", help="JSON lines log file")
    p.add_argument("--mlp_keep", type=int, default=0, choices=[0, 64],
                   help="hidden channels kept per pruned MLP (0: no MLP pruning); the hardware "
                        "only skips channels for a width of 64")
    p.add_argument("--mlp_blocks", default="0,1,2,3,4,5", help="blocks whose MLP is pruned")
    p.add_argument("--mlp_drop", default="", help="blocks whose whole MLP is removed (e.g. 0,5)")
    args = p.parse_args()
    if args.val <= 0 or args.epochs <= 0:
        p.error("--val and --epochs must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = loaders(args.batch_size, args.val, args.seed, args.workers)

    mask_file = find_input(args.mask, "head_masks", ".txt")
    mask = torch.tensor(read_head_mask(mask_file), dtype=torch.float32, device=device)
    model = build_mnist_vit()
    model.load_state_dict(torch.load(find_input(args.checkpoint, "checkpoint", ".pt"), map_location="cpu"))
    model.to(device)
    model.set_head_mask(mask)
    teacher = None
    if args.teacher:
        teacher = build_mnist_vit()
        teacher.load_state_dict(torch.load(find_input(args.teacher, "checkpoint", ".pt"), map_location="cpu"))
        teacher.to(device).eval()

    keep = {}
    if args.mlp_keep:
        blocks = [int(b) for b in args.mlp_blocks.split(",")]
        imp = neuron_importance(model, train_loader, device, blocks)
        for b in blocks:
            kept = sorted(torch.topk(imp[b], args.mlp_keep).indices.tolist())
            keep[b] = kept
            m = torch.zeros_like(imp[b])
            m[kept] = 1.0
            model.encoder[b].activation.register_forward_hook(lambda mod, i, o, m=m: o * m)

    drop = [int(b) for b in args.mlp_drop.split(",")] if args.mlp_drop else []
    for b in drop:
        # The block's MLP output is zero (the FC2 bias too), so the block ends after residual 1.
        model.encoder[b].fc2.register_forward_hook(lambda mod, i, o: o * 0.0)

    logf = open(args.log, "a") if args.log else None

    def log(rec):
        rec = {"mask": mask_file.stem, "out": args.out_checkpoint, **rec}
        print(json.dumps(rec), flush=True)
        if logf:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()

    log({"epoch": 0, "val": evaluate(model, val_loader, device), "kept_heads": int(mask.sum().item()),
         "mlp_keep": {str(b): k for b, k in keep.items()}, "mlp_drop": drop, "args": vars(args),
         "device": str(device)})
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
                                          pct_start=0.1)
    best_val, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = F.cross_entropy(out, y)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(x)
                kd = F.kl_div(F.log_softmax(out / args.temp, dim=1), F.softmax(t_out / args.temp, dim=1),
                              reduction="batchmean") * args.temp ** 2
                loss = (1 - args.alpha) * loss + args.alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        val = evaluate(model, val_loader, device)
        if val >= best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log({"epoch": epoch, "val": val, "loss": loss.item(), "sec": round(time.time() - t0, 1)})

    state = compact_mlp(best_state, keep) if keep else best_state
    for b in drop:
        for k in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
            state[f"encoder.{b}.{k}"] = torch.zeros_like(state[f"encoder.{b}.{k}"])
    # The saved weights alone (no MLP masks) must give the same model.
    plain = build_mnist_vit()
    plain.load_state_dict(state)
    plain.to(device)
    plain.set_head_mask(mask)
    val_plain = evaluate(plain, val_loader, device)
    # Reordering the hidden channels changes the float summation order, so allow one image.
    if abs(val_plain - best_val) > 1.5 / args.val:
        raise RuntimeError(f"compacted model differs: val {val_plain} vs {best_val}")
    out = output_path(args.out_checkpoint, "checkpoint", ".pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out)
    # The test accuracy is printed for the record only; nothing is chosen with it.
    log({"final": True, "best_epoch": best_epoch, "best_val": best_val, "val_saved": val_plain,
         "test_float": evaluate(plain, test_loader, device), "checkpoint": str(out)})


if __name__ == "__main__":
    main()
