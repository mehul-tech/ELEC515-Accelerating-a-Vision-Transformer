#!/bin/bash
# Part 4: rerun fine-tuning runs from scripts/runs.txt, one after the other.
#   scripts/train.sh <tag> [<tag> ...]
# Each run writes checkpoint/p4_<tag>.pt and logs/ft_<tag>.log. The final design is
#   scripts/train.sh b4x2_e40 r5_b4x2_w64_0_0_128 r6_b4x2_w64_0_0_128
set -euo pipefail
P=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$P/logs"
cd "$P/python"
for tag in "$@"; do
    line=$(awk -v t="$tag" '$1 !~ /^#/ && $2 == t' "$P/scripts/runs.txt")
    [ -n "$line" ] || { echo "no run named $tag in scripts/runs.txt"; exit 1; }
    read -r mask _ extra <<< "$line"
    echo "== $tag: python finetune_part4.py --mask $mask --out_checkpoint p4_$tag.pt $extra"
    # $extra is unquoted on purpose: it holds several arguments.
    python finetune_part4.py --mask "$mask" --out_checkpoint "p4_$tag.pt" $extra > "$P/logs/ft_$tag.log" 2>&1
    tail -n 1 "$P/logs/ft_$tag.log"
done
