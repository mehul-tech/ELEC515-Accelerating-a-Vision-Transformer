#!/bin/bash
# Part 4: export one fine-tuned design to the hardware and check it end to end.
#   scripts/finalize.sh <tag> <mask> [samples]     checkpoint/p4_<tag>.pt, head_masks/<mask>.txt
# 1. export the float weights; 2. calibrate the INT8 scales on training images with the mask;
# 3. export weights, INT8 parameters (gelu_q8, mlp_width) and golden outputs for <samples>
#    test images (default 1000, the testbench maximum); 4. INT8 accuracy on all 10,000 test
#    images; 5. simulate the INT8 build. Log: logs/final_<tag>.log. Exits 1 unless the
#    simulation reports RESULT: PASS.
set -euo pipefail
tag=$1; mask=$2; n=${3:-1000}
P=$(cd "$(dirname "$0")/.." && pwd)
LOG=$P/logs/final_$tag.log
mkdir -p $P/logs
cd $P/python
{
  echo "== finalize $tag mask=$mask samples=$n  $(date)"
  python export_float_weights.py --checkpoint p4_$tag.pt
  python quantize_ptq.py --checkpoint p4_$tag.pt --mask $mask --out scales_$tag.npz
  python export_rtl_data.py --samples $n --int8 scales_$tag --cases $mask
  python eval_fixed.py --case $mask --int8 scales_$tag
  cd $P && ./run_sim.sh --int8 $mask
} > $LOG 2>&1 || { tail -n 20 $LOG; echo "finalize failed; see $LOG"; exit 1; }
grep -vE "^MATCH" $LOG
grep -q "^RESULT: PASS" $LOG
