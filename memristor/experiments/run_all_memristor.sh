#!/bin/bash
# Measurement of the memristor experiments on one machine.
#
#   bash memristor/experiments/run_all_memristor.sh            # all the steps
#   bash memristor/experiments/run_all_memristor.sh 1 2        # only the given steps
#
# Steps
#   1  SGPR (RBF), Z = 50, 200, 600, settings of sgpr_train_*.py
#   2  GPR (all the training points)
#   3  Matern 3/2, Matern 5/2, and RQ kernels, Z = 50, 200, 600
#   4  SGPR (RBF) without optimization
#   5  conventional method, model stored in RRAMunif (no training)
#   6  conventional method, training with the script of RRAMunif (10000 epochs; TensorFlow is required)
#   7  figures and archive of the results
#
# Variables
#   DTYPE   precision of the training of SGPR and GPR (default float64; float32 is the precision of sgpr_train_*.py)
#   SFX     text added to the names of the runs (runs/<name><SFX>/)
#   LIN     directory of https://github.com/albertlin11/RRAMunif (steps 5 and 6 are skipped when it is not given)
#   PY_TF   python with TensorFlow for step 6 (default: PY)
#   THREADS, REPEAT (number of HSPICE runs), HSPICE, PY, OUT (directory of the results), DRY=1 (no HSPICE, check of the scripts)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MR_ROOT=${MR_ROOT:-$(cd "$HERE/.." && pwd)}
THREADS=${THREADS:-10}; REPEAT=${REPEAT:-3}; HSPICE=${HSPICE:-hspice}; PY=${PY:-python3}; PY_TF=${PY_TF:-$PY}
DTYPE=${DTYPE:-float64}; SFX=${SFX:-}; LIN=${LIN:-}
OUT=${OUT:-$MR_ROOT/results/rerun}; mkdir -p "$OUT"
DRY=${DRY:-0}; D1=""; [ "$DRY" = 1 ] && D1="--dry-run"          # DRY=1: no HSPICE (check of the scripts)
STEPS=${*:-1 2 3 4 5 6 7}
SW="$PY $HERE/run_memristor_sweep.py --root $MR_ROOT --threads $THREADS --repeat $REPEAT --hspice $HSPICE --dtype $DTYPE --out $OUT/sweep.csv $D1"
BL="$HERE/run_baseline_lin.py --mr-root $MR_ROOT --threads $THREADS --repeat $REPEAT --hspice $HSPICE --out $OUT/baseline.csv $D1"
[ -n "$SFX" ] && { SW="$SW --suffix $SFX"; BL="$BL --suffix $SFX"; }
step() { echo; echo "######## step $1 : $2  ($(date '+%F %T'))"; }

{ echo "date: $(date)"; echo "host: $(hostname)"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"; free -g | sed -n 1,2p
  $PY -c "import sys,torch,pyro,numpy,pandas;print('python',sys.version.split()[0],'torch',torch.__version__,'pyro',pyro.__version__,'numpy',numpy.__version__,'pandas',pandas.__version__)"
  echo "threads: $THREADS  hspice repeat: $REPEAT  dtype: $DTYPE"; } > "$OUT/env.txt" 2>&1
uptime

for s in $STEPS; do case $s in
1) step 1 "SGPR (RBF)";            $SW --Z 50 200 600 || exit 1 ;;
2) step 2 "GPR";                   $SW --model gpr || exit 1 ;;
3) step 3 "other kernels";         $SW --Z 50 200 600 --kernels Matern32 Matern52 RQ || exit 1 ;;
4) step 4 "without optimization";  $SW --Z 50 200 600 --stop none || exit 1 ;;
5) step 5 "conventional method (stored model)"
   if [ -z "$LIN" ]; then echo "LIN is not given; this step is skipped"; else $PY $BL --root "$LIN" --stored || exit 1; fi ;;
6) step 6 "conventional method (training, 10000 epochs)"
   if [ -z "$LIN" ]; then echo "LIN is not given; this step is skipped"; else $PY_TF $BL --root "$LIN" --epochs 10000 || exit 1; fi ;;
7) step 7 "figures and archive"
   mkdir -p "$OUT/data" "$OUT/figs"
   for r in RBF_Z50_neg RBF_Z200_neg RBF_Z600_neg GPR_RBF_neg; do for d in HSPICE_train HSPICE_test; do
     cp "$MR_ROOT/runs/$r$SFX/$d/output/sim_data.csv" "$OUT/data/${r}_${d}.csv" 2>/dev/null; done; done
   for d in HSPICE_train HSPICE_test; do for f in sim_data emulation; do
     cp "$MR_ROOT/runs/baseline_lin_stored$SFX/$d/output/$f.csv" "$OUT/data/baseline_stored_${d}_${f}.csv" 2>/dev/null; done; done
   if [ -d "$MR_ROOT/runs/baseline_lin_stored$SFX" ]; then
     $PY "$HERE/plot_memristor_figs.py" --mr-root "$MR_ROOT" --out "$OUT/figs" --sgpr "RBF_Z50_neg$SFX" --base "baseline_lin_stored$SFX" || echo "figures were not made"
   else echo "no run of the conventional method; figures were not made"; fi
   tar czf "$OUT/../memristor_results.tar.gz" -C "$OUT" . && echo "archive: $(cd "$OUT/.." && pwd)/memristor_results.tar.gz" ;;
*) echo "unknown step $s"; exit 1 ;;
esac; done
echo; echo "finished ($(date '+%F %T'))"
