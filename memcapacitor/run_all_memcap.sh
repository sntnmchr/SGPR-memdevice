#!/bin/bash
# Measurement of the memcapacitor experiments on one machine.
#
#   nohup bash memcapacitor/run_all_memcap.sh > rerun.log 2>&1 &
#   bash memcapacitor/run_all_memcap.sh 3 4        # only the given steps
#
# The project directories are sgpr_memcapacitor/, MNIST_noise/, and ANN_memcapacitor/ next to this script.
# Other copies can be given with SGPR_ROOT, NN_ROOT, and ANN_ROOT.
#
# Steps
#   1  SGPR without optimization : 4 kernels x Z = 20, 100, 300, 1000, 2000, 3000
#   2  SGPR with optimization    : 4 kernels x Z = 20, 100, 300, 1000
#   3  GPR (all the training points, without optimization)
#   4  SGPR, Z = 300, without optimization, trained with all the measured data
#   5  ANN with one hidden layer
#   6  crossbar circuit, MNIST, 8 image sets, with the device model of step 4
#   7  figures and rerun_results.tar.gz
#   8  RMSE for several length scales of the state S (RBF, Z = 300, without optimization, without HSPICE)
#   9  RMSE of the two ANNs for the training points and for the other points (stored weights, no training)
#  10  RMSE for three layouts of the initial inducing points (RBF, without optimization, without HSPICE)
# The ANN with four hidden layers is run separately with run_ann_wang.py.
#
# LS_S is the length scale of the state S (initial value; it is kept without optimization).
#   LS_S=interval : the largest interval between adjacent values of S in the training data (default)
#   LS_S=1        : setting of sgpr-train.py
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SGPR_ROOT=${SGPR_ROOT:-$HERE/sgpr_memcapacitor}; NN_ROOT=${NN_ROOT:-$HERE/MNIST_noise}; ANN_ROOT=${ANN_ROOT:-$HERE/ANN_memcapacitor}
THREADS=${THREADS:-10}; REPEAT=${REPEAT:-3}; HSPICE=${HSPICE:-hspice}; PY=${PY:-python3}
TRAIN_REPEAT=${TRAIN_REPEAT:-3}        # trainings without optimization and the GPR are repeated; the median time is recorded
DTYPE=${DTYPE:-float32}; SFX=${SFX:-}     # DTYPE=float64: training in double precision; SFX: text added to the run names
NN_Z=${NN_Z:-300}                       # number of inducing points of the device model in the crossbar circuit
LS_S=${LS_S:-interval}                  # length scale of the state S (see above)
OUT=${OUT:-$SGPR_ROOT/results/rerun}; mkdir -p "$OUT/figs"
STEPS=${*:-1 2 3 4 5 6 8 9 10 7}
DRY=${DRY:-0}; D1=""; D2=""; [ "$DRY" = 1 ] && { D1="--dry-run"; D2="--emulate"; }      # DRY=1: no HSPICE (check of the scripts)
SW="$PY $HERE/run_hspice_sweep.py --root $SGPR_ROOT --threads $THREADS --repeat $REPEAT --hspice $HSPICE --out $OUT/sweep.csv --dtype $DTYPE --ls-s $LS_S ${SFX:+--suffix $SFX} $D1"
ALL=./data/fix/Memcap_PZT1-10V.csv
MODEL=$SGPR_ROOT/spice/runs/RBF_Z${NN_Z}_none_all$SFX/includes
step() { echo; echo "######## step $1 : $2  ($(date '+%F %T'), load average $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null))"; }

{ echo "date: $(date)"; echo "host: $(hostname)"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"; free -g | sed -n 1,2p
  $PY -c "import sys,torch,pyro,numpy,pandas;print('python',sys.version.split()[0],'torch',torch.__version__,'pyro',pyro.__version__,'numpy',numpy.__version__,'pandas',pandas.__version__)"
  echo "threads: $THREADS  hspice repeat: $REPEAT  train repeat: $TRAIN_REPEAT  NN_Z: $NN_Z  dtype: $DTYPE  LS_S: $LS_S"; uptime; } > "$OUT/env.txt" 2>&1

for s in $STEPS; do case $s in
1) step 1 "SGPR without optimization"
   $SW --train-repeat $TRAIN_REPEAT --kernels RBF Matern32 Matern52 RQ --Z 20 100 300 1000 2000 3000 --stop none || exit 1 ;;
2) step 2 "SGPR with optimization"
   $SW --kernels RBF Matern32 Matern52 RQ --Z 20 100 300 1000 --stop full || exit 1 ;;
3) step 3 "GPR"
   $SW --train-repeat $TRAIN_REPEAT --model gpr || exit 1 ;;
4) step 4 "SGPR trained with all the measured data"
   $SW --train-repeat $TRAIN_REPEAT --kernels RBF --Z 300 --stop none --train $ALL --suffix _all$SFX || exit 1
   if [ "$NN_Z" != 300 ]; then $SW --train-repeat $TRAIN_REPEAT --kernels RBF --Z $NN_Z --stop none --train $ALL --suffix _all$SFX || exit 1; fi ;;
5) step 5 "ANN"
   $PY $HERE/run_ann_baseline.py --ann-root $ANN_ROOT --sgpr-root $SGPR_ROOT --threads $THREADS --repeat $REPEAT --hspice $HSPICE --out $OUT/ann.csv $D1 || exit 1 ;;
6) step 6 "crossbar circuit (MNIST, 8 image sets)"
   [ -f $MODEL/xu.va ] || { echo "run step 4 first ($MODEL)"; exit 1; }
   $PY $HERE/run_nn_dataset.py --root $NN_ROOT --images $HERE/nn_images.npz --dataset mnist --set 0 1 2 3 4 5 6 7 \
       --model-dir $MODEL --suffix _rerun$SFX --meas-rise --hspice $HSPICE --out $OUT/nn.csv $D2 || exit 1 ;;
7) step 7 "figures and archive"
   $PY $HERE/plot_memcap_figs.py single --sim $SGPR_ROOT/spice/runs/RBF_Z300_none_all$SFX/output/sim_data.csv --meas $SGPR_ROOT/data/fix/Memcap_PZT1-10V.csv --out $OUT/figs
   $PY $HERE/plot_memcap_figs.py nn --run $NN_ROOT/spice/runs_nn/mnist_set0_rerun$SFX --out $OUT/figs
   mkdir -p $OUT/data
   cp $SGPR_ROOT/spice/runs/RBF_Z300_none_all$SFX/output/sim_data.csv $OUT/data/sim_data_Z300_all.csv 2>/dev/null
   cp $SGPR_ROOT/spice/runs/RBF_Z300_none$SFX/output/sim_data.csv $OUT/data/sim_data_Z300.csv 2>/dev/null
   cp $SGPR_ROOT/spice/runs/RBF_Z300_full$SFX/output/sim_data.csv $OUT/data/sim_data_Z300_full.csv 2>/dev/null
   cp $ANN_ROOT/spice/runs_ann/ann_fixed_ep500/output/sim_data.csv $OUT/data/sim_data_ann.csv 2>/dev/null
   for n in 0 1 2 3 4 5 6 7; do d=$NN_ROOT/spice/runs_nn/mnist_set${n}_rerun$SFX
     cp $d/output/charge.csv $OUT/data/charge_set$n.csv 2>/dev/null; cp $d/operation_images.npy $OUT/data/operation_images_set$n.npy 2>/dev/null; done
   tar czf $OUT/../rerun_results$SFX.tar.gz -C $OUT . && echo "archive: $(cd $OUT/.. && pwd)/rerun_results$SFX.tar.gz" ;;
8) step 8 "length scale of the state (RBF, Z = 300, without optimization, without HSPICE)"
   for v in 0.5 1 1.5 2 3 4 6 8; do
     $SW --kernels RBF --Z 300 --stop none --ls-s $v --suffix _lsS$v$SFX --out $OUT/ls_sensitivity.csv --dry-run || exit 1; done ;;
10) step 10 "layout of the initial inducing points (RBF, without optimization, without HSPICE)"
   $SW --kernels RBF --Z 20 100 300 1000 --stop none --layout implemented --suffix _Limplemented$SFX --out $OUT/layout_sensitivity.csv --dry-run || exit 1
   $SW --kernels RBF --Z 20 100 300 1000 --stop none --layout states3 --suffix _Lstates3$SFX --out $OUT/layout_sensitivity.csv --dry-run || exit 1
   $SW --kernels RBF --Z 16 96 304 992 --stop none --layout training --suffix _Ltraining$SFX --out $OUT/layout_sensitivity.csv --dry-run || exit 1 ;;
9) step 9 "ANNs: RMSE for the training points and for the other points"
   $PY $HERE/eval_ann_split.py --sgpr-root $SGPR_ROOT --ann-root $ANN_ROOT --out $OUT/ann_split.csv || echo "step 9 was not completed" ;;
*) echo "unknown step $s"; exit 1 ;;
esac; done
echo; echo "finished ($(date '+%F %T'))"
