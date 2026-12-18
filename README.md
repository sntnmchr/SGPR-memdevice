# SGPR-memdevice
Compact modeling of memdevices using sparse Gaussian process regression (SGPR).

This repository holds the code and the results for a memristor and a ferroelectric memcapacitor. The memristor model was presented in "Accelerating Machine Learning-Based Memristor Compact Modeling Using Sparse Gaussian Process" (DATE 2024). The extended version of that paper adds experiments on the memristor and the modeling of the memcapacitor.

```
memristor/ : Training scripts, Verilog-A module, SPICE decks, data, experiment scripts, and results of the memristor
memcapacitor/ : Training script, Verilog-A module, SPICE deck, measured data, experiment scripts, and results of the memcapacitor
requirements.txt : Versions of the Python packages with which the results were obtained
```

## Environment
The results in this repository were obtained on an AMD Ryzen Threadripper PRO 3995WX CPU with Python 3.12.3, PyTorch 2.15.0, Pyro 1.9.2, and PrimeSim HSPICE U-2023.03-SP1. Ten threads were used for the training, and the SGPR and GPR models were trained in double precision.

- Install the packages in `requirements.txt`.

## Memristor (`memristor/`)
### Model generation and simulation
The following steps are run in `memristor/`. They train the model with 50 inducing points, convert it into Verilog-A, and run HSPICE.

1. Run `$ make train` to generate the model.
2. Run `$ make hspice` to convert the generated model into Verilog-A and execute it.

The figures of the HSPICE results in step 2 are written to `img/`. `env_conda.yml` is the environment in which these scripts were first written.

```
data/ : The place to save csv data
HSPICE_*/ : The place to save HSPICE files
img/ : The place to save figures outputted by matplotlib
save_sgpr/ : The place to save model data executed by Pyro
temp/ : Verilog-A template files
utils/ : Utilities for the program
verilog/ : The place where Verilog-A files are located
params.py : The program that converts model data saved in save_sgpr/ into necessary data for Verilog-A
read_plot_data.py : The program that reads data executed by HSPICE and outputs figures
sgpr_train_current.py : The program to generate a current prediction model with Pyro
sgpr_train_state.py : The program to generate a state prediction model with Pyro
sgpr_train.py : The program that runs sgpr_train_current.py and sgpr_train_state.py
```

### Experiments
The scripts in `memristor/experiments/` train the models, convert them into Verilog-A, run HSPICE, and collect the training time, the HSPICE runtime, and the errors in csv files. They do not overwrite `save_sgpr/` or `verilog/`.

```sh
$ LIN=/path/to/RRAMunif bash memristor/experiments/run_all_memristor.sh
```
The results are written to `memristor/results/rerun/` and each run to `memristor/runs/<name>/`. `LIN` is a copy of https://github.com/albertlin11/RRAMunif; without it, the steps of the conventional method are skipped. `DRY=1 bash memristor/experiments/run_all_memristor.sh` skips HSPICE and uses a Python emulation of `verilog/rram_gp.va` to check the scripts.

```
experiments/run_all_memristor.sh : Runs the steps below in order (DTYPE=float64 by default)
experiments/run_memristor_sweep.py : SGPR with the number of inducing points Z = 50, 200, 600 (settings of sgpr_train_*.py),
                                     GPR without sparsity (--model gpr),
                                     Matern 3/2, Matern 5/2, and rational quadratic kernels (--kernels),
                                     SGPR without optimization of the hyperparameters and inducing points (--stop none),
                                     and training in double precision (--dtype float64)
experiments/run_baseline_lin.py : Evaluates the model of RRAMunif with the same HSPICE decks.
                                  --stored uses the trained model included in that repository; without it, the model is trained with the script of that repository (TensorFlow is required)
experiments/plot_memristor_figs.py : Plots the measured data and the HSPICE results
experiments/results/sweep.csv : SGPR and GPR, 16 conditions (the values used in the paper)
experiments/results/baseline.csv : Conventional method (stored model: errors and HSPICE runtime; training with 10000 epochs: training time)
experiments/results/sweep_all.csv, baseline_all.csv : All the measurements, including an earlier run on the same machine and a run in single precision on an AMD Ryzen Threadripper PRO 7995WX CPU (column host)
experiments/results/env.txt, data/, figs/ : Environment, HSPICE waveforms, and figures
```

Columns of `sweep.csv`: `train_time` is the sum of the training times of the state model and the current model (median of three trainings), `runtime_test` is the HSPICE runtime for `HSPICE_test/1R.sp` (mean of three runs), `rmse_*_mA` and `rmsle_*_x1000` are the errors of the current calculated as in `utils/plot_MLmodel.py`, and `state_mismatch_test` is the number of points at which the state differs from the measured data. The optimization stops when the loss becomes negative, and the number of iterations until then depends on the number of threads and on the CPU; therefore, the errors can differ slightly on another machine.

## Memcapacitor (`memcapacitor/`)
### Model generation and simulation
`memcapacitor/sgpr_memcapacitor/` holds the training script, the Verilog-A module, the SPICE deck, and the measured data of the memcapacitor. The following steps are run in that directory. They train the model with 300 inducing points, convert it into Verilog-A, and run HSPICE. `sgpr-train.py` starts from a length scale of 1 for both inputs and optimizes the hyperparameters and the inducing points for up to 500 iterations; the conditions of the paper are run with the scripts described under Experiments.

1. Run `$ make train` to generate the model.
2. Run `$ make hspice` to convert the generated model into Verilog-A and execute it.

The figures are written to `img/`. `requirements.txt` in that directory is the environment in which these scripts were first written.

```
data/original/ : Measured data (time [s], electric field E [V/cm], polarization P [C/cm^2], and state S)
data/fix/Memcap_PZT1-10V.csv : The 25,624 measured points used in the experiments
data/fix/Memcap_PZT_train.csv : The 23,126 points used for the training (the points of the states 3, -3, 5, and -5 are excluded)
data/result/, img/, spice/output/ : The places to save the predicted data, the figures, and the HSPICE outputs
spice/memcapacitor.sp : SPICE deck
spice/includes/ : Verilog-A files
utils/ : Utilities for the program (sgpr_cls.py: SGPR, gpr_cls.py: GPR), Verilog-A templates (temp/), and model data (save_sgpr/)
sgpr-train.py : The program to generate a polarization prediction model with Pyro
params.py : The program that converts model data saved in utils/save_sgpr/ into necessary data for Verilog-A
read_plot_data.py : The program that reads data executed by HSPICE and outputs figures
```

### Experiments
The scripts in `memcapacitor/` train the models, convert them into Verilog-A, run HSPICE, and collect the training time, the HSPICE runtime, and the errors in csv files. `ANN_memcapacitor/` and `MNIST_noise/` hold the Verilog-A modules and the templates that the scripts use for the ANN with one hidden layer and for the neural network circuit.

```sh
$ DTYPE=float64 SFX=_ls2 bash memcapacitor/run_all_memcap.sh 1 2 3 4 5 6 8 10
$ python3 memcapacitor/run_ann_wang.py --sgpr-root memcapacitor/sgpr_memcapacitor --out ann_wang.csv --reference RBF_Z300_none_ls2 RBF_Z3000_none_ls2
$ DTYPE=float64 SFX=_ls2 bash memcapacitor/run_all_memcap.sh 9 7
```
Without optimization, the hyperparameters keep their initial values: a length scale of 1 for the electric field and, for the state S, the largest interval between adjacent values of S in the training data (`LS_S=interval`, the default; 2 for these data). `LS_S=1` gives the setting of `sgpr-train.py`. The initial inducing points follow the layout of `sgpr-train.py`: the Z points are divided equally into 20 groups, one at each of the states +-1, +-2, and +-4 to +-9 and two at each of the states +10 and -10, and the points of each group are at equal intervals of the electric field (`LAYOUT` in `run_hspice_sweep.py`). Step 10 compares this layout with two others (`--layout states3`: the second groups at +10 and -10 are placed at +3 and -3; `--layout training`: only the states of the training data, 16 groups). The files in `memcapacitor/results/` were obtained with these settings on 16 and 17 December 2026; `ann.csv` and `ann_wang_log.txt` are from an earlier run on the same machine, and the two ANNs were not trained again.

The results are written to `memcapacitor/sgpr_memcapacitor/results/rerun/` and each run to `spice/runs*/` of the three directories. `DRY=1 bash memcapacitor/run_all_memcap.sh` skips HSPICE and uses a Python emulation of the Verilog-A modules to check the scripts. The GPR (step 3) requires 10 to 20 GB of memory.

```
run_all_memcap.sh : Runs the steps below in order
run_hspice_sweep.py : SGPR for four kernels without optimization (--stop none, Z = 20 to 3000) and with optimization (--stop full, Z = 20 to 1000),
                      GPR without sparsity (--model gpr), and SGPR trained with all the measured data
run_ann_baseline.py : ANN with one hidden layer of 64 units
run_ann_wang.py : ANN with four hidden layers (36, 180, 210, and 180 units), with the structure and the training settings of
                  https://github.com/wangkayn/FeCAP-ANN-Model; the inputs are the state and the electric field
run_nn_dataset.py : Neural network circuit with 7,840 memcapacitors (784 x 10) for eight sets of ten images
nn_images.npz : The n-th training image of each class (n = 0 to 7) of MNIST and Fashion-MNIST
eval_ann_split.py : RMSE of the two ANNs for the training points and for the other 2,498 points (stored weights, no training)
plot_memcap_figs.py : Plots the measured data and the HSPICE results
ANN_memcapacitor/ : Network definition, Verilog-A module, and Verilog-A templates of the ANN with one hidden layer
MNIST_noise/ : Verilog-A module of the memcapacitor used in the neural network circuit (electrode area: 0.01 cm^2)
results/sweep.csv : SGPR and GPR (run: <kernel>_Z<Z>_<none or full>; GPR_RBF_none: GPR; *_all: trained with all the measured data)
results/ls_sensitivity.csv : RMSE for length scales of S from 0.5 to 8 (RBF, Z = 300, without optimization, without HSPICE)
results/layout_sensitivity.csv : RMSE for three layouts of the initial inducing points (RBF, without optimization, without HSPICE;
                                 run: RBF_Z<Z>_none_L<layout>). This file was calculated on another machine, and only its RMSE columns are used
results/ann.csv : ANN with one hidden layer
results/ann_wang_log.txt : Log of the ANN with four hidden layers (training time, HSPICE runtime, and RMSE in the last lines)
results/ann_split.csv : RMSE of the two ANNs for all the points, the training points, and the other points
results/nn.csv : Neural network circuit (correct: number of correctly classified images out of 10, runtime: HSPICE runtime [s])
results/nn_set5_second_run.csv : Second run of the set with index 5 (image set 6 of the paper), made to check its HSPICE runtime
results/env.txt, data/, figs/ : Environment and load of the machine at the start, HSPICE waveforms, charges of the output electrodes, and figures
```

Columns of `results/sweep.csv`: `train_time` [s] is the median of three trainings without optimization and one training with optimization, `hspice_runtime` [s] is the mean of three runs, `rmse_python` [uC/cm^2] is the error of the polarization predicted with the measured electric field and state at all the 25,624 measured points (the values of the tables in the paper), `rmse_python_train` and `rmse_python_unseen` are the same error for the 23,126 training points and for the other 2,498 points (states 3, -3, 5, and -5), `ls_s_initial` is the length scale of S before the optimization, and `rmse_spice_all` is the error of the polarization obtained in the transient simulation.

## Reference
We would greatly appreciate it if you could kindly acknowledge our tool in your research by referencing the following publications:
````
@inproceedings{DATE2024_yshintani,
   title={Accelerating Machine Learning-Based Memristor Compact Modeling Using Sparse Gaussian Process},
   author={Yuta Shintani and Michiko Inoue and Michihiro Shintani},
   booktitle={in Proceedings of the Conference on Design, Automation \& Test in Europe (DATE)},
   year={2024}
}
````
