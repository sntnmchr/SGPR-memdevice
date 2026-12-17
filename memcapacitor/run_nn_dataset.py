#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the 784 x 10 memcapacitor crossbar of NN.py with MNIST or Fashion-MNIST.

Place this file and nn_images.npz in the project directory (MNIST_noise/) or give it with --root.
TensorFlow is not required: nn_images.npz holds the n-th training image of each class
(n = 0 to 7) of both datasets.  --set 0 is the image set used by NN.py.

  python3 run_nn_dataset.py --dataset mnist   --emulate          # Python emulation, no HSPICE
  python3 run_nn_dataset.py --dataset fashion                    # HSPICE
  python3 run_nn_dataset.py --dataset mnist fashion --set 0 1 2 3 4 5 6 7 --emulate

The netlist is written by the function memcapNN_SPICE copied from NN.py without changes.
The device model is the one in spice/*.va of the project.  Each run is written to
spice/runs_nn/<dataset>_set<n>/ and one line per run is appended to results/nn_dataset.csv.
"""
import argparse, csv, os, re, shutil, subprocess, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def add_random_noise(image, noise_factor=0.4):
    """identical to NN.py"""
    np.random.seed(0)
    height, width = image.shape
    num_pixels = int(noise_factor * height * width)
    noisy_image = image.copy()
    noise_indices = np.random.choice(height * width, num_pixels, replace=False)
    noise_values = np.random.normal(loc=0, scale=255, size=num_pixels)
    row_indices, col_indices = np.unravel_index(noise_indices, (height, width))
    noisy_image[row_indices, col_indices] = np.add(noisy_image[row_indices, col_indices], noise_values).astype(np.uint8)
    noisy_image = np.clip(noisy_image, 0, 255)
    return noisy_image


# ---- copied from NN.py (unchanged) ----
def memcapNN_SPICE(spice_file, training_images, training_labels, operation_images):
    with open(spice_file, "w") as f:
        f.write("memcap_NN.sp\n")
        f.write(".option post ingold=2\n")
        f.write(".hdl 'memcap_sgpr.va'\n\n\n")

        f.write("**** Circuit ****\n")
        pixel_count = 784
        label_count = 10  # ラベル数

        for i in range(pixel_count):
            for j in range(label_count):
                formatted_i_index = f"{i + 1:03d}"
                formatted_j_index = f"{j + 1:03d}"
                f.write(f"X{formatted_i_index}{formatted_j_index} b{formatted_j_index}_001 a{formatted_i_index}_001 memcap tstep=1us\n")
        f.write("\n\n")

        f.write("**** Power Supply ****\n")
        f.write("** parameters **\n")
        f.write(".param SET_0 = 5V\n")
        f.write(".param SET_1 = 5V\n")
        f.write(".param SET_2 = 5V\n")
        f.write(".param SET_3 = -5V\n")        
        f.write(".param label_ON = 5V\n")
        f.write(".param label_OFF = 0V\n")
        f.write(".param IN_0 = 0V\n")
        f.write(".param IN_1 = 0V\n")
        f.write(".param IN_2 = 0\n")
        f.write(".param IN_3 = 0.1V\n")  


    # 学習フェーズ(ピクセルデータ）
        pulse_duration = 100  # 初期のパルスの長さ
        for i in range(10):
            f.write(f"** training phase {i + 1} **\n")

            for j in range(pixel_count):
                pixel_value = training_images[i][j]

                # ピクセル値の範囲に基づいて電圧レベルを決定する
                if (0 <= pixel_value) & (pixel_value <= 63):
                    voltage_level = "SET_0"
                elif (64 <= pixel_value) & (pixel_value <= 127):
                    voltage_level = "SET_1"
                elif (128 <= pixel_value) & (pixel_value <= 191):
                    voltage_level = "SET_2"
                else:
                    voltage_level = "SET_3"

                formatted_i_index = f"{i + 1:03d}"
                formatted_i_index_next = f"{i + 2:03d}"                
                formatted_j_index = f"{j + 1:03d}"
                formatted_j_index_next = f"{j + 1:03d}"  

                if i == 10 - 1:
                    f.write(f"V_SETa{formatted_j_index}_{formatted_i_index} a{formatted_j_index}_{formatted_i_index} n{formatted_j_index}_001 PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")
                else:
                    f.write(f"V_SETa{formatted_j_index}_{formatted_i_index} a{formatted_j_index}_{formatted_i_index} a{formatted_j_index_next}_{formatted_i_index_next} PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")

               # f.write(f"V_SETa{formatted_j_index}_{formatted_i_index} a{formatted_j_index} 0 PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")

            pulse_duration += 20

        f.write("\n\n")


    #学習フェーズ（ラベルデータ）
        pulse_duration = 100  # 初期のパルスの長さ
        for i in range(10):

            f.write(f"** label input {i + 1}\n")
            for j in range(10): 
                label_value = training_labels[i][j]

                if (label_value == 0 ):
                    label_voltage = "label_OFF"
                else:
                    label_voltage = "label_ON"
                
                formatted_i_index = f"{i + 1:03d}"
                formatted_i_index_next = f"{i + 2:03d}"                
                formatted_j_index = f"{j + 1:03d}"
                formatted_j_index_next = f"{j + 1:03d}"  

                if i == 10 - 1:
                    f.write(f"V_SETb{formatted_j_index}_{formatted_i_index} b{formatted_j_index}_{formatted_i_index} 0 PULSE (0V {label_voltage} {pulse_duration}us 10us 10us 0us 1000us)\n")                       
                else:     
                    f.write(f"V_SETb{formatted_j_index}_{formatted_i_index} b{formatted_j_index}_{formatted_i_index} b{formatted_j_index_next}_{formatted_i_index_next} PULSE (0V {label_voltage} {pulse_duration}us 10us 10us 0us 1000us)\n")                       
                  
               # f.write(f"V_SETb{formatted_j_index}_{formatted_i_index} b{formatted_j_index} 0 PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")                       


            pulse_duration += 20

        f.write("\n")


    # 推論フェーズ(ピクセルデータ）
        pulse_duration = 500  # 初期のパルスの長さ
        for i in range(10):
            f.write(f"** operation phase {i + 1} **\n")

            for j in range(pixel_count):
                pixel_value = operation_images[i][j]


                # ピクセル値の範囲に基づいて電圧レベルを決定する
                if (0 <= pixel_value) & (pixel_value <= 63):
                    voltage_level = "IN_0"
                elif (64 <= pixel_value) & (pixel_value <= 127):
                    voltage_level = "IN_1"
                elif (128 <= pixel_value) & (pixel_value <= 191):
                    voltage_level = "IN_2"
                else:
                    voltage_level = "IN_3"

                formatted_i_index = f"{i + 1:03d}"
                formatted_i_index_next = f"{i + 2:03d}"                
                formatted_j_index = f"{j + 1:03d}"
                formatted_j_index_next = f"{j + 1:03d}"  

                if i == 10 - 1:
                    f.write(f"V_SETn{formatted_j_index}_{formatted_i_index} n{formatted_j_index}_{formatted_i_index} 0 PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")
                else:
                    f.write(f"V_SETn{formatted_j_index}_{formatted_i_index} n{formatted_j_index}_{formatted_i_index} n{formatted_j_index_next}_{formatted_i_index_next} PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")

             #   f.write(f"V_INa{formatted_j_index}_{formatted_i_index} a{formatted_j_index} 0 PULSE (0V {voltage_level} {pulse_duration}us 10us 10us 0us 1000us)\n")

            pulse_duration += 30

        f.write("\n\n")



        f.write("**** Control ****\n")
        f.write(".tran  1us 1000us\n")
        f.write(".print V(a405_001,b001_001) V(X405001.q_out) V(X405001.s_out) I(V_SETb001_001)\n\n")

        f.write("**** Measure ****\n")

    #推論結果（ラベルデータ）
        pulse_start = 500  # 初期のパルスの長さ      
        for i in range(10):
            pulse_end = pulse_start + 10  
            f.write(f"** polarization sum {i + 1} **\n")
            for j in range(label_count): 

                formatted_i_index = f"{i + 1:03d}"        
                formatted_j_index = f"{j + 1:03d}"

                f.write(f".meas SUM_X{formatted_j_index}_{formatted_i_index} INTEG I(V_SETb{formatted_j_index}_001) from {pulse_start}us to {pulse_end}us \n")
                  
            pulse_start += 30


        f.write("** power consumption **\n")
        f.write(f"** training phase **\n")    

        for j in range(784):      
            formatted_j_index = f"{j + 1:03d}"
            f.write(f".meas tran power_a{formatted_j_index}_001 AVG P(V_SETa{formatted_j_index}_001) from 100us to 300us \n")
        for i in range(10):
            formatted_i_index = f"{i + 1:03d}"                                   
            f.write(f".meas tran power_b001_{formatted_i_index} AVG P(V_SETb001_{formatted_i_index}) from 100us to 300us \n")


        f.write(f"** operation phase **\n")    
        for j in range(784):
            formatted_i_index = f"{i + 1:03d}"             
            formatted_j_index = f"{j + 1:03d}"
            f.write(f".meas tran power_n{formatted_j_index}_001 AVG P(V_SETn{formatted_j_index}_001) from 500us to 520us \n")


        f.write("\n")
        f.write("\n.end")
# ---- end of the copied part ----


# ---- Python emulation (every node is driven by ideal sources, so the devices are independent) ----
def load_va_model(d):
    num = lambda s: [float(x) for x in re.findall(r'-?\d+\.?\d*(?:[eE][-+]?\d+)?', s)]
    xu = np.array(num(open(d + '/xu.va').read().split('{')[1])).reshape(-1, 2)
    w = np.array(num(open(d + '/w_vec.va').read().split('{')[1]))
    v = open(d + '/variables.va').read()
    ls = np.array(num(v.split('LENGTHSCALE {')[1].split('}')[0])); var = float(v.split('VARIANCE ')[1].split()[0])
    return dict(xu=xu, w=w, ls=ls, var=var)

def gp(m, S, V):
    x = np.stack((S, V / 2.4), 1); out = np.empty(len(x))
    for a in range(0, len(x), 4000):
        d = (x[a:a+4000, None, :] - m['xu'][None]) / m['ls']
        out[a:a+4000] = (m['var'] * np.exp(-0.5 * (d**2).sum(-1))) @ m['w']
    return out / 1e5 * 0.01

def tri(t, td, v):                                       # PULSE(0 v td 10u 10u 0 1000u), t in us
    return v * np.clip(1 - np.abs(t - (td + 10)) / 10, 0, None)

def simulate(train, op, m, dt=1.0, set_hi=-5.0, set_lo=5.0, lab_on=5.0, in_on=0.1, thr=192):
    """train, op: (10, 784) uint8.  returns charge[op image k, label j] and the state trajectory info"""
    t = np.arange(0, 1000 + dt / 2, dt)
    npx = train.shape[1]
    Va = np.zeros((npx, len(t))); Vb = np.zeros((10, len(t)))
    for k in range(10):
        lev = np.where(train[k] >= thr, set_hi, set_lo)
        Va += lev[:, None] * tri(t, 100 + 20 * k, 1.0)[None]
        Vb[k] += tri(t, 100 + 20 * k, lab_on)             # label k is on for training image k
        Va += np.where(op[k] >= thr, in_on, 0.0)[:, None] * tri(t, 500 + 30 * k, 1.0)[None]
    V = (Vb[None, :, :] - Va[:, None, :]).reshape(npx * 10, len(t))     # device (i,j): V(b_j) - V(a_i)
    S = np.full(npx * 10, -10.0); Vp = np.zeros(npx * 10); tp = None
    need = sorted(set([500 + 30 * k for k in range(10)] + [510 + 30 * k for k in range(10)]))
    P = {}
    for n, tt in enumerate(t):
        v = V[:, n]
        slope = (v - Vp) / (tt - tp) if tp is not None and tt > tp else np.zeros_like(v)
        c1 = v >= 9.8; c2 = (~c1) & (v <= -9.8)
        c3 = (~c1) & (~c2) & ((S == -10) | ((S < 0) & (v > np.abs(S))))
        c4 = (~c1) & (~c2) & (~c3) & (S != -10) & (S != 10) & (S > 0)
        Snew = S.copy()
        Snew[c1] = 10.0; Snew[c2] = -10.0
        k3 = c3 & (slope < 0) & (v > 0.9); Snew[k3] = Vp[k3]
        k4 = c4 & (slope > 0); Snew[k4] = -S[k4]
        S = Snew
        if int(round(tt)) in need and abs(tt - round(tt)) < 1e-9:
            P[int(round(tt))] = gp(m, S, v)
        Vp = v.copy(); tp = tt
    Q = np.zeros((10, 10))
    for k in range(10):
        dP = (P[510 + 30 * k] - P[500 + 30 * k]).reshape(npx, 10)
        Q[k] = -dP.sum(0)                                 # I(V_SETb) = -sum_i ddt(p)
    return Q, S.reshape(npx, 10)



E_RISE = E_FALL = float("nan")


def read_lis(fn):
    txt = open(fn, errors="ignore").read()
    Q = np.full((10, 10), np.nan)
    for m in re.finditer(r"sum_x(\d{3})_(\d{3})=\s*([-+]?\d+\.\d+e[+-]\d+)", txt):
        Q[int(m.group(2)) - 1, int(m.group(1)) - 1] = float(m.group(3))      # [input image, label]
    rt = re.search(r"job total runtime\s+([\d.eE+-]+)", txt)
    host = re.search(r"HOSTNAME:\s*(\S+)", txt)
    # energy of the first inference: the average powers of the 784 input sources in 500 us to 520 us
    # (.meas power_n*) are summed and multiplied by 20 us
    pn = [float(x) for x in re.findall(r"power_n\d{3}_\d{3}=\s*([-+]?\d+\.\d+e[+-]\d+)", txt)]
    energy = abs(sum(pn)) * 20e-6 * 1e9 if len(pn) == 784 else float("nan")          # nJ
    # energy supplied by the 784 input sources while the input voltage rises (500 us to 510 us) and
    # energy returned to them while it falls (510 us to 520 us); written only with --meas-rise
    global E_RISE, E_FALL
    val = lambda key: [float(x) for x in re.findall(key + r"\d{3}_\d{3}=\s*([-+]?\d+\.\d+e[+-]\d+)", txt)]
    er, ef = val("erise_n"), val("efall_n")
    E_RISE = abs(sum(er)) * 1e9 if len(er) == 784 else float("nan")
    E_FALL = sum(ef) / (-sum(er)) * E_RISE if len(ef) == 784 and len(er) == 784 and sum(er) != 0 else float("nan")
    return Q, (float(rt.group(1)) if rt else float("nan")), (host.group(1) if host else ""), energy


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="project directory (default: current directory, then the directory of this script)")
    ap.add_argument("--dataset", nargs="+", default=["mnist", "fashion"], choices=["mnist", "fashion"])
    ap.add_argument("--set", nargs="+", type=int, default=[0], help="image set (0 to 7); 0 is the set used by NN.py")
    ap.add_argument("--images", default=None, help="nn_images.npz (default: next to this script)")
    ap.add_argument("--hspice", default="hspice")
    ap.add_argument("--emulate", action="store_true", help="skip HSPICE and use the Python emulation")
    ap.add_argument("--model-dir", default=None,
                    help="directory with variables.va, xu.va and w_vec.va of the device model to be used "
                         "(e.g. <single device project>/spice/runs/RBF_Z300_none_all/includes). "
                         "memcap_sgpr.va and gp_utils.va of this project are used as they are. Default: spice/ of this project")
    ap.add_argument("--suffix", default="", help="text added to the name of the run directory")
    ap.add_argument("--meas-rise", action="store_true",
                    help="adds .meas lines for the energy of the input sources in 500 us to 510 us (rise) and 510 us to 520 us (fall)")
    ap.add_argument("--tstep", default=None, help="time step of .tran (e.g. 0.1us). Default: 1us as in NN.py")
    ap.add_argument("--delmax", default=None, help="adds .option delmax=<value> (maximum internal time step, e.g. 0.1us)")
    ap.add_argument("--out", default="./results/nn_dataset.csv")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    need = [os.path.join("spice", n) for n in ("memcap_sgpr.va", "variables.va", "xu.va", "w_vec.va", "gp_utils.va")]
    for c in ([a.root] if a.root else [os.getcwd(), here]):
        c = os.path.abspath(os.path.expanduser(c))
        if all(os.path.exists(os.path.join(c, n)) for n in need):
            ROOT = c; break
    else:
        sys.exit("project directory was not found (needs %s). Run in it or give --root." % ", ".join(need))
    os.chdir(ROOT)
    data = np.load(a.images or os.path.join(here, "nn_images.npz"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fields = ["dataset", "set", "sim", "host", "model_dir", "Z", "tstep", "delmax", "runtime", "energy_nJ", "energy_rise_nJ", "energy_fall_nJ", "correct", "predicted"] + ["margin_%d" % k for k in range(10)]
    model_dir = os.path.abspath(os.path.expanduser(a.model_dir)) if a.model_dir else None
    if model_dir:
        for n in ("variables.va", "xu.va", "w_vec.va"):
            if not os.path.exists(os.path.join(model_dir, n)):
                sys.exit("%s was not found in %s" % (n, model_dir))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=fields)
        if new: wr.writeheader()
        for ds in a.dataset:
            for n in a.set:
                imgs = data[ds][n]                                     # (10, 28, 28), class 0 to 9
                train_images = [x.flatten() for x in imgs]
                train_labels = [np.eye(10)[k] for k in range(10)]
                op_images = [add_random_noise(x).flatten() for x in imgs]
                tag = "%s_set%d%s" % (ds, n, a.suffix)
                run_dir = os.path.join(ROOT, "spice", "runs_nn", tag)
                os.makedirs(os.path.join(run_dir, "output"), exist_ok=True)
                for f in os.listdir(os.path.join(ROOT, "spice")):
                    if f.endswith(".va"):
                        shutil.copy(os.path.join(ROOT, "spice", f), run_dir)
                if model_dir:
                    for f in ("variables.va", "xu.va", "w_vec.va"):
                        shutil.copy(os.path.join(model_dir, f), run_dir)
                nz = len(load_va_model(run_dir)["xu"])
                memcapNN_SPICE(os.path.join(run_dir, "Hopfield.sp"), train_images, train_labels, op_images)
                if a.tstep or a.delmax or a.meas_rise:
                    net = open(os.path.join(run_dir, "Hopfield.sp")).read()
                    if a.meas_rise:
                        add = "".join(".meas tran erise_n%03d_001 INTEG P(V_SETn%03d_001) from 500us to 510us\n"
                                      ".meas tran efall_n%03d_001 INTEG P(V_SETn%03d_001) from 510us to 520us\n" % (i, i, i, i)
                                      for i in range(1, 785))
                        k = net.rfind(".end")
                        if k < 0: sys.exit(".end was not found in the netlist")
                        net = net[:k] + add + "\n" + net[k:]
                    if a.tstep:
                        net, k = re.subn(r"(?m)^\.tran\s+1us\s+1000us", ".tran  %s 1000us" % a.tstep, net)
                        if k != 1: sys.exit(".tran line was not found in the netlist")
                    if a.delmax:
                        net, k = re.subn(r"(?m)^(\.option post ingold=2)", r"\1\n.option delmax=%s" % a.delmax, net)
                        if k != 1: sys.exit(".option line was not found in the netlist")
                    open(os.path.join(run_dir, "Hopfield.sp"), "w").write(net)
                np.save(os.path.join(run_dir, "train_images.npy"), np.array(train_images))
                np.save(os.path.join(run_dir, "operation_images.npy"), np.array(op_images))
                if a.emulate:
                    Q, _ = simulate(np.array(train_images), np.array(op_images), load_va_model(run_dir))
                    sim, rt, host, energy = "emulation", "", "", ""
                else:
                    print("==== %s : HSPICE" % tag, flush=True)
                    with open(os.path.join(run_dir, "output", "hspice_stdout.txt"), "w") as log:
                        subprocess.call(a.hspice.split() + ["-i", "Hopfield.sp", "-o", "output/output"],
                                        cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
                    Q, rt, host, energy = read_lis(os.path.join(run_dir, "output", "output.lis"))
                    sim = "hspice"
                    if np.isnan(Q).any():
                        sys.exit("HSPICE did not produce the results. See %s/output/output.lis" % run_dir)
                np.savetxt(os.path.join(run_dir, "output", "charge.csv"), Q, delimiter=",")   # rows: input image, columns: label
                pred = Q.argmax(1); k = np.arange(10); srt = np.sort(Q, 1)
                other = np.where(pred == k, srt[:, -2], srt[:, -1])
                margin = (Q[k, k] - other) / np.abs(Q[k, k])
                row = dict(dataset=ds, set=n, sim=sim, host=host, model_dir=model_dir or "spice", Z=nz,
                           tstep=a.tstep or "1us", delmax=a.delmax or "", runtime=rt,
                           energy_rise_nJ=E_RISE if sim == "hspice" else "", energy_fall_nJ=E_FALL if sim == "hspice" else "",
                           energy_nJ=energy, correct=int((pred == k).sum()),
                           predicted=" ".join(str(int(p)) for p in pred))
                row.update({"margin_%d" % i: float(margin[i]) for i in range(10)})
                wr.writerow(row); fo.flush()
                print("%s: correct %d/10, predicted labels %s, runtime %s" % (tag, row["correct"], row["predicted"], rt), flush=True)


if __name__ == "__main__":
    main()
