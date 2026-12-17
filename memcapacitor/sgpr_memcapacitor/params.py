import numpy as np
import sys

from utils.temp import temp


def main():
    # base_dir = "../../5_1_single_device"
    base_dir = "./utils/save_sgpr/"
    temp_dir = "./utils/temp/"
    out_dir = "./spice/includes/"

    xu = np.loadtxt(f"{base_dir}sgpr_xu.txt")
    tmp2 = np.loadtxt(f"{base_dir}sgpr_tmp2.txt")
    rbf_var = np.loadtxt(f"{base_dir}sgpr_rbf_var.txt")
    rbf_len = np.loadtxt(f"{base_dir}sgpr_rbf_len.txt")

    ## variables
    subst = {
        "N": len(xu),
        "X_DIM": 2,
        "LENGTHSCALE": ",\\\n".join(map(str, rbf_len)) + "\\",
        "VARIANCE": rbf_var,
    }
    temp(f"{temp_dir}variables.temp.va", f"{out_dir}variables.va", subst)

    ## w_vec
    subst = {"w": ",\\\n".join(map(str, tmp2)) + "\\"}
    temp(f"{temp_dir}w_vec.temp.va", f"{out_dir}w_vec.va", subst)

    ## xu
    subst = {"xu": ",\\\n".join([",".join(map(str, x)) for x in xu]) + "\\"}
    temp(f"{temp_dir}xu.temp.va", f"{out_dir}xu.va", subst)


    print("Verilog-Aファイル生成")



if __name__ == "__main__":
    main()