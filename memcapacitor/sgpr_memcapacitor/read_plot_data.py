#! /usr/bin/env python
import pandas as pd
import sys
import numpy as np

from utils.read_tran import read_tran
from utils.plot_MLmodel import (plot_MLmodel as MLM , Capacitance)
from utils.read_tran import extract_runtime


def main(test_file):
    # 入力データ
    test_data = pd.read_csv(test_file)

    # 指定のlisファイル読み込み
    spice_data = read_tran("./spice/output/output.lis")
    runtime = extract_runtime("./spice/output/output.lis")
    
    spice_data["E"] = spice_data["E"] / 0.000024  # E = V / d
    spice_data["P"] = (spice_data["P"]) 
    spice_data["C"] = Capacitance(spice_data["P"], spice_data["E"], 0.00000024)
    
    spice_data.to_csv("./data/result/spice_data.csv", index=False)

    mlm = MLM("hspice", "test", test_data, spice_data)
    # E-P描画
    mlm.plot_EP()

    # E-P描画（拡大図）
    mlm.plot_EP_zoom()

    # E-P-S描画
    mlm.plot_EPS()

    # T-Eグラフ描画
    mlm.plot_TE()

    # T-Pグラフ描画
    mlm.plot_TP()

    # E-Pをlogスケールで描画
    # mlm.plot_LogEP()

    # E-C描画
    mlm.plot_EC()

    # E-C-S描画
    #mlm.plot_ECS()

    # T-Vグラフ描画
    mlm.plot_TV()    

    # T-Cグラフ描画
    #mlm.plot_TC()

    # E-Cをlogスケールで描画
    #mlm.plot_LogEC()
    
    # T-Iグラフ描画
    # mlm.plot_TI()

    # T-IVグラフ描画
    # mlm.plot_TIV()
    
    # 誤差評価
    mlm.evaluation_error()

    print(f"推論時間:{runtime}")
    print("推論(HSPICE)結果保存")



if __name__ == "__main__":
    lines = sys.argv
    main(lines[1])

