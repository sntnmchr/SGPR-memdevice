import pandas as pd
import numpy as np
import sys

from utils.plot_Realdata import (plot_EPS, plot_ECS, plot_TES, plot_TPS, plot_TCS)
from utils.plot_MLmodel import Capacitance_pre


def main(input_file, train_file):
    # 入力データ
    input_data = pd.read_csv(input_file)

    #時間Timeの列を追加
    #input_data.insert(0, "Time", range(len(input_data)))

    #"Time"列が4500秒以上の行を削除
    #input_data = input_data[input_data["Time"] < 4500]

    #電界E 移動平均
    #input_data["E"] = input_data["E"].rolling(window=300).mean()

    #分極P 移動平均
    #input_data["P"] = input_data["P"].rolling(window=300).mean()

    #時間Timeが1000以下の場合は状態0を割り当て
    #input_data["S"] = np.where(input_data["Time"] < 1000, 0, (input_data["E"].diff(periods=-30) < 0).astype(int) + 1)

    # 2行おきに間引く
    input_data = input_data.iloc[::2]

    #　静電容量Cを分極Pと電界Eから計算
    input_data["C"] = Capacitance_pre(input_data["P"], input_data["E"], 0.00000024)

    #学習データから省くデータ
    # input_data = input_data[input_data["S"] != 3]
    # input_data = input_data[input_data["S"] != -3]
    # input_data = input_data[input_data["S"] != 5]
    # input_data = input_data[input_data["S"] != -5]    


    input_data.to_csv(train_file, index=False)


    # fixしたデータを色分けして表示
    plot_fix_csv(input_data)


def plot_fix_csv(input_data):
    save_path = "./img/Fix/"
    plot_EPS(input_data, save_path + "E-P-S")
    plot_ECS(input_data, save_path + "E-C-S")
    plot_TES(input_data, save_path + "T-E-S")
    plot_TPS(input_data, save_path + "T-P-S")
    plot_TCS(input_data, save_path + "T-C-S")



def split_train_test_data(input_data, test_size=0.2):
    # テストデータの行数を計算
    total_rows = input_data.shape[0]
    test_rows = int(total_rows * test_size)

    # 間引くインデックスを計算
    stride = total_rows // test_rows

    # データを分割する
    train_data = input_data.iloc[::stride]
    test_data = input_data.drop(train_data.index)

    return train_data, test_data



if __name__ == "__main__":
    lines = sys.argv

    # 入力ファイル設定
    input_file = lines[1]

    # 出力ファイル設定
    train_file = lines[2]

    main(input_file, train_file)
    print("データ整形完了")
    print(f"output:{train_file}")
