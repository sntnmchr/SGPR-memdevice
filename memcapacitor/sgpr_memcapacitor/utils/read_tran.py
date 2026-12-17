#! /usr/bin/env python
import sys
import pandas as pd

argvs = sys.argv
import numpy as np

# lisファイル読み込み
def readlis(file_name):
    with open(file_name, "r") as f:
        kw_list = f.read().split("\n")

    start = (
        kw_list.index(" ****** transient analysis tnom=  25.000 temp=  25.000 ******")
        + 6
    )
    end = kw_list.index("          ***** job concluded") - 2
    # 測定データの行数指定 and データの前後の空白削除
    d = [x.strip() for x in kw_list[start:end]]
    # "   "を" "へ置換
    d = [x.replace("   ", " ") for x in d]
    # "  "を" "へ置換
    n = [x.replace("  ", " ") for x in d]
    # データの中の空白削除
    out = [x.split(" ") for x in n]
    return out


#　推論時間抽出
def extract_runtime(file_name):
    with open(file_name, "r") as file:
        for line in file:
            if "job total runtime" in line:
                runtime_str = line.split()[3] 
                runtime = float(runtime_str)
                return runtime
            

# str→float(e→指数)
def strTofloat(str):
    # evalのための変換
    n = [x.replace("e-0", "e-") for x in str]
    d = [x.replace("e+0", "e+") for x in n]

    # eを累乗に置換
    n = [x.replace("e", "*10**") for x in d]

    out = [eval(x) for x in n]

    return out


# 指定ファイルの電流値のみ抽出
def read_P(file_name):
    # output.lisの結果取得
    n = readlis(file_name)
    # 分極値のみ取得
    out = [x[2] for x in n]
    # eを指数に変換
    out = strTofloat(out)

    return out


# 指定ファイルの電圧値のみ抽出
def read_E(file_name):
    # output.lisの結果取得
    n = readlis(file_name)
    # 電圧値のみ取得
    out = [x[1] for x in n]
    # eを指数に変換
    out = strTofloat(out)

    return out


# 指定ファイルの時間抽出
def read_Time(file_name):
    # output.lisの結果取得
    n = readlis(file_name)
    # 時間のみ取得
    out = [x[0] for x in n]
    # eを指数に変換
    out = strTofloat(out)

    return out


# 指定ファイルの抵抗値取得
def read_S(file_name):
    # output.lisの結果取得
    n = readlis(file_name)
    # 状態のみ取得
    out = [x[3] for x in n]
    # eを指数に変換
    out = strTofloat(out)

    return out


# 指定ファイルの電流値のみ抽出
def read_I(file_name):
    # output.lisの結果取得
    n = readlis(file_name)
    # 電流値のみ取得
    out = [x[4] for x in n]
    # eを指数に変換
    out = strTofloat(out)

    return out



def read_tran(file_dir):
    Time = read_Time(file_dir)
    S = read_S(file_dir)
    P = read_P(file_dir)
    E = read_E(file_dir)
    I = read_I(file_dir)

    return pd.DataFrame(
        {
            "Time": Time,
            "S": S,
            "E": E,
            "P": P,
            # "I": I,
        }
    ).astype(float)

