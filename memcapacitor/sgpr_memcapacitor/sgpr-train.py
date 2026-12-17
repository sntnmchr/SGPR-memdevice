# -*- coding: utf-8 -*-
import time
import sys
from tqdm import tqdm
import torch
import numpy as np
import pandas as pd

import pyro
import pyro.contrib.gp as gp
from utils.sgpr_cls import SparseGPRegression as SGPR
from utils.plot_MLmodel import (plot_MLmodel as MLM , Capacitance_pre)


def main(train_file, test_file, input_Xu):

    # 初期設定
    torch.set_num_threads(10)
    pyro.set_rng_seed(0)

    # 入力データ
    train_data = pd.read_csv(train_file)

    # スケール調整
    scale_P = 10**5
    scale_E = 10**5

    # tensor型へ変換
    x1 = torch.Tensor(train_data["S"].values)
    x2 = torch.Tensor(train_data["E"].values / scale_E)
    y1 = torch.Tensor(train_data["P"].values * scale_P)
    X = torch.stack((x1, x2), dim=1)
    y = y1

    # カーネル定義
    kernel = gp.kernels.RBF(input_dim=2, lengthscale=torch.tensor([1.0, 1.0]))


    # 補助入力点
    xu = input_Xu
    division = 20

    x_inducing = torch.Tensor(
        [
            [_x1, _x2]
            for _x1 in [10.0]
            for _x2 in np.linspace(-4.2, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-10.0]
            for _x2 in np.linspace(-4.2, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [1.0]
            for _x2 in np.linspace(0.0 , 0.4, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [2.0]
            for _x2 in np.linspace(0.0, 0.8, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [10.0]
            for _x2 in np.linspace(0.0, 1.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [4.0]
            for _x2 in np.linspace(0.0, 1.6, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [5.0]
            for _x2 in np.linspace(0.0, 2.0, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [6.0]
            for _x2 in np.linspace(0.0 , 2.4, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [7.0]
            for _x2 in np.linspace(0.0, 3.6, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [8.0]
            for _x2 in np.linspace(0.0, 4.0, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [9.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-1.0]
            for _x2 in np.linspace(0.0 , 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-2.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-10.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-4.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-5.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-6.0]
            for _x2 in np.linspace(0.0 , 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-7.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-8.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
        + [
            [_x1, _x2]
            for _x1 in [-9.0]
            for _x2 in np.linspace(0.0, 4.2, xu // division)
        ]
    )    
    
    # モデル定義
    sgpr = SGPR(X, y, kernel, Xu=x_inducing, jitter=1e-6, noise=X.new_tensor(0.01))


    # 最適化
    optimizer = torch.optim.Adam(sgpr.parameters(), lr=0.01)
    loss_fn = pyro.infer.TraceMeanField_ELBO().differentiable_loss
    losses = []
    epoc = 500
    mod_jitter = 2


    # 学習時間測定
    start = time.time()
    # train and save model
    with tqdm(range(epoc), desc="[train]") as pbar:
        for i in pbar:
            try:
                optimizer.zero_grad()
                loss = loss_fn(sgpr.model, sgpr.guide)
                # loss.backward(retain_graph=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                pbar.set_postfix({"Loss": f"{loss.item():.1f}"})
                sgpr.cache_preds()
                if loss.item() < 0:
                    break
            except ValueError as e:
                print(e)
                sgpr.jitter = sgpr.jitter * mod_jitter
                print(f"jitter set to {sgpr.jitter}")
                if sgpr.jitter > 1.0:
                    break
            except RuntimeError as e:
                print(e)
                sgpr.jitter = sgpr.jitter * mod_jitter
                print(f"jitter set to {sgpr.jitter}")
                if sgpr.jitter > 1.0:
                    break

    process_time = time.time() - start
    print(f"学習時間:{process_time}")

    # テストデータ
    test_data = pd.read_csv(test_file)
    x1_test = torch.Tensor(test_data["S"].values)
    x2_test = torch.Tensor(test_data["E"].values) / scale_E 
    X_test = torch.stack((x1_test, x2_test), dim=1)

    # 予測データ
    pred_data = test_data.copy()

    # 推論
    Z_mean, Z_var = sgpr.forward(X_test)
    Z_numpy = Z_mean.detach().numpy().copy()
    pred_data["P"] = Z_numpy / scale_P
    pred_data["C"] = Capacitance_pre(pred_data["P"], pred_data["E"], 0.00000024)
    
    pred_data.to_csv("./data/result/pred_data.csv", index=False)

    # モデルとパラメータ保存
    save_model(sgpr)

    # 学習データをセット
    mlm = MLM("python", "train", test_data, pred_data)
    # E-P描画
    mlm.plot_EP()
    # E-P描画
    mlm.plot_EP_zoom()    
    # E-P-S描画
    mlm.plot_EPS()
    # T-Eグラフ描画
    mlm.plot_TE()
    # T-Pグラフ描画
    mlm.plot_TP()
    # E-Pをlogスケールで描画
    mlm.plot_LogEP()
    # E-C描画
    mlm.plot_EC()
    # # E-C-S描画
    # mlm.plot_ECS()
    # # T-Cグラフ描画
    # mlm.plot_TC()
    # # E-Cをlogスケールで描画
    # mlm.plot_LogEC()


    # 誤差評価
    mlm.evaluation_error()


# モデル保存
def save_model(sgpr):
    file_path = "./utils/save_sgpr/"
    postfix = ""
    torch.save(sgpr.state_dict(), f"{file_path}sgpr{postfix}.model")
    sgpr.cache_preds()
    np.savetxt(f"{file_path}sgpr{postfix}_xu.txt", sgpr.Xu.detach().numpy())
    np.savetxt(f"{file_path}sgpr{postfix}_tmp2.txt", sgpr.tmp2_cached.detach().numpy())
    np.savetxt(
        f"{file_path}sgpr{postfix}_rbf_var.txt", [sgpr.kernel.variance.detach().numpy()]
    )
    np.savetxt(
        f"{file_path}sgpr{postfix}_rbf_len.txt",
        sgpr.kernel.lengthscale.detach().numpy(),
    )
    print("学習モデル、ハイパーパラメータ保存")


if __name__ == "__main__":
    lines = sys.argv
    train_file = lines[1]
    test_file = lines[2]
    Xu = int(lines[3])
    main(train_file, test_file, Xu)
