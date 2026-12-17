import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ptick
import matplotlib.colors as mcolors


class plot_MLmodel:
    def __init__(self, sim_type, data_type, real_data, pred_data):

        # 補助入力点の数
        xu = np.loadtxt(f"./utils/save_sgpr/sgpr_xu.txt")
        self.xu_num = str(len(xu))

        # ラベルセット
        self.S_label = "状態"
        self.E_label= r"電界[$\rm{kV/cm}$]"
        self.C_label = r"静電容量[$\rm{μF/cm^2}$]"
        self.P_label = r"分極[$\rm{μC/cm^2}$]"
        self.t_label = "時間[μs]"

        # スケール
        self.scale = 10**6
        self.scale_E = 10**-3

        # データセット
        self.Time = real_data["Time"] * self.scale
        self.S = real_data["S"]
        self.E = real_data["E"]
        self.C = real_data["C"]
        self.P = real_data["P"]

        self.Time_pred = pred_data["Time"] * self.scale
        self.S_pred = pred_data["S"]
        self.E_pred = pred_data["E"]
        self.C_pred = pred_data["C"]
        self.P_pred = pred_data["P"]
        # self.I_pred = pred_data["I"]


        # Python or HSPICE
        if sim_type == "python":
            self.img_path = "./img/Python/"
            self.model_label = f"SGPR_python({self.xu_num})"
            self.log_file = "./log_python.txt"

        elif sim_type == "hspice":
            self.img_path = "./img/HSPICE/"
            self.model_label = f"SGPR_hspice({self.xu_num})"
            self.log_file = "./log_hspice.txt"

        self.cmthermal = self.generate_cmap(['#1c3f75', '#068fb9','#f1e235', '#d64e8b', '#ad324b'], 'cmthermal')

        # self.S_predの値に基づいて色を割り当てる
        self.color = self.assign_colors(self.S_pred)

        # 学習orテスト
        if data_type == "train":
            self.real_label = "学習データ"
        elif data_type == "test":
            self.real_label = "実測値"

        # グラフ文字サイズ
        plt.rcParams["font.size"] = 15
    

    def assign_colors(self, s_pred_values):
        # カラーマップをself.S_predの値に基づいて定義
        cmap = plt.get_cmap(self.cmthermal)  # 別のカラーマップを選択可能

        S_pred = np.abs(s_pred_values)

        # self.S_predの値を[0, 1]の範囲に正規化
        norm = plt.Normalize(0, 10)

        # 値を色にマップするScalarMappableを作成
        scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        
        colors = scalar_mappable.to_rgba(S_pred)


        return colors
    
    def generate_cmap(self, colors, cmap_name = ''):
        values = range(len(colors))
        vmax = np.ceil(np.max(values))
        color_list = []
        for vi, ci in zip(values, colors):
            color_list.append( ( vi/ vmax, ci) )

        return mcolors.LinearSegmentedColormap.from_list(cmap_name, color_list, 256)


    # EPグラフ生成
    def plot_EP(self):

        # 生成ファイル名
        file_name = "E-P2D"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.E_pred * self.scale_E,
            self.P_pred * self.scale,
            s = 0.5,
            marker="o",
            color=self.color,
            label=self.model_label,
            zorder=3,
        )

        # 実測データ
        # 状態Sに応じて色を設定
        #colors = ['C7' if s in [3, -3] else '#222222' for s in self.S]
        colors = "#222222"
        ax.scatter(
            self.E * self.scale_E,
            self.P * self.scale,
            s=30,
            marker="o",
            color=colors,
            alpha=1,
            label=self.real_label,
            zorder=1,
        )

        # 凡例設定
        self.legend_wrap(ax)

        # 軸ラベル設定
        self.label_wrap(ax, self.E_label, self.P_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        ax.set_xlim(-500, 500)
        ax.set_ylim(-50, 42)

        self.savefig_wrap(file_name)


    # EPグラフ生成
    def plot_EP_zoom(self):

        # 生成ファイル名
        file_name = "E-P2D_zoom"

        fig = plt.figure(figsize=(1.9, 4),tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.E_pred * self.scale_E,
            self.P_pred * self.scale,
            s = 3,
            marker="o",
            color=self.color,
            label=self.model_label,
            zorder=3,
        )

        # 実測データ
        # 状態Sに応じて色を設定
        #colors = ['C7' if s in [3, -3] else '#222222' for s in self.S]
        colors = "#222222"
        ax.scatter(
            self.E * self.scale_E,
            self.P * self.scale,
            s=40,
            marker="o",
            color=colors,
            alpha=1,
            label=self.real_label,
            zorder=1,
        )

        # # 凡例設定
        # self.legend_wrap(ax)

        # # 軸ラベル設定
        # self.label_wrap(ax, self.E_label, self.P_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        ax.set_xlim(-5, 55)
        ax.set_ylim(-10, 17)

        self.savefig_wrap(file_name)


    # ECグラフ生成
    def plot_EC(self):
        
        # 生成ファイル名
        file_name = "E-C2D"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.E_pred * self.scale_E,
            self.C_pred * self.scale,
            color=self.color,
            s = 1,
            marker="o",            
            label=self.model_label,
            zorder=3,
        )
        # 実測データ
        # ax.scatter(
        #     self.E * self.scale_E,
        #     self.C * self.scale,
        #     s=10,
        #     marker="o",
        #     color="#222222",
        #     label=self.real_label,
        #     zorder=1,
        # )


        # 凡例設定
        self.legend_wrap(ax)

        # 軸ラベル設定
        self.label_wrap(ax, self.E_label, self.C_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        # ax.set_xlim(0, 50)
        ax.set_ylim( 0, 30)        

        self.savefig_wrap(file_name)


    # ECSグラフ生成
    def plot_ECS(self):

        # 生成ファイル名
        file_name = "E-C-S3D"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot(projection="3d")

        # 軸ラベル設定
        self.label_wrap(ax, self.S_label, self.E_label, self.C_label)

        # モデル実行データ
        ax.scatter(
            self.S_pred,
            self.E_pred * self.scale_E,    
            self.C_pred * self.scale,
            s = 1,
            marker="o",            
            color=self.color,
            label=self.model_label,
            zorder=6,
        )
        # 実測データ
        ax.scatter(
            self.S,
            self.E * self.scale_E,
            self.C * self.scale,
            s=10,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        ax.legend(
            frameon=False,
            prop={"family": "VL Gothic"},
            bbox_to_anchor=(0.45, 1.10),
            loc="upper left",
        )

        #軸範囲設定
        ax.set_xlim(-12, 12)       
        ax.set_ylim(-450, 450)
        ax.set_zlim(0, 30)

        self.savefig_wrap(file_name)


 # EPSグラフ生成
    def plot_EPS(self):

        # 生成ファイル名
        file_name = "E-P-S3D"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot(projection="3d")

        # 軸ラベル設定
        # self.label_wrap(ax, self.S_label, self.E_label, self.P_label)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        # モデル実行データ
        ax.scatter(
            self.S_pred,
            self.E_pred * self.scale_E,
            self.P_pred * self.scale,
            s = 1,
            marker="o",            
            color=self.color,
            label=self.model_label,
            zorder=8,
        )
        # 実測データ
        # 状態Sに応じて色を設定
        #colors = ['C7' if s in [3, -3] else '#222222' for s in self.S]
        colors = "#222222"
        ax.scatter(
            self.S,
            self.E * self.scale_E,
            self.P * self.scale,
            s=10,
            marker="o",
            color=colors,
            # label=self.real_label,
            zorder=1,
        )

        # ax.legend(
        #     frameon=False,
        #     prop={"family": "VL Gothic"},
        #     bbox_to_anchor=(0.45, 1.10),
        #     loc="upper left",
        # )

        #軸範囲設定
        ax.set_xlim(-12, 12)
        ax.set_ylim(-450, 450)


        self.savefig_wrap(file_name)


    # T-Eグラフ描画
    def plot_TE(self):

        # 生成ファイル名
        file_name = "T-E"

        # 2dグラフ生成
        fig = plt.figure(figsize=(10, 4), tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.Time_pred,
            self.E_pred * self.scale_E,
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=3,
        )

        # 実測データ
        ax.scatter(
            self.Time,
            self.E * self.scale_E,
            s=30,
            marker="o",
            color="#222222",
            zorder=1,
        )

        # # 軸ラベル設定
        # self.label_wrap(ax, self.t_label, self.E_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        ax.set_ylim(-590, 590)        

        self.savefig_wrap(file_name)


    # T-Eグラフ描画
    def plot_TI(self):

        # 生成ファイル名
        file_name = "T-I"

        # 2dグラフ生成
        fig = plt.figure(figsize=(8, 4), tight_layout=True)
        ax = fig.add_subplot()

        # # モデル実行データ
        # ax.scatter(
        #     self.Time_pred,
        #     self.I_pred * self.scale_E,
        #     s = 1,
        #     marker="o",                
        #     color=self.color,
        #     label=self.model_label,
        #     zorder=3,
        # )

        # モデル実行データ
        ax.plot(
            self.Time_pred,
            self.I_pred * self.scale,
            linewidth = 2,             
            color="C3",
            linestyle = "-",
            label=self.model_label,
            zorder=3,
        )

        # # 軸ラベル設定
        # self.label_wrap(ax, self.t_label, self.E_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)
    

        self.savefig_wrap(file_name)


    # T-Eグラフ描画
    def plot_TV(self):

        # 生成ファイル名
        file_name = "T-V"

        # 2dグラフ生成
        fig = plt.figure(figsize=(8, 4), tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.Time_pred,
            self.E_pred * 0.000024,
            s = 5,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=3,
        )

        # # モデル実行データ
        # ax.plot(
        #     self.Time_pred,
        #     self.E_pred * 0.000024,
        #     linewidth = 2,             
        #     color="C0",
        #     linestyle = "-",
        #     label=self.model_label,
        #     zorder=3,
        # )        


        # 軸ラベル設定
        self.label_wrap(ax, self.t_label, "電圧[V]")

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        ax.set_ylim(-14, 14)        

        self.savefig_wrap(file_name)



    # T-Pグラフ描画
    def plot_TP(self):

        # 生成ファイル名
        file_name = "T-P"

        # 2dグラフ生成
        fig = plt.figure(figsize=(10, 4), tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.Time_pred,
            self.P_pred * self.scale,
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=3,
        )
        # 実測データ
        ax.scatter(
            self.Time,
            self.P * self.scale,
            s=30,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        # self.legend_wrap(ax)

        # # 軸ラベル設定
        # self.label_wrap(ax, self.t_label, self.P_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        #軸範囲設定
        ax.set_ylim(-50, 50)            

        self.savefig_wrap(file_name)


    # T-Cグラフ描画
    def plot_TC(self):

        # 生成ファイル名
        file_name = "T-C"

        # 2dグラフ生成
        fig = plt.figure(figsize=(8, 4), tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.Time_pred,
            self.C_pred * self.scale,
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=3,
        )
        # 実測データ
        ax.scatter(
            self.Time,
            self.C * self.scale,
            s=10,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        # 軸ラベル設定
        self.label_wrap(ax, self.t_label, self.C_label)
        plt.ylim(0, 30)
        
        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        self.savefig_wrap(file_name)



    # # T-Eグラフ描画
    # def plot_TIV(self):
    #     # 生成ファイル名
    #     file_name = "T-IV"

    #     # 2dグラフ生成
    #     fig, ax2 = plt.subplots(figsize=(9, 4), tight_layout=True)

    #     # 右軸にモデル実行データ（電流）をプロット
    #     ax2.plot(
    #         self.Time_pred,
    #         self.P_pred * self.scale,
    #         linewidth=4,
    #         color="C3",
    #         linestyle="-",
    #         label=self.model_label,
    #         zorder=3,
    #     )
    #     ax2.set_ylabel('Current')  # 右軸のラベル

    #     # 左軸にモデル実行データ（電圧）をプロット
    #     ax1 = ax2.twinx()
    #     ax1.plot(
    #         self.Time_pred,
    #         self.E_pred * self.scale_E,
    #         linewidth=4,
    #         color="C0",
    #         linestyle="-",
    #         label=self.model_label,
    #         zorder=3,
    #     )
    #     ax1.set_ylabel('Voltage')  # 左軸のラベル

    #     # グリッドを追加
    #     ax2.grid(True, alpha=0.6)

    #     # グラフを表示または保存
    #     self.savefig_wrap(file_name)



    # Logのグラフ生成
    def plot_LogEP(self):

        # 生成ファイル名
        file_name = "Log-E-P"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.E_pred * self.scale_E,
            np.abs(self.P_pred),
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=2,
        )
        # 実測データ
        ax.scatter(
            self.E * self.scale_E,
            np.abs(self.P),
            s=10,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        ax.set_yscale("log")

        # 凡例設定
        self.legend_wrap(ax)

        # 軸ラベル設定
        self.label_wrap(ax, self.E_label, self.P_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        self.savefig_wrap(file_name)


    # Logのグラフ生成
    def plot_LogEC(self):

        # 生成ファイル名
        file_name = "Log-E-C"

        fig = plt.figure(tight_layout=True)
        ax = fig.add_subplot()

        # モデル実行データ
        ax.scatter(
            self.E_pred * self.scale_E,
            np.abs(self.C_pred),
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=2,
        )
        # 実測データ
        ax.scatter(
            self.E * self.scale_E,
            np.abs(self.C),
            s=10,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        ax.set_yscale("log")

        # 凡例設定
        self.legend_wrap(ax)

        # 軸ラベル設定
        self.label_wrap(ax, self.E_label, self.C_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        self.savefig_wrap(file_name)


    # T-E-Pグラフ描画
    def plot_TEP(self, eval=None, color=None):

        # 生成ファイル名
        file_name = "T-E-P"

        # 2dグラフ生成(電界)
        fig = plt.figure(figsize=(8, 8), tight_layout=True)
        ax1 = fig.add_subplot(2, 1, 1)

        # 実測データ
        ax1.scatter(
            self.Time,
            self.E,
            s=10,
            marker="o",
            color="#222222",
            zorder=1,
        )

        # 軸ラベル設定
        self.label_wrap(ax1, self.t_label, self.E_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        # 2dグラフ生成(電流)
        ax2 = fig.add_subplot(2, 1, 2)

        # モデル実行データ
        ax2.plot(
            self.Time_pred,
            self.C_pred * self.scale,
            s = 1,
            marker="o",                
            color=self.color,
            label=self.model_label,
            zorder=3,
        )
        # 実測データ
        ax2.scatter(
            self.Time,
            self.C * self.scale,
            s=10,
            marker="o",
            color="#222222",
            label=self.real_label,
            zorder=1,
        )

        self.legend_wrap(ax2)

        # 軸ラベル設定
        self.label_wrap(ax2, self.t_label, self.C_label)

        # メモリ線
        plt.grid(linestyle="dotted", alpha=0.6)

        self.savefig_wrap(file_name)


    # 凡例ラッパー
    def legend_wrap(self, ax):
        ax.legend(frameon=False, prop={"family": "VL Gothic"})

    # 凡例ラッパー
    def legend_wrap2(self, ax):
        ax.legend(frameon=False, prop={"family": "VL Gothic"})    

    # ラベルセットラッパー
    def label_wrap(self, ax, x, y, z=None):
        ax.set_xlabel(x, fontname="VL Gothic")
        ax.set_ylabel(y, fontname="VL Gothic")
        if z is not None:
            ax.set_xlabel(x, labelpad=10, fontname="VL Gothic")
            ax.set_ylabel(y, labelpad=10, fontname="VL Gothic")
            ax.set_zlabel(z, labelpad=10, fontname="VL Gothic")

    # グラフ保存ラッパー
    def savefig_wrap(self, file_name):
        print(f"output:{self.img_path}{file_name}")
        plt.rcParams['svg.fonttype'] = 'none'
        plt.savefig(self.img_path + "SVG/" + f"{file_name}.svg", transparent=True)
        plt.savefig(self.img_path + f"{file_name}.png")
        # plt.savefig(self.img_path + "PDF/" + f"{file_name}.pdf", transparent=True)

    # 誤差計算
    def evaluation_error(self):
        # SGPR
        rmse_sgpr_P = self.cmp_rmse(self.P, self.P_pred)
        rmse_sgpr_C = self.cmp_rmse(self.C, self.C_pred)
        rmsep_sgpr_P = self.cmp_rmspe(self.P, self.P_pred)
        rmsep_sgpr_C = self.cmp_rmspe(self.C, self.C_pred)        

        print(f"RMSE_P:{rmse_sgpr_P}[C/cm^2]")
        print(f"RMSE_C:{rmse_sgpr_C}[F/cm^2]")
        print(f"RMSPE_P:{rmsep_sgpr_P}[%]")
        print(f"RMSPE_C:{rmsep_sgpr_C}[%]")

        with open("./utils/save_sgpr/"+ self.log_file, mode="w") as f:  # 新規　w 追記　a
            f.write(f"SGPR({self.xu_num})" + "\n")
            f.write(f"RMSE:{rmse_sgpr_P}[C/cm^2]" +"\n")
            f.write(f"RMSE:{rmse_sgpr_C}[F/cm^2]" +"\n")
            f.write(f"RMSPE:{rmsep_sgpr_P}[%]" +"\n")
            f.write(f"RMSPE:{rmsep_sgpr_C}[%]" +"\n")


    # RMSE計算
    def cmp_rmse(self, y_true, y_pred):
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        relative_error = np.mean(np.abs((y_pred - y_true) / y_true) * 100)
        return rmse

    # RMSPE計算
    def cmp_rmspe(self, y_true, y_pred):
        #rmspe = np.mean(np.abs((y_true - y_pred)/ y_true))*100
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)        
        rmspe = rmse / np.mean(y_true) *100
        relative_error = np.mean(np.abs((y_pred - y_true) / y_true) * 100)
        return rmspe


#　静電容量Cを分極Pと電界Eから計算
def Capacitance_pre(Polarization ,Electric_field, distance):

    capacitance = ((0.00000000000885+(Polarization.rolling(window=30).mean().diff())/(Electric_field.rolling(window=30).mean().diff())*100)/distance)/10000
    # capacitanceの変化が閾値よりも大きい場合、NaNに設定
    capacitance[capacitance.diff().abs() > 0.0000004] = float('nan')
 
    #capacitance[Electric_field > (Electric_field.max() - 10000)] = float('nan')
    #capacitance = capacitance.rolling(30).mean()
    #input_data["C"] = 0.00000000000885*(input_data["P"].rolling(300).mean().diff()/(input_data["E"].rolling(300).mean().diff()*0.00000032))*1000000000

    return capacitance


def Capacitance(Polarization ,Electric_field, distance):

    capacitance = ((0.00000000000885+(Polarization.rolling(window=30).mean().diff())/(Electric_field.rolling(window=30).mean().diff())*100)/distance)/10000
    #capacitance[Electric_field > (Electric_field.max() - 10000)] = float('nan')
    #capacitance = capacitance.rolling(30).mean()
    #input_data["C"] = 0.00000000000885*(input_data["P"].rolling(300).mean().diff()/(input_data["E"].rolling(300).mean().diff()*0.00000032))*1000000000

    return capacitance    


