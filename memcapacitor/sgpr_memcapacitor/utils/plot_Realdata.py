import matplotlib.pyplot as plt
import matplotlib.ticker as ptick


# 描画
def plot_EPS(train_data, save_path):


    # 文字サイズ
    plt.rcParams["font.size"] = 13

    off = train_data[train_data["S"] == 0]
    on = train_data[train_data["S"] == 1]
    #on = train_data[train_data["S"] == 2]

    # 2dグラフ生成
    create_scatter_arg(plt=plt, data=train_data, color="C0", label="0")
    #create_scatter_arg(plt=plt, data=on, color="C3", label="1")
    #create_scatter_arg(plt=plt, data=on, color="C2", label="2")
    plt.legend(frameon=False)

    # 軸ラベル設定
    plt.xlabel(r"電界[$\rm{kV/cm}$]", labelpad=10, fontname="VL Gothic")
    plt.ylabel(r"分極[$\rm{μC/cm^2}$]", labelpad=10, fontname="VL Gothic")

    # 余白自動調整
    plt.tight_layout()
    # メモリ線
    plt.grid(linestyle="dotted", alpha=0.6)

    print(f"output:{save_path}")
    plt.savefig(save_path + ".svg", transparent=True)
    plt.savefig(save_path + ".png")


def create_scatter_arg(plt, data, color, label):

    scale_E = 10**-3
    scale_P = 10**6
    scale_C = 10**6

    plt.scatter(
        data["E"] * scale_E,
        data["P"] * scale_P,
        s=10,
        marker=".",
#        color=color,
#       label=label,
    )


# 描画
def plot_ECS(train_data, save_path):

    # 文字サイズ
    plt.rcParams["font.size"] = 13

    #default = train_data[train_data["S"] == 2]

    # 2dグラフ生成
    create_scatter_argC(plt=plt, data=train_data, color = "C0", label = "label" )

    #create_scatter_argC(plt=plt, data=default, color="C2", label="2")
    plt.legend(frameon=False)

    # 軸ラベル設定
    plt.xlabel(r"電界[$\rm{kV/cm}$]", labelpad=10, fontname="VL Gothic")
    plt.ylabel(r"静電容量[$\rm{μC/cm^2}$]", labelpad=10, fontname="VL Gothic")

    # 余白自動調整
    plt.tight_layout()
    # メモリ線
    plt.grid(linestyle="dotted", alpha=0.6)

    print(f"output:{save_path}")
    plt.savefig(save_path + ".svg", transparent=True)
    plt.savefig(save_path + ".png")


def create_scatter_argC(plt, data, color, label):

    scale_E = 10**-3
    scale_P = 10**6
    scale_C = 10**6

    plt.scatter(
        data["E"] * scale_E,
        data["C"] * scale_C,
        s=10,
        marker=".",
    #    color=color,
    #    label=label,
    )


# T-E Sに応じて色を変える
def plot_TES(train_data, save_path):

    off = train_data[train_data["S"] == 0]
    on = train_data[train_data["S"] == 1]
    #default = train_data[train_data["S"] == 2]


    # 2dグラフ生成
    plt.figure(figsize=(8, 4))

    # 文字サイズ
    plt.rcParams["font.size"] = 13
    
    # データ
    plot_scatter_TE(plt, train_data, "C0", "0")
    #plot_scatter_TE(plt, on, "C3", "1")
    #plot_scatter_TE(plt, default, "C2", "2")

    plt.legend(frameon=False)

    # 軸ラベル設定
    plt.xlabel("時間[ns]", labelpad=10, fontname="VL Gothic")
    plt.ylabel(r"電界[$\rm{kV/cm}$]", labelpad=10, fontname="VL Gothic")

    plt.ylim(-450, 450)
    # 余白自動調整
    plt.tight_layout()
    # メモリ線
    plt.grid(linestyle="dotted", alpha=0.6)

    print(f"output:{save_path}")
    plt.savefig(save_path + ".svg", transparent=True)
    plt.savefig(save_path + ".png")


def plot_scatter_TE(plt, data, color, label):

    scale_E = 10**-3
    scale_P = 10**6
    scale_C = 10**6

    plt.scatter(
        data["Time"],
        data["E"] * scale_E,
        s=10,
        marker=".",
#        color=color,
#       label=label,
    )


# T-P Sに応じて色を変える
def plot_TPS(train_data, save_path):

    off = train_data[train_data["S"] == 0]
    on = train_data[train_data["S"] == 1]
    #default = train_data[train_data["S"] == 2]


    # 2dグラフ生成
    plt.figure(figsize=(8, 4))

    # 文字サイズ
    plt.rcParams["font.size"] = 13
    
    # データ
    plot_scatter_TP(plt, train_data, "C0", "0")
    #plot_scatter_TP(plt, on, "C3", "1")
    #plot_scatter_TP(plt, default, "C2", "2")

    plt.legend(frameon=False)

    # 軸ラベル設定
    plt.xlabel("時間[ns]", labelpad=10, fontname="VL Gothic")
    plt.ylabel(r"分極[$\rm{μC/cm^2}$]", fontname="VL Gothic")

    plt.ylim(-50, 50)
    # 余白自動調整
    plt.tight_layout()
    # メモリ線
    plt.grid(linestyle="dotted", alpha=0.6)

    print(f"output:{save_path}")
    plt.savefig(save_path + ".svg", transparent=True)
    plt.savefig(save_path + ".png")


def plot_scatter_TP(plt, data, color, label):

    scale_E = 10**-3
    scale_P = 10**6
    scale_C = 10**6

    plt.scatter(
        data["Time"],
        data["P"] * scale_P,
        s=10,
        marker=".",
#        color=color,
#       label=label,
    )


    # T-C Sに応じて色を変える
def plot_TCS(train_data, save_path):

    off = train_data[train_data["S"] == 0]
    on = train_data[train_data["S"] == 1]
    #default = train_data[train_data["S"] == 2]

    # 2dグラフ生成
    plt.figure(figsize=(8, 4))

    # 文字サイズ
    plt.rcParams["font.size"] = 13
    
    # データ
    plot_scatter_TC(plt, train_data, "C0", "0")
    #plot_scatter_TC(plt, on, "C3", "1")
    #plot_scatter_TC(plt, default, "C2", "2")

    plt.legend(frameon=False)

    # 軸ラベル設定
    plt.xlabel("時間[ns]", labelpad=10, fontname="VL Gothic")
    plt.ylabel(r"静電容量[$\rm{μC/cm^2}$]", labelpad=10, fontname="VL Gothic")

    # 余白自動調整
    plt.tight_layout()
    # メモリ線
    plt.grid(linestyle="dotted", alpha=0.6)
    plt.ylim(0, 5e-7)


    print(f"output:{save_path}")
    plt.savefig(save_path + ".svg", transparent=True)
    plt.savefig(save_path + ".png")


def plot_scatter_TC(plt, data, color, label):

    scale_E = 10**-3
    scale_P = 10**6
    scale_C = 10**6

    plt.scatter(
        data["Time"],
        data["C"] * scale_C,
        s=10,
        marker=".",
#        color=color,
#       label=label,
    )