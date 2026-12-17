SOURCES = $(wildcard ./spice/*.sp)

original_dir = ./data/original/
fix_dir = ./data/fix/

# 補助入力点
Xu = 300

# Fix file
original = $(original_dir)$(input_file)
fix_train = $(fix_dir)$(train_file)
fix_test = $(fix_dir)$(test_file)

# train test file
input_file = Memcap_PZT1-10V.csv
train_file = Memcap_PZT1-10V.csv
test_file = Memcap_PZT1-10V.csv

train = $(fix_dir)$(train_file)
test = $(fix_dir)$(test_file)


# $make　で全部実行
all: train hspice

# csvデータを整形 (PZTは手動整形のため使用しない)
pre:
	python3 fix-csv.py $(original) $(fix_train)

# 学習後モデルを保存し，保存した学習モデルからVerilog-Aファイルを生成
train:
	python3 sgpr-train.py $(train) $(test) $(Xu)

# spiceシミュレーション実行し，推論結果をプロット
hspice:./spice/*.sp
	python3 params.py
	hspice -i $(SOURCES) -o ./spice/output/output 
	python3 read_plot_data.py $(test)	

# 推論結果のプロットのみを行う
plot:
	python3 read_plot_data.py $(test)

# 環境構築（Pythonライブラリ インストール）
install:
	pip3 install -r requirements.txt

