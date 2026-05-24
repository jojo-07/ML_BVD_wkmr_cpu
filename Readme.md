# Reconst_ML
Reconst_MLは、BVD選択アルゴリズムに基づく空間再構築法をニューラルネットワークで再現するプロジェクトです。
ランダムデータに基づく入力値を用いて機械学習を行います。
学習データの生成、加工、学習、計算コストの計測を行うプラットフォームとして使用および開発することを目的としています。
データのランダム性を保持しつつ、ランダムシードの固定により結果の再現性を保証します。


## インストール
Linux環境で実行することを想定しています（Ubuntu-22.04および24.04で動作確認済み）。
C++とPythonのコンパイラが未インストールであればインストールしてください。

1. ONNXライブラリを以下のリンクからダウンロードします。  
https://github.com/microsoft/onnxruntime/releases  
圧縮ファイル onnxruntime-linux-x64-x.xx.x.tgz をダウンロードおよび展開し、includeとlibディレクトリを/usr/local/onnxruntime/下に置くことで、ライブラリを読み込むことができます。
（バージョン1.18.1で動作確認済みです。）  
/usr/local/以外の場所に置く場合は、Makefileの CPU_INCLUDE_PATH や CPU_LIB_PATH を適宜修正してください。

2. Pythonの仮想環境を構築します。  
結果の再現性を高めるために、requirements.txtで指定されたバージョンのPythonライブラリを仮想環境でダウンロードします。
（異なるバージョンでもおそらく正常に動作しますが、結果の再現性への影響は不明です。）  
仮想環境を作成：  
$ python3 -m venv myenv  
モジュールvenvが見つからない場合は，次のコマンドでインストールします。  
$ sudo apt install python3.xx-venv  
仮想環境を有効化：  
$ source myenv/bin/activate  
指定されたバージョンのPythonライブラリを一括ダウンロード：  
$ pip3 install -r requirements.txt  


## 使用方法
- C++パート  
コマンド例  
コンパイル：  
$ make cpu  
実行：  
$ ./main.out  
デバッグ：  
$ make debug  
仕様：  
基本的にはheader.hpp内のマクロ変数の値で計算内容を決定します。
BVD法の計算コスト計測や、学習データを生成する場合は、scheme 3および12を用います。
学習済みモデルを用いたdeepBVD法の計算コストは、scheme 4および13で計測します。
BVD法とdeepBVD法の計算結果の一致率などはscheme 5および14で調べます。

- Pythonパート  
Jupyter Notebook形式を用いているので、Google ColaboratoryやVisual Studio Codeなどのエディタで実行することを推奨します。  
DataProcedure.ipynbは、C++パートで生成した生データを加工データに変換します。  
Datatraining_pytorch_fixed.ipynbは、加工データを読み込み機械学習を行います。  
plot.ipynbは、ランダムに与えられる解と空間再構築で得られるセル境界値をプロットします（デバッグ用）。  
plot_NNstructure.ipynbは、pptや論文等で貼り付けるためのニューラルネットワークの構造図を表示します。


## Huangさんのコードに基づく機械学習
DataProcedure.ipynbとDatatraining_pytorch_fixed.ipynbは、上海交通大学のMinsheng Huangさんから頂いたコードに基づき開発しました。
本コードでは、主に以下の点を改良しました。
- ランダムシードを固定することで、他の人が実行しても同じ結果が再現できるようにしました。
- 学習データを訓練データとテストデータに分ける際に、それぞれにおけるMUSCLとTHINCのデータ数の比が同じになるようにしました。
- 損失関数の値とテストデータに対する正答率の推移をラベルごとにプロットできるようにしました。

## 今後の課題
- 計算コストの正確な計測（高効率なメモリアクセスを達成する計算手順の検討）
- GPU上の計算（make gpuによるコンパイル）
- MUSCLおよびWENO3以外の再構築法の実装（P4T2-BVDなど）
- 特性変数の再構築に対応する学習方法の確立
- etc.

## 著者
- 名前: Wakimura
- メール: wakimura.hiro[at]outlook.jp
