# RheoSuperposition

動的粘弾性、応力緩和、クリープ、および変数を自分で定義した曲線を、指定した基準条件に重ね合わせるGUIアプリケーションです。シフト係数、重ね合わせ後のデータ、グラフ、IGOR用コマンドを出力できます。

## ダウンロードと起動

[ダウンロードページ](https://github.com/ren3100-git/RheoSuperposition/releases/latest)のAssetsからmacOS用ZIPをダウンロードし、展開したアプリを開いてください。配布アプリの実行にPythonのインストールは不要です。

配布アプリはApple Silicon（arm64）用です。Intel Macや別のmacOS環境での動作は未確認です。Appleによる公証は行っていないため、macOSのセキュリティ機能により起動が制限される場合があります。

## 基本的な使い方

1. 「Measurement」でdynamic、relaxation、creep、customのいずれかを選択します。
2. 「Data input」の表に条件とデータを入力します。「New template」で空の表を作成できます。customを使う場合は、先に「Edit custom template…」で変数を定義します。
3. 「Settings」で条件の名前・単位と入力スケールを確認し、「Reference condition」に基準条件を指定します。
4. 「Apply data」で入力を反映します。
5. 「Preview and settings」で水平・垂直シフトの参照変数をそれぞれ選び、「Run shifts」で推定します。複数の参照変数を選択できます。
6. 「Results」のグラフと係数表を確認します。係数は手動調整できます。水平係数の変更後は「Refit vertical shifts」で垂直係数を再推定します。
7. 「Export」で結果を保存します。

入力、測定形式、条件、基準条件、入力スケールを変更した場合は、再度「Apply data」を押してください。

## 入力データ

| Measurement | 測定形式 | 1条件あたりの列 |
|---|---|---|
| dynamic | 動的粘弾性 | w（角周波数）, G1（貯蔵弾性率）, G2（損失弾性率） |
| relaxation | 応力緩和 | t（時間）, G（緩和弾性率） |
| creep | クリープ | t（時間）, J（クリープコンプライアンス） |
| custom | 利用者定義 | テンプレートで定義した変数 |

表の先頭3行はCond（条件）、val（変数名）、name（データ名／IGORトレース名）です。その次の行から数値を入力し、各条件で同じ列構成を繰り返します。

入力スケールの初期値はlog10です。実数値を入力する場合はlinearに変更してください。この設定は横軸と応答値の両方に適用されます。実数値としてゼロ以下の値は使用できません。

空欄とNaNは欠損値として扱います。欠損を含む条件は読み込み時に通知し、完全な条件の推定後に、利用可能な応答を使って水平・垂直シフトを同時に推定します。横軸値が欠損した行や全列が空欄の行は使用しません。必要な点数や重なりが不足する場合は推定できません。成否と診断メッセージを確認してください。

条件には温度、濃度、圧力などの数値、または文字ラベルを使用できます。条件名と単位はSettingsで設定します。数値条件のセルには単位を付けずに入力してください。

## カスタムテンプレート

「Edit custom template…」でテンプレート名、条件名・単位、列ごとの変数名・表示名・単位を定義します。横軸、表示する応答、水平シフトの参照変数、垂直シフトの参照変数を指定します。変数名は重複しない名前にしてください。

「Save template…」でJSONへ保存し、「Load template…」で再利用できます。テンプレートの変更は入力表をリセットするため、必要なデータを保存してから行ってください。

異なる応答には、原則として同じ垂直倍率b_yを適用します。弾性率とコンプライアンスのように逆の倍率が必要な場合も、自動的な逆数変換は行いません。選択した変数とシフト方法の物理的妥当性を確認してください。

## 参照変数と係数の確認

dynamicの既定値は、水平シフトがtan δ、垂直シフトがG′・G″です。「Fix a_x」「Fix b_y」で固定する方向を選び、固定値はlog10で入力します。基準条件のa_xとb_yは常に1です。

「Horizontal fit plot…」で水平シフトの参照曲線、「Shift factors…」で係数グラフを別ウィンドウに表示できます。「Fit details」で結果表の詳細情報を確認できます。

両対数上でほぼ直線の曲線など、水平・垂直シフトを独立に識別しにくい場合があります。診断を確認し、必要に応じて一方を固定してください。推定の成功表示だけで重ね合わせの物理的妥当性が保証されるわけではありません。

```text
x_shifted = x × a_x
response_shifted = response × b_y
```

xはdynamicでは角周波数、relaxationとcreepでは時間です。t_reduced = t / a_Tと定義する場合、本アプリの係数はa_x = 1 / a_Tです。

## サンプルで試す

[examples](examples)に応力緩和とクリープの人工データがあります。対応するMeasurementを選び、Input scaleをlinear、Condition nameをConcentration、Unitを%、Reference conditionを1に設定します。「Fix a_x」「Fix b_y」を外し、両方向の推定を試してください。

## 出力

- シフト係数、推定の成否、重なり、損失、条件を記録したCSV。
- 元データと重ね合わせ後のデータを記録したCSV。
- 解析条件・参照変数・係数の定義・カスタムテンプレートを記録したanalysis_metadata.json。
- 入力データ、水平シフトの参照曲線、結果画面のPNG。
- IGOR上の既存トレースを移動するコマンド。元のwaveは変更しません。

## ソースコードから起動する場合

Python 3.10以上とTkinterが必要です。リポジトリのフォルダ内で以下を実行します。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python launcher.py
```

検証・macOSアプリのビルド：

```bash
python -m pip install -e '.[dev]' pyinstaller
python -m pytest -q
python -m PyInstaller --noconfirm --clean RheoSuperposition.spec
```

生成先はdist/RheoSuperposition.appです。ビルド設定でPythonの個人パスを汎用表記に置換し、アドホック署名を行います。配布前には生成物全体も確認してください。

## 開発・配布および免責事項

本ソフトウェアは個人が開発・配布しています。開発者はApple Developer Programに登録していません。本ソフトウェアは現状のまま提供され、動作、正確性、特定の目的への適合性を保証しません。利用は利用者自身の責任で行ってください。法令上認められる範囲において、開発者は本ソフトウェアの利用または利用不能により生じた損害、データの損失その他の不利益について責任を負いません。

This software is developed and distributed by an individual developer who is not enrolled in the Apple Developer Program. It is provided as is, without warranties regarding its operation, accuracy, or fitness for a particular purpose. Use of the software is at the user’s own risk. To the extent permitted by applicable law, the developer accepts no liability for damages, data loss, or other adverse consequences arising from the use of, or inability to use, the software.
