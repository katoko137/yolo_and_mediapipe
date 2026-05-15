# YOLOv8n + MediaPipe Person Pose Overlay

カメラ画像に対して、YOLOv8nで `person` のバウンディングボックスを描画し、MediaPipeで骨格線を重ねて表示するサンプル兼ライブラリです。

## 機能

- 入力: OpenCVのBGR画像
- 出力: person bboxと骨格線を描画したBGR画像
- YOLOv8nはCOCO class `0` の `person` のみ検出
- MediaPipe骨格検出は2モード対応
  - `roi`: YOLOのperson bboxごとにcropして骨格検出
  - `full`: フレーム全体に対して1回だけ骨格検出

## 環境

このプロジェクトでは `venv_3_8_10` のPythonを使用します。

作業ディレクトリからの実行パス:

```powershell
..\..\Scripts\python.exe
```

必要な主なパッケージ:

- `opencv-python` または `opencv-contrib-python`
- `mediapipe`
- `ultralytics`

`ultralytics` が未導入の場合:

```powershell
..\..\Scripts\python.exe -m pip install ultralytics
```

SSL証明書エラーが出る環境では次を使用します。

```powershell
..\..\Scripts\python.exe -m pip install ultralytics --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

## カメラ実行

デフォルトの `roi` モードで実行:

```powershell
..\..\Scripts\python.exe main.py --camera 0 --pose-mode roi
```

軽量な `full` モードで実行:

```powershell
..\..\Scripts\python.exe main.py --camera 0 --pose-mode full
```

終了方法:

- `q`
- `Esc`

## CLIオプション

```powershell
..\..\Scripts\python.exe main.py --help
```

主なオプション:

- `--camera`: カメラ番号。デフォルトは `0`
- `--pose-mode`: `roi` または `full`。デフォルトは `roi`
- `--conf`: YOLOのperson検出しきい値。デフォルトは `0.35`
- `--imgsz`: YOLO推論画像サイズ。デフォルトは `640`
- `--model`: YOLOモデルパス。デフォルトは `yolov8n.pt`

## ライブラリとして使う

```python
from person_pose_overlay import PersonPoseOverlay, PersonPoseOverlayConfig

config = PersonPoseOverlayConfig(pose_mode="roi")
overlay = PersonPoseOverlay(config)

result_frame = overlay.process(frame_bgr)

overlay.close()
```

`process()` は入力画像を直接変更せず、描画済み画像のコピーを返します。

## `roi` と `full` の使い分け

`roi` モードは、YOLOで検出したperson bboxごとにMediaPipeを実行します。複数人のbboxと骨格を対応させやすく、小さく写った人物にも比較的強い一方、人物数が増えると処理負荷が増えます。

`full` モードは、MediaPipeをフレーム全体に1回だけ実行します。処理は軽めですが、bboxと骨格の人物対応付けは行いません。1人だけ、または主被写体だけを描ければよい場合に向いています。

## 動作確認

構文チェック:

```powershell
& '..\..\Scripts\python.exe' -m py_compile main.py person_pose_overlay.py
```

依存関係の確認:

```powershell
..\..\Scripts\python.exe -c "import cv2, mediapipe, ultralytics; print(cv2.__version__, mediapipe.__version__, ultralytics.__version__)"
```

カメラが開けない場合は、プログラムはエラーメッセージを表示して終了します。
