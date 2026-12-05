# 番茄葉片識別網站展示

網站使用本機 PyTorch 權重，提供圖片上傳、番茄葉片檢查、病害候選分數、測試範例與 JSON 紀錄下載。伺服器預設使用 CPU 並只綁定 `127.0.0.1`。

## 固定展示版本

按[根目錄說明](../README.md)安裝 Python 環境及示範 ZIP 後，在 Windows 執行 `start_demo.cmd`。其他系統可執行 `python -B -m web_visualization.server --release`。這個模式同時固定分類模型、輸入檢查模型和範例清單。以 Ctrl+C 停止服務。

## 使用新訓練的權重

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server
```

伺服器會以修改時間選出 `weights/` 內最新的 `trained_model.pt`、`model_optimized.pt` 或 `model_full.pt`。選用固定權重可傳入 `--checkpoint`，另外可用 `--guard-checkpoint` 和 `--examples-manifest` 指定輸入檢查與測試範例。缺少手動指定的清單時仍可直接上傳圖片。

重新訓練的輸入檢查模型會記錄這次的範例清單。網站更新模型時可以同時重新取得固定的保留測試照片。JSON 的 `timing_ms` 提供準備、上傳、解碼、輸入檢查和分類各自的耗時。圖片僅在記憶體內分析。

## 打包與驗證

將可信的分類與輸入檢查權重、輸入檢查結果的 `manifest.csv` 和適用的舊版切分清單傳入打包指令。打包工具會各選一張健康葉、早疫病、細菌性斑點病及真實非葉片的保留測試影像。發佈時可將 ZIP 及同名 SHA-256 檔一起加到 GitHub Release。

```powershell
.\.venv\Scripts\python.exe -B -m demo_assets pack --version my-demo-v1 --classifier weights/model_full.pt --guard weights/input_guard.pt --manifest path/to/manifest.csv --split-manifest path/to/split_manifest.csv --output dist/leaf-lab-demo.zip
.\.venv\Scripts\python.exe -B -m demo_assets verify dist/leaf-lab-demo.zip
.\.venv\Scripts\python.exe -B -m demo_assets install dist/leaf-lab-demo.zip
.\.venv\Scripts\python.exe -B -m unittest web_visualization.tests.release_checks -v
```

新版 checkpoint 已包含切分指紋時，打包可省略 `--split-manifest`。安裝先校驗檔案，再切換可啟動的版本。保留舊版本目錄可讓現有服務繼續使用已固定的套件。發布前以最後一個指令核對真實權重及 HTTP 流程。
