# 番茄葉片病害分類與展示

COMP7015 專案，比較自訂 CNN 與 ResNet18 在彩色／灰階番茄葉片上的表現，並透過 Leaf Lab 網站展示真實模型預測。

## 目錄

```text
GP Testing/
  data/                    # 圖片資料，與程式碼分開
    plantvillage/          # color/、grayscale/、segmented/、leaf-map.json
    caltech101/            # 輸入檢查用的物件圖片，直接按類別分組
  data_processing/         # 資料配對、分組及影像轉換程式
  model_training/          # 訓練、評估、調參與測試
  web_visualization/       # 網站、推論程式與前端靜態檔案
  weights/                 # 正式模型權重；日後階段權重存於 runs/
  results/                 # 訓練指標、圖表與保留的輸入檢查實驗結果
  docs/                    # 模型報告及本次整理紀錄
  project_paths.py         # 共用路徑與舊圖片路徑相容處理
  start_demo.cmd           # 雙擊啟動網站
  requirements.txt
  .venv/                   # 已安裝的 Python 環境
```

專案根目錄為 `D:\COMP 7015\GP Testing`，所有指令均在此執行。現行程式不依賴原來重複的 `GP Testing/GP Testing` 或資料集包裝目錄。

## 環境

已有 `.venv` 時直接使用。建立新環境需要 Python 3.11 或以上版本：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

需要 GPU 時安裝對應 CUDA 版本的 PyTorch／torchvision。`--device auto` 優先使用可用 CUDA，也可指定 `--device cpu`。

## 訓練與匯出

```powershell
# 檢查資料及分組，不啟動訓練
.\.venv\Scripts\python.exe -B -m model_training.train --audit-only

# 訓練並匯出最佳權重至 weights/trained_model.pt
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model

# 查看參數
.\.venv\Scripts\python.exe -B -m model_training.train --help
```

預設執行 8 個短調參實驗，以及 2 個模型 × 2 種影像表示 × 3 個 seeds 的 12 個主實驗。主實驗最多 25 輪，支援 early stopping。分組 seed 為 42，訓練 seeds 為 42、100、999；同一實體葉片的照片維持在同一分組，約 70%／15%／15% 分為訓練／驗證／測試。

訓練輪次、學習率調整、調參與匯出統一使用驗證集 `0.5 × macro-F1 + 0.5 × macro-recall`。同分時優先較高 recall，再比較較低 validation loss。測試集不參與選模。每輪指標、各類別 recall、疾病被錯判健康的診斷資料及圖表保存在 `results/YYYY-MM-DD/`，同日重跑加上編號。

`--export-model` 可明確指定其他輸出檔名；不加此參數時不匯出權重。`--no-plots` 只停用圖表。自訂資料可指定 `--color`、`--grayscale`、`--leaf-map`；Windows DataLoader 如有問題可使用 `--workers 0`。

## 網站展示

雙擊 `start_demo.cmd`，或執行：

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server
```

待模型就緒後開啟 [本機網站](http://127.0.0.1:8000)。支援 JPG／PNG／WebP 上傳、圖片預覽、番茄葉片檢查、候選分類排名及 JSON 分析紀錄下載。

網站在 `weights/trained_model.pt`、`weights/model_optimized.pt`、`weights/model_full.pt` 中選擇修改時間最新的正式權重。重新訓練並匯出後，下一次分析自動載入，無需重啟；頁面顯示實際檔名及更新時間。`--checkpoint` 可固定指定檔案。現有 `model_full.pt` 未記錄 recall，頁面如實標示「未記錄」。詳見[網站說明](web_visualization/README.md)。

## 可選實驗與測試

```powershell
.\.venv\Scripts\python.exe -B -m model_training.optimize --audit-only
.\.venv\Scripts\python.exe -B -m model_training.train_input_guard --audit-only
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

優化實驗從 `weights/model_full.pt` 開始，以擾動驗證集的 F1／recall 綜合分數選擇方案，並保留乾淨驗證集 F1 最多下降 0.005 的限制；匯出至 `weights/model_optimized.pt`。階段權重與該次最佳模型位於 `weights/runs/<結果文件夾名稱>/`，指標及圖表位於 `results/`。

輸入檢查預設輸出 `weights/input_guard.pt`，使用 `data/caltech101/` 負樣本與離線 ImageNet 特徵。保留實驗資料位於 `results/input_guard/`；舊的、不相容特徵快取已移除，重新訓練時會建立新的快取。

## 報告與限制

- [模型實驗歷史報告](docs/model-report.md)
- [輸入檢查評估紀錄](results/input_guard/report.md)
- [目錄整理與驗證紀錄](docs/cleanup.md)

模型只涵蓋已訓練的番茄類別。PlantVillage 及合成擾動的成績不能代表任意田間照片的準確率，類別分數也不等於診斷正確率。

資料來源：[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)、[Mohanty et al. (2016)](https://doi.org/10.3389/fpls.2016.01419)、[Caltech101](https://data.caltech.edu/records/mzrjq-6wc02)。
