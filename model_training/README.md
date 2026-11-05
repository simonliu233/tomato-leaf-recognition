# 模型訓練程式

- `train.py`、`config.py`、`engine.py`、`models.py`：訓練入口、設定、流程及網絡。
- `checkpoint.py`、`selection.py`：權重匯出與驗證集 F1／recall 綜合選模。
- `optimize.py`、`plots.py`：可選優化實驗及圖表。
- `input_guard.py`、`train_input_guard.py`：獨立番茄葉片輸入檢查。
- `tests/`：回歸與整合測試。

圖片位於根目錄 `data/`，權重位於 `weights/`，指標與圖表位於 `results/`，報告位於 `docs/`。本文件夾只保留現行程式與測試。

在[專案根目錄](../README.md)執行：

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --audit-only
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model
.\.venv\Scripts\python.exe -B -m model_training.optimize --audit-only
.\.venv\Scripts\python.exe -B -m model_training.train_input_guard --audit-only
```

新訓練按驗證集 `0.5 × macro-F1 + 0.5 × macro-recall` 選模，同分比較較高 recall，再比較較低 loss。測試集不參與選模。`--export-model` 不指定路徑時保存至 `weights/trained_model.pt`，網站會自動載入新版本。
