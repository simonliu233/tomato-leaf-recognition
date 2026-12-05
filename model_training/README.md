# 模型訓練

`model_training.train` 一般流程比較 CNN 與 ResNet18、彩色與灰階、各訓練 seed。輪次、調參及匯出依驗證集 `0.5 × macro-F1 + 0.5 × macro-recall` 選擇，同分比較 recall，再比較 loss。切分清單和指標保存在每次的 `results/` 子目錄。

## 進階微調

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model --optimize
```

`--optimize` 從這輪訓練中另外選出彩色 ResNet18 基線。各候選共用這份起始權重，依序比較延長一般訓練、亮度／模糊增強、裁切及保留比例、分割影像混合、解凍更多層、學習率與訓練輪數。有可用的 `segmented` 目錄時會比較影像混合，缺少時會在 `optimization/protocol.json` 記錄跳過原因。

進階流程以擾動驗證集的平均 F1／recall 綜合分數選擇方案，並限制清晰驗證 macro-F1 最多比基線低 0.005。凍結選擇後才評估保留測試集，然後以原子替換發布 `weights/model_optimized.pt`。現有示範套件固定使用其發布版本。使用一般伺服器入口即可載入新匯出的權重。

## 單獨執行進階微調

```powershell
.\.venv\Scripts\python.exe -B -m model_training.optimize --baseline "weights/runs/<run>/baseline_color_resnet18.pt" --audit-only
.\.venv\Scripts\python.exe -B -m model_training.optimize --baseline "weights/runs/<run>/baseline_color_resnet18.pt" --device auto
```

把 `<run>` 換成一般訓練的結果目錄名。兩段訓練會比對實體葉片與影像的切分 SHA-256。舊權重可在同目錄放置 `<checkpoint>.split.csv`，或透過 `--baseline-split-manifest` 傳入原始切分。已安裝的示範套件含舊版基線的原始切分，因此也可以直接使用 `optimize --audit-only`。同一份原始資料放在不同位置時，可用與主訓練相同的資料路徑參數。

一般訓練的 `*_evaluation_timing.json` 記錄影像讀取等待、影像轉換及模型運算。每批影像只解碼一次，再依序套用固定的測試條件。`--eval-workers` 可以調整評估資料讀取程序數。
