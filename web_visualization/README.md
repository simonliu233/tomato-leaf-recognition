# Leaf Lab：番茄葉片模型展示

本機網站直接載入項目的 PyTorch 權重，使用真實模型分析圖片，不需要安裝額外的 Web 套件或連線至外部服務。介面提供拖曳上傳、預覽、番茄葉片輸入檢查、候選類別分數、測試集範例與 JSON 分析紀錄下載。

在項目根目錄雙擊 `start_demo.cmd`，或執行：

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server
```

待終端機顯示模型已就緒後，使用瀏覽器開啟 <http://127.0.0.1:8000>。以 `Ctrl+C` 停止服務。伺服器僅綁定本機，供匯報展示使用；尚未發佈到互聯網。

## 選擇展示權重

預設只在根目錄 `weights/` 的 `trained_model.pt`、`model_optimized.pt`、`model_full.pt` 三個正式分類權重中，選擇修改時間最新的檔案；不按檔名固定優先順序，也不讀取 `archive/`、`runs/` 或測試權重。這裡的「最新」表示最近匯出的版本，不表示跨訓練實驗比較後的最佳品質。頁面會顯示實際載入的檔名、更新時間與自動／固定模式。需要固定某一權重時：

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server --checkpoint weights/model_full.pt --device cpu --port 8000
```

支援 `--device cpu`（預設）、`cuda` 或 `auto`。每次查看模型狀態或分析圖片時，服務會檢查檔名、修改時間及檔案大小；發現更新便重新載入，無需重啟。分析期間以同一組權重、類別順序及處理方式完成整次請求。明確指定 `--checkpoint` 時固定該檔案，但仍會載入它的同名更新。最新權重缺失／損毀時會停止分類並提示錯誤，不會悄悄沿用舊模型。

## 新訓練與 recall

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model
```

以上指令將正式權重匯出到 `weights/trained_model.pt`。訓練程式以暫存檔加原子替換寫入，網站只會載入完整的已匯出檔案。匯出後直接在網頁再次分析即可；按 F5 重新整理也會更新模型資訊。若網站尚未啟動，先執行根目錄的 `start_demo.cmd`。

新訓練統一按驗證集 `0.5 × macro-F1 + 0.5 × macro-recall` 選擇訓練輪次、調參及匯出模型；同分時優先較高 recall，再選較低 loss。完成匯出後，下一次分析即會載入更新並展示權重中的 F1、recall 和綜合分數。現有 `model_full.pt` 是舊版 F1 選模結果，未記錄 recall；網站會顯示「當前權重未記錄」，不會以測試集數據補寫驗證集指標。

## 使用範圍

- 接受靜態 JPG、PNG、WebP；最大 10 MB／2,400 萬像素，寬高至少 32 像素。自動校正 EXIF 旋轉並把透明背景合成為白色。
- 上傳圖片僅在記憶體中分析，不寫入硬碟或訓練資料。下載紀錄由使用者自行保存。
- 所有圖片先通過項目原有的獨立 `InputGuard`。不通過時不執行病害分類；此檢查仍可能誤拒或誤放行。
- 範例固定取現有輸入檢查 manifest 的首張對應類別保留測試照片，不依模型預測挑選；缺少資料集時仍能上傳自己的圖片。
- 當前 `model_full.pt` 支援 8 個類別，包含健康葉片。模型不涵蓋所有病害，尤其不能把高 softmax 分數當作實際診斷正確率。
- 網站使用 Python 標準函式庫 HTTP 伺服器供本機演示。若日後需讓其他人從互聯網訪問，應另外部署 Python 推論服務及正式 Web 伺服器。[Python HTTP server 文件](https://docs.python.org/3/library/http.server.html)

## 驗證

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

測試包含訓練選模、checkpoint 匯出、圖片解碼、真實權重與三張保留測試範例，以及純色／真實非葉片不執行病害分類的檢查。測試範例成功不代表任意照片的辨識準確率。
