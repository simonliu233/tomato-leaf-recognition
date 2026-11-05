# 資料處理程式

- `data.py`：彩色／灰階配對、實體葉片分組、Dataset 與 DataLoader。
- `preprocessing.py`：訓練、評估及網站共用的影像處理。

原始圖片集中在根目錄 `data/plantvillage/` 和 `data/caltech101/`，不再放在程式文件夾內。位置由 `project_paths.py` 統一設定；舊 CSV 的完整圖片路徑亦可解析到新位置。

在[專案根目錄](../README.md)執行 `python -m model_training.train --audit-only` 可檢查資料配對與分組。
