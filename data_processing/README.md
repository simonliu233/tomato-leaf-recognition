# 資料處理程式

- `data.py`：彩色／灰階配對、實體葉片分組、Dataset 與 DataLoader。
- `preprocessing.py`：訓練、評估及網站共用的影像處理。

資料預設位於根目錄 `data/plantvillage/` 和 `data/caltech101/`，亦可在命令列指定資料路徑。切分指紋涵蓋影像、實體葉片、類別與切分，搬動資料時可沿用原有指紋。

在[專案根目錄](../README.md)執行 `python -m model_training.train --audit-only` 可檢查資料配對與分組。
