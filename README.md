# Leaf Lab

Leaf Lab is a COMP7015 project that compares tomato leaf disease classifiers on PlantVillage and serves predictions in a local web demo.

## Setup

Use Python 3.11 or later and a web browser. The project uses PyTorch, torchvision, Pillow, NumPy, pandas, scikit-learn, and Matplotlib. [Dependency versions](requirements.txt)

Run these commands from the project root in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe install_dependencies.py
```

The installer selects a PyTorch build for the CPU or a compatible NVIDIA GPU. Pass `--cpu` to force the CPU build.

## Run the web demo

Place `input_guard.pt` and a compatible classifier checkpoint in `weights/`. By default, the demo loads the most recently modified file among `model_full.pt`, `model_optimized.pt`, and `trained_model.pt`. Pass `--checkpoint PATH` to select a specific classifier.

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server
```

Open the [local demo](http://127.0.0.1:8000), upload an image, and click **Analyze** (`開始分析`). The demo uses the CPU by default. Press `Ctrl+C` in the terminal to stop it.

## Retrain the models

Copy PlantVillage's `raw/color/` and `raw/grayscale/` folders and its `leaf-map.json` into `data/plantvillage/`. Keep the class folders inside each image directory. [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset)

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --audit-only
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model
```

The audit checks image pairing and splits. Training writes metrics and plots to `results/` and exports `weights/trained_model.pt`. With `--device auto`, training uses CUDA when available.

To build `weights/input_guard.pt`, put `caltech-101.zip` in `data/caltech101/` and run the command below after ResNet18 training has cached the ImageNet weights. For a local copy of those weights, pass `--backbone-weights PATH`. [Caltech-101 dataset](https://data.caltech.edu/records/mzrjq-6wc02)

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train_input_guard --device auto
```

## How it works

1. The pipeline pairs color and grayscale images and uses `leaf-map.json` to keep photos of the same physical leaf together in a class-stratified 70/15/15 train, validation, and test split.
2. It compares a custom three-block CNN with an ImageNet-pretrained ResNet18. It selects the classifier checkpoint by the mean of validation macro-F1 and macro-recall.
3. A separate input guard screens uploads for tomato leaves. For accepted images, the app uses the classifier checkpoint's preprocessing settings and ranks the supported classes, including healthy leaves, by softmax score.

## Notes

- Use a clear photo of one tomato leaf. The demo accepts single-frame JPG, PNG, and WebP images up to 10 MiB and 24 megapixels, with both sides at least 32 pixels.
- The guard and classifier can make mistakes. Field photos and conditions outside the trained classes can receive high scores for the wrong class.
