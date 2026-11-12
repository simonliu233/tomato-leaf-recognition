# Leaf Lab

Leaf Lab is a COMP7015 project that compares tomato leaf classifiers and demonstrates a trained model in a local web app.

## Requirements

- Python 3.11 or later and a web browser.
- PyTorch, torchvision, Pillow, NumPy, pandas, scikit-learn, and Matplotlib. [Dependency versions](requirements.txt)
- The bundled checkpoints `weights/model_full.pt` and `weights/input_guard.pt`. The demo runs on CPU by default.

For a fresh Windows setup, run these commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the demo

1. Double-click `start_demo.cmd` and wait for the models to load.
2. Open [Leaf Lab](http://127.0.0.1:8000) in your browser.
3. Upload a JPG, PNG, or WebP image up to 10 MB. Click **Analyze** (shown as **開始分析**) to see the ranked predictions.

Press `Ctrl+C` in the terminal to stop the server.

## How it works

The training pipeline compares a custom CNN and an ImageNet-pretrained ResNet18 on paired color and grayscale PlantVillage images. Photos of the same leaf stay in the same split. The training script selects checkpoints by averaging validation macro-F1 and macro-recall. [Model report](docs/model-report.md)

A separate model screens uploads for tomato leaves. The app preprocesses accepted images using the classifier checkpoint's settings and ranks the supported classes, including healthy leaves, by softmax score.

## Retrain the classifier 

Training uses `color/`, `grayscale/`, and `leaf-map.json` under `data/plantvillage/`. Run this command from the project root.

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model
```

Training saves metrics to `results/` and exports `weights/trained_model.pt`. The demo automatically loads the newest classifier checkpoint.

## Note

Use a clear photo of a single tomato leaf. Field photos and conditions outside the trained classes can produce misleading scores.
