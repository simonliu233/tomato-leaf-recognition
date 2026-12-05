# 番茄葉片識別

Leaf Lab is a COMP7015 group project. It compares tomato leaf disease classifiers on PlantVillage and provides a local web demo with a separate tomato-leaf input check.

## Install

The tested CPU setup uses Python 3.14. Run these commands from the project root in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -B install_dependencies.py --cpu --constraints constraints-cpu.txt
```

For an NVIDIA GPU, run `install_dependencies.py` without the CPU options to select a compatible PyTorch build. [Dependency settings](requirements.txt)

## Start the demo

Download `leaf-lab-demo-2026-11-01.zip` and its matching `.sha256` file and save both in `dist/` at the project root. The bundle contains the trained classifier, input guard, release metadata and four held-out images. [GitHub demo release](https://github.com/simonliu233/tomato-leaf-recognition/releases/tag/demo-2026-11-01) · [Bundle build instructions](web_visualization/README.md#打包與驗證)

```powershell
.\.venv\Scripts\python.exe -B -m demo_assets install .\dist\leaf-lab-demo-2026-11-01.zip
.\start_demo.cmd
```

Open [the local demo](http://127.0.0.1:8000), upload an image and click **開始分析**. The launcher pins the installed demo version and uses CPU by default. Press Ctrl+C to stop.

Use the standard server command to automatically load recent checkpoints from `weights/`. The installed demo supplies fallback weights when those files are absent. [Website settings](web_visualization/README.md)

```powershell
.\.venv\Scripts\python.exe -B -m web_visualization.server
```

## Train and optimize the classifier

Copy PlantVillage's `raw/color/` and `raw/grayscale/` to `data/plantvillage/color/` and `data/plantvillage/grayscale/`, preserving their class folders. Copy `leaf_grouping/leaf-map.json` to `data/plantvillage/leaf-map.json`. You can also copy `raw/segmented/` to `data/plantvillage/segmented/` for advanced fine-tuning. The training commands also accept `--color`, `--grayscale`, `--leaf-map` and `--segmented` paths. [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset)

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train --audit-only
.\.venv\Scripts\python.exe -B -m model_training.train --device auto --export-model --optimize
```

The dataset audit groups photos by physical leaf and verifies the stratified split. `--export-model` publishes the validation-selected checkpoint as `weights/trained_model.pt`. The optional `--optimize` takes the best color ResNet18 from this run into advanced fine-tuning and publishes `weights/model_optimized.pt` after validation selection and held-out evaluation. Omit that option for the coursework comparison alone. Results, the split manifest and evaluation timings go to `results/`. [Training details](model_training/README.md)

## Retrain the input guard

Place the official Caltech-101 archive in `data/caltech101/`. The guard can use cached ImageNet weights, the installed demo's guard backbone, or a trusted file passed with `--backbone-weights`. The guard release records the manifest used for its examples. [Caltech-101 dataset](https://data.caltech.edu/records/mzrjq-6wc02)

```powershell
.\.venv\Scripts\python.exe -B -m model_training.train_input_guard --device auto
```

## Test

The first command runs the unit suite with no external datasets or trained checkpoints. The second runs real model and local HTTP checks against the installed release.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -v
.\.venv\Scripts\python.exe -B -m unittest web_visualization.tests.release_checks -v
```

Leaf Lab accepts single-frame JPEG, PNG and WebP images up to 10 MiB and 24 megapixels. Each dimension must be at least 32 pixels. The trained classes and accuracy measurements cover the dataset and conditions specified in each run's results.
