"""Run paired experiments and optionally export a validation-selected model."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from project_paths import TRAINING_RESULTS_DIR, WEIGHTS_DIR

import pandas as pd
import torch

from model_training.config import CONDITIONS, TRIALS, Hyperparameters, Settings
from data_processing.data import prepare_data
from model_training.engine import detailed_results, evaluate, inference_cost, recall_diagnostics, select_device, train_model
from model_training.plots import plot_class_recall, plot_robustness, plot_run, show_examples
from model_training.checkpoint import ModelExporter
from model_training.selection import SELECTION_POLICY, selection_score, validation_key


def create_result_directory(root=None):
    """Allocate a dated folder at run start; keep previous runs on the same day."""
    root = Path(root) if root is not None else TRAINING_RESULTS_DIR
    date = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    name = date
    index = 1
    while True:
        path = root / (name if index == 1 else f"{name}_{index}")
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            index += 1
        else:
            return path


def tune(frame, names, model_name, settings, device):
    rows = []
    print(f"\nValidation-only tuning: {model_name}, color, training seed=42")
    for index, hp in enumerate(TRIALS):
        print(f"  Starting trial {index}: {asdict(hp)}", flush=True)
        model, _, info = train_model(frame, names, "color", model_name, "basic", hp,
                                      settings, 42, device, epochs=settings.tune_epochs)
        rows.append(dict(trial=index, **asdict(hp), val_macro_f1=info["best_val_f1"],
                         val_selection_score=selection_score(info["best_val_f1"], info["best_val_recall"]),
                         val_macro_recall=info["best_val_recall"], val_loss=info["best_val_loss"]))
        del model
        print(f"  trial {index}: {rows[-1]}", flush=True)
    table = pd.DataFrame(rows)
    # The same selected hyperparameters are reused for both representations and all seeds.
    best_index = max(table.index, key=lambda i: validation_key(
        table.loc[i, "val_macro_f1"], table.loc[i, "val_macro_recall"], table.loc[i, "val_loss"]))
    table["selected"] = table.index == best_index
    return TRIALS[best_index], table.assign(model=model_name)


def run_experiment(frame, names, representation, model_name, augmentation, seed,
                   hp, settings, device, plots=True, conditions=CONDITIONS, exporter=None, output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else None
    if plots:
        output_dir = output_dir if output_dir is not None else create_result_directory()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{representation}_{model_name}_{augmentation}_seed-{seed}"
    title = f"{representation} / {model_name} / {augmentation} / seed={seed}"
    print(f"\n{'=' * 70}\n{title}\nHyperparameters: {asdict(hp)}", flush=True)
    model, history, info = train_model(frame, names, representation, model_name, augmentation,
                                        hp, settings, seed, device)
    if exporter is not None:
        exporter.consider(model, names, model_name, representation, augmentation, seed, hp, settings, info)
    validation_recall = info["best_val_per_class_recall"]
    print("Selected-epoch validation recall by class:")
    print(pd.DataFrame(validation_recall).to_string(index=False))
    print("Selected-epoch validation disease screening:", info["best_val_diagnostics"], flush=True)
    per_class_rows = [dict(split="val", condition="clean", severity=0, **row) for row in validation_recall]
    scalar_info = {key: value for key, value in info.items()
                   if key not in {"best_val_diagnostics", "best_val_per_class_recall"}}
    if output_dir is not None:
        pd.DataFrame(history).to_csv(output_dir / f"{prefix}_history.csv", index=False)
        (output_dir / f"{prefix}_validation.json").write_text(
            json.dumps(dict(selection_policy=SELECTION_POLICY, **info), indent=2, allow_nan=False),
            encoding="utf-8")
    test = frame[frame.split == "test"].reset_index(drop=True)
    records = []
    prediction_tables = []
    clean_f1 = None
    latency = inference_cost(model, settings.image_size, device, settings.amp and device.type == "cuda")
    for condition in conditions:
        scores, y, predictions = evaluate(model, test, names, representation, settings, hp,
                                           seed, device, condition)
        _, class_recall = recall_diagnostics(y, predictions, names)
        per_class_rows.extend(dict(split="test", condition=condition[0], severity=condition[1], **row)
                              for row in class_recall)
        if output_dir is not None:
            prediction_tables.append(pd.DataFrame(dict(image_id=test.image_id.to_numpy(),
                                                       true_label=y, predicted_label=predictions,
                                                       condition=condition[0], severity=condition[1])))
        if condition[0] == "clean":
            clean_f1 = scores["f1"]
            print("Clean test metrics (precision/recall/F1 are MACRO):", scores)
            matrix = detailed_results(y, predictions, names)
            if plots:
                plot_run(history, matrix, names, title, output_dir / f"{prefix}_training.png")
                plot_class_recall(validation_recall, class_recall, title,
                                  output_dir / f"{prefix}_recall.png")
                # Predetermine the example seed; never choose examples from the best test run.
                if seed == settings.seeds[0]:
                    show_examples(test, names, y, predictions, representation,
                                  output_dir / f"{prefix}_errors.png")
        if clean_f1 is None:
            raise ValueError("The clean condition must be evaluated first.")
        records.append(dict(representation=representation, model=model_name,
                            augmentation=augmentation, seed=seed, condition=condition[0],
                            severity=condition[1], **scores, f1_drop=clean_f1-scores["f1"],
                            **scalar_info, inference_ms_batch1=latency))
        if condition[0] != "clean":
            print(f"  {condition[0]}={condition[1]}: macro_f1={scores['f1']:.4f} "
                  f"macro_recall={scores['recall']:.4f} "
                  f"diseased_as_healthy={scores['disease_predicted_healthy']}/{scores['disease_support']} "
                  f"drop={clean_f1-scores['f1']:.4f}", flush=True)
    if output_dir is not None:
        pd.DataFrame(per_class_rows).to_csv(output_dir / f"{prefix}_class_recall.csv", index=False)
        pd.concat(prediction_tables, ignore_index=True).to_csv(
            output_dir / f"{prefix}_test_predictions.csv", index=False)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records, history


def summarize(results):
    clean = results[results.condition == "clean"]
    grouping = ["representation", "model", "augmentation"]
    columns = ["accuracy", "precision", "recall", "f1", "min_disease_recall",
               "disease_detection_recall", "disease_miss_rate", "train_seconds", "inference_ms_batch1"]
    print("\nAll clean-test runs (macro Precision / Recall / F1):")
    print(clean[grouping + ["seed"] + columns + ["best_epoch", "parameters"]].to_string(index=False))
    print("\nClean-test mean and SAMPLE standard deviation (ddof=1):")
    print(clean.groupby(grouping)[columns].agg(["mean", "std"]).to_string())
    print("\nRobustness: macro-F1, macro-recall, disease miss rate and F1 drop:")
    print(results.groupby(grouping + ["condition", "severity"])[["f1", "recall", "disease_miss_rate", "f1_drop"]]
          .agg(["mean", "std"]).to_string())
    print("\nRGB minus grayscale macro-F1, paired by model / augmentation / training seed:")
    paired = clean.pivot(index=["model", "augmentation", "seed"], columns="representation", values="f1")
    if {"color", "grayscale"}.issubset(paired.columns):
        paired["color_minus_grayscale"] = paired.color - paired.grayscale
        print(paired.to_string())
    print("\nSynthetic perturbations do not establish real-field generalization. "
          "Discuss segmentation, background, cameras, disease stages and metadata exclusions in the report.")


def parse_args():
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", type=Path, default=defaults.color)
    parser.add_argument("--grayscale", type=Path, default=defaults.grayscale)
    parser.add_argument("--leaf-map", type=Path, default=defaults.leaf_map)
    parser.add_argument("--classes", nargs="+", help="Exact Tomato___... folder names; default: all usable tomato classes")
    parser.add_argument("--models", nargs="+", choices=["cnn", "resnet18"], default=["cnn", "resnet18"])
    parser.add_argument("--representations", nargs="+", choices=["color", "grayscale"], default=["color", "grayscale"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(defaults.seeds))
    parser.add_argument("--augmentations", nargs="+", choices=["basic", "robust"], default=["basic"],
                        help="Add robust for a light/quality augmentation ablation (24 runs with defaults)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--tune-epochs", type=int, default=defaults.tune_epochs)
    parser.add_argument("--warmup-epochs", type=int, default=defaults.warmup_epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--split-seed", type=int, default=defaults.split_seed)
    parser.add_argument("--class-balance", action="store_true", help="Inverse-frequency loss weights from TRAIN only")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-tune", action="store_true", help="Skip tuning for diagnostics; keep tuning for submission")
    parser.add_argument("--no-plots", action="store_true", help="Do not generate or save visualization images")
    parser.add_argument("--audit-only", action="store_true", help="Check metadata and splits without training")
    parser.add_argument("--export-model", type=Path, nargs="?", const=WEIGHTS_DIR / "trained_model.pt", metavar="PATH",
                        help="Export best validation F1/recall model; without PATH saves to weights/trained_model.pt")
    args = parser.parse_args()
    if min(args.epochs, args.tune_epochs, args.patience) < 1 or args.workers < 0:
        parser.error("epochs/tune-epochs/patience must be positive and workers >= 0")
    if args.image_size < 56 or args.image_size % 28:
        parser.error("image-size must be a multiple of 28 and at least 56 (default 224)")
    if args.warmup_epochs < 0 or (not args.audit_only and "resnet18" in args.models
                                and min(args.epochs, args.tune_epochs) <= args.warmup_epochs):
        parser.error("ResNet epoch budgets must exceed warmup-epochs so fine-tuning actually runs")
    for values in (args.seeds, args.models, args.representations, args.augmentations):
        if len(values) != len(set(values)):
            parser.error("Duplicate seeds/models/representations/augmentations are not allowed")
    fields = ("color", "grayscale", "leaf_map", "epochs", "tune_epochs", "warmup_epochs",
              "patience", "workers", "image_size", "split_seed", "class_balance")
    settings = replace(defaults, **{key: getattr(args, key) for key in fields},
                       seeds=tuple(args.seeds), amp=not args.no_amp)
    return args, settings


def main():
    args, settings = parse_args()
    print("Settings:", asdict(settings))
    frame, names = prepare_data(settings, args.classes)
    if args.audit_only:
        return frame
    device = select_device(args.device)
    output_dir = create_result_directory()
    print(f"Training results will be saved to: {output_dir}", flush=True)
    frame[["image_id", "leaf_id", "class", "label", "split"]].to_csv(
        output_dir / "split_manifest.csv", index=False)
    (output_dir / "protocol.json").write_text(json.dumps(
        dict(selection_policy=SELECTION_POLICY, selection_formula="0.5 * val_macro_f1 + 0.5 * val_macro_recall",
             classes=names, settings=asdict(settings),
             models=args.models, representations=args.representations, augmentations=args.augmentations,
             tuning=not args.no_tune, conditions=CONDITIONS,
             disease_miss_rate_definition="true diseased predicted healthy / all true diseased",
             recall_scope="Image-level rates; physical leaves are grouped before splitting"),
        default=str, indent=2, allow_nan=False), encoding="utf-8")
    hyperparameters, tuning = {}, []
    # Finish ALL tuning before inspecting ANY test results.
    for name in args.models:
        hp, table = (Hyperparameters(), pd.DataFrame()) if args.no_tune else tune(frame, names, name, settings, device)
        hyperparameters[name] = hp
        tuning.append(table)
    if not args.no_tune:
        pd.concat(tuning, ignore_index=True).to_csv(output_dir / "tuning.csv", index=False)
    results, histories = [], {}
    exporter = ModelExporter(args.export_model) if args.export_model else None
    from itertools import product

    for representation, name, augmentation, seed in product(
            args.representations, args.models, args.augmentations, settings.seeds):
        records, history = run_experiment(frame, names, representation, name, augmentation, seed,
                                           hyperparameters[name], settings, device, plots=not args.no_plots,
                                           exporter=exporter, output_dir=output_dir)
        results.extend(records)
        histories[(representation, name, augmentation, seed)] = history
        pd.DataFrame(results).to_csv(output_dir / "metrics.csv", index=False)
    results = pd.DataFrame(results)
    summarize(results)
    if not args.no_plots:
        plot_robustness(results, output_dir / "robustness.png")
    print(f"Training results saved to: {output_dir}", flush=True)
    return results, histories, tuning


if __name__ == "__main__":
    # Required for Windows DataLoader workers; importing this module never starts training.
    main()
