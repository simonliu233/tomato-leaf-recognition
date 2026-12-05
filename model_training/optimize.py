"""Sequential ResNet18 optimization using validation data only for model selection.

All candidates warm-start from the SAME original checkpoint. This is a deployment
fine-tuning experiment, separate from the original multi-seed course protocol.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import contextlib
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from model_training.checkpoint import ModelExporter
from model_training.config import CONDITIONS, Hyperparameters, Settings
from data_processing.data import SPLIT_FIELDS, attach_segmented, prepare_data, split_fingerprint
from model_training.engine import evaluate_conditions, select_device, train_model
from model_training.models import build_model
from model_training.plots import display_name, plot_run, save_figure, show_examples
from model_training.selection import selection_score
from project_paths import WEIGHTS_DIR, atomic_output, create_result_directory, installed_demo
VALIDATION_CONDITIONS = (("clean", 0), ("brightness", 0.6), ("brightness", 1.4),
                         ("blur", 2.0), ("jpeg", 30))
CLEAN_TOLERANCE = 0.005  # At most 0.5 percentage points below the original model.


@dataclass(frozen=True)
class OptimizationOptions:
    baseline: Path
    candidate_epochs: int = 8
    final_epochs: int = 16
    seed: int = 42
    device: str = "auto"
    baseline_split_manifest: Path | None = None
    plots: bool = True


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:
            stream.flush()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def policy_settings(settings, policy):
    return replace(settings, **{key: value for key, value in policy.items() if key != "augmentation"})


def checkpoint_policy(metadata):
    return dict(augmentation=metadata.get("augmentation", "basic"),
                preprocessing=metadata.get("preprocessing", "resize"),
                training_crop=metadata.get("training_crop", False),
                segmented_probability=metadata.get("segmented_probability", 0.0),
                fine_tune_layers=metadata.get("fine_tune_layers", 1))


def load_model(packet, device):
    meta = packet["metadata"]
    model = build_model(meta["architecture"], len(meta["classes"]),
                        meta["hyperparameters"]["dropout"], pretrained=False,
                        image_size=meta["image_size"])
    model.load_state_dict(packet["state_dict"], strict=True)
    return model.to(device).eval()


def measure(model, frame, names, settings, hp, device, conditions):
    if frame.empty or frame.split.nunique() != 1:
        raise ValueError("Evaluation must receive one explicit nonempty split.")
    records, clean_arrays = [], None
    evaluations, timing = evaluate_conditions(model, frame, names, "color", settings, hp,
                                               device, conditions)
    for condition, (scores, y, predictions) in zip(conditions, evaluations):
        records.append(dict(condition=condition[0], severity=condition[1], **scores))
        if condition[0] == "clean":
            clean_arrays = (y, predictions)
        print(f"  {frame.split.iloc[0]} {condition}: F1={scores['f1']:.5f} "
              f"recall={scores['recall']:.5f}", flush=True)
    print(f"  Evaluation timing (seconds): {timing}", flush=True)
    return records, clean_arrays


def is_better(candidate, incumbent, baseline_clean):
    if candidate["clean_f1"] < baseline_clean - CLEAN_TOLERANCE:
        return False
    def key(row):
        return (selection_score(row["stress_f1"], row.get("stress_recall")),
                row.get("stress_recall", -1.),
                selection_score(row["clean_f1"], row.get("clean_recall")))
    return key(candidate) > key(incumbent)


def validation_summary(records):
    clean_f1, clean_recall = records[0]["f1"], records[0]["recall"]
    stress_f1 = float(np.mean([r["f1"] for r in records[1:]]))
    stress_recall = float(np.mean([r["recall"] for r in records[1:]]))
    return dict(clean_f1=clean_f1, clean_recall=clean_recall,
                clean_selection_score=selection_score(clean_f1, clean_recall),
                stress_f1=stress_f1, stress_recall=stress_recall,
                stress_selection_score=selection_score(stress_f1, stress_recall))


def compare_plot(rows, output):
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    x = np.arange(len(frame))
    ax.bar(x-0.18, frame.clean_f1, width=0.36, label="Clean validation macro-F1")
    ax.bar(x+0.18, frame.stress_f1, width=0.36, label="Mean stress validation macro-F1")
    ax.plot(x, frame.clean_recall, "o--", label="Clean validation macro-recall")
    ax.plot(x, frame.stress_recall, "o--", label="Mean stress validation macro-recall")
    ax.plot(x, frame.stress_selection_score, "s-", label="Stress selection score (mean F1 / recall)")
    ax.set_xticks(x, frame.stage, rotation=30, ha="right")
    ax.set(ylim=(0, 1.02), ylabel="Macro-F1", title="Sequential optimization (validation only)")
    ax.legend()
    save_figure(fig, output)


def save_test_details(y, predictions, names, output, role, plots):
    from sklearn.metrics import classification_report
    report = classification_report(y, predictions, labels=np.arange(len(names)),
                                   target_names=names, output_dict=True, zero_division=0)
    write_json(output/f"{role}_classification_report.json", report)
    pd.DataFrame({name: report[name] for name in names}).T.to_csv(output/f"{role}_per_class.csv")
    if not plots:
        return
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    matrix = confusion_matrix(y, predictions, labels=np.arange(len(names)))
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=[display_name(name) for name in names]).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45, values_format="d")
    ax.set_title(f"Held-out clean test / {role}")
    save_figure(fig, output/f"{role}_test_confusion.png")


def write_report(output):
    """Summarize already-frozen validation selection and the final test evaluation."""
    output = Path(output)
    status = json.loads((output/"status.json").read_text(encoding="utf-8"))
    if status["status"] != "complete":
        raise ValueError("Wait for final test evaluation before writing the report.")
    selection = json.loads((output/"frozen_selection.json").read_text(encoding="utf-8"))
    protocol = json.loads((output/"protocol.json").read_text(encoding="utf-8"))
    stages = pd.read_csv(output/"optimization_summary.csv")
    stages["selected_final"] = stages.stage.eq(selection["stage"])
    stages.to_csv(output/"optimization_summary.csv", index=False)
    baseline = json.loads((output/"baseline_test.json").read_text(encoding="utf-8"))
    selected = json.loads((output/"selected_test.json").read_text(encoding="utf-8"))
    lines = ["# Optimization results", "", f"Selected candidate: **{selection['stage']}**", "",
             "All candidates warm-started from the same original RGB ResNet18 checkpoint.",
             f"Fine-tuning seed: {protocol['seed']}. Selection was frozen before final test evaluation.",
             "", "## Validation comparisons", "",
             "| Candidate | Clean F1 | Clean recall | Stress F1 | Stress recall | Stress selection score | Epochs run | Final selection |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in stages.itertuples():
        epochs = "reference" if pd.isna(row.epochs_run) else str(int(row.epochs_run))
        lines.append(f"| {row.stage} | {row.clean_f1:.5f} | {row.clean_recall:.5f} | "
                     f"{row.stress_f1:.5f} | {row.stress_recall:.5f} | {row.stress_selection_score:.5f} | {epochs} | "
                     f"{'selected' if row.selected_final else ''} |")
    lines += ["", "Stress selection uses brightness 0.6/1.4, blur 2 and JPEG quality 30.",
              "Selection score = 0.5 * macro-F1 + 0.5 * macro-recall (validation only).",
              "The clean macro-F1 gate allows at most 0.005 below the original model.",
              "", "## Held-out clean test", "", "| Metric | Original | Selected |",
              "|---|---:|---:|"]
    for metric in ("accuracy", "precision", "recall", "f1"):
        lines.append(f"| {metric} | {baseline[0][metric]:.5f} | {selected[0][metric]:.5f} |")
    lines += ["", "Precision, recall and F1 are macro averages.", "", "## Held-out stress tests", "",
              "| Condition | Severity | Original macro-F1 | Selected macro-F1 |",
              "|---|---:|---:|---:|"]
    for old, new in zip(baseline[1:], selected[1:]):
        if (old["condition"], old["severity"]) != (new["condition"], new["severity"]):
            raise ValueError("Mismatched test conditions")
        lines.append(f"| {old['condition']} | {old['severity']} | {old['f1']:.5f} | {new['f1']:.5f} |")
    lines += ["", "## Artifacts and limits", "",
              f"- Selected checkpoint: `{selection['best_checkpoint']}`; the original baseline checkpoint was preserved.",
              f"- All per-stage checkpoints: `{selection['checkpoint_directory']}`.",
              "- `optimization_comparison.png`: validation comparison plot.",
              "- Per-stage checkpoint, validation PNG/JSON and history CSV files are retained.",
              "- `split_manifest.csv` records the same physical-leaf grouping for all variants.",
              "- This is one continued-training seed, not an independent multi-seed course experiment.",
              "- Synthetic stress-test improvement does not establish Google-image or field accuracy.",
              "- The three previously inspected web images did not enter training or model selection.", ""]
    path = output/"optimization_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def prepare_baseline(options, settings, prepared=None):
    with options.baseline.open("rb") as stream:
        baseline_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        packet = torch.load(stream, map_location="cpu", weights_only=True)
    meta = packet["metadata"]
    if meta["architecture"] != "resnet18" or meta["representation"] != "color":
        raise ValueError("This optimization protocol requires an RGB ResNet18 baseline.")
    base = replace(settings, seeds=(options.seed,), image_size=meta["image_size"],
                   split_seed=meta["split_seed"], class_balance=meta.get("class_balance", False),
                   backbone_lr_factor=meta.get("backbone_lr_factor", settings.backbone_lr_factor),
                   warmup_epochs=0, patience=4, epochs=options.candidate_epochs)
    frame, names = prepared if prepared is not None else prepare_data(base, meta["classes"])
    if names != meta["classes"]:
        raise ValueError("Baseline class order differs from the audited data.")
    if frame.groupby("leaf_id").split.nunique().max() != 1:
        raise ValueError("Physical-leaf leakage detected.")
    expected = meta.get("split_sha256")
    if expected is None:
        legacy_manifest = options.baseline_split_manifest or options.baseline.with_suffix(".split.csv")
        if not legacy_manifest.is_file():
            raise ValueError("Legacy baseline has no split fingerprint. Supply its original "
                             "split manifest with --baseline-split-manifest.")
        expected = split_fingerprint(pd.read_csv(legacy_manifest, dtype=str, keep_default_na=False))
    actual = split_fingerprint(frame)
    if expected != actual:
        raise ValueError("The audited split differs from the baseline training split.")
    return packet, base, frame, names, baseline_hash, actual


def execute(options, settings, output, prepared=None, checkpoint_dir=None):
    packet, base, frame, names, baseline_hash, split_sha256 = prepare_baseline(options, settings, prepared)
    device = select_device(options.device)
    meta = packet["metadata"]
    validation = frame[frame.split.eq("val")].reset_index(drop=True)
    manifest = frame[list(SPLIT_FIELDS)].sort_values("image_id")
    manifest.to_csv(output/"split_manifest.csv", index=False)
    protocol = dict(seed=options.seed, initial_checkpoint=str(options.baseline.resolve()),
                    initial_checkpoint_sha256=baseline_hash, split_manifest_sha256=split_sha256,
                    candidate_epochs=options.candidate_epochs, final_epochs=options.final_epochs,
                    selection="Highest mean stress validation (0.5 * macro-F1 + 0.5 * macro-recall), subject to clean-F1 gate",
                    clean_tolerance=CLEAN_TOLERANCE, validation_conditions=VALIDATION_CONDITIONS,
                    source="Existing PlantVillage images only; no Google-image training or selection",
                    initialization="Every candidate starts from the same original checkpoint",
                    scope="Single-seed deployment fine-tuning; not the original multi-seed study")
    write_json(output/"protocol.json", protocol)
    rows = []
    # Keep binary weights outside code/results; result folders retain metrics and plots.
    checkpoint_dir = checkpoint_dir or WEIGHTS_DIR / "runs" / output.name
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    baseline_path = checkpoint_dir/"00_original.pt"
    torch.save(packet, baseline_path)
    source_policy = checkpoint_policy(meta)
    source_settings = policy_settings(base, source_policy)
    hp_original = Hyperparameters(**meta["hyperparameters"])
    model = load_model(packet, device)
    records, _ = measure(model, validation, names, source_settings, hp_original, device,
                          VALIDATION_CONDITIONS)
    best = dict(stage="00_original", **validation_summary(records),
                path=str(baseline_path), policy=source_policy, lr=hp_original.lr)
    baseline_clean = best["clean_f1"]
    rows.append(dict(**best, accepted=True))
    write_json(output/"00_original_validation.json", records)
    pd.DataFrame(rows).to_csv(output/"optimization_summary.csv", index=False)
    del model
    if device.type == "cuda": torch.cuda.empty_cache()
    # Small learning rates preserve the already learned disease features.
    hp_base = replace(hp_original, lr=1e-4)

    candidate_frame = frame

    def candidate(stage, policy, hp, epochs):
        nonlocal best
        settings = replace(policy_settings(base, policy), epochs=epochs)
        print(f"\n=== {stage}: {policy}; lr={hp.lr}; epochs={epochs} ===", flush=True)
        model, history, info = train_model(candidate_frame, names, "color", "resnet18",
                                           policy["augmentation"], hp, settings, options.seed,
                                           device, initial_state=packet["state_dict"])
        records, (y, predictions) = measure(model, validation, names, settings, hp,
                                             device, VALIDATION_CONDITIONS)
        path = checkpoint_dir/f"{stage}.pt"
        ModelExporter(path, split_sha256).consider(model, names, "resnet18", "color",
                                                   policy["augmentation"], options.seed,
                                                   hp, settings, info)
        row = dict(stage=stage, **validation_summary(records),
                   path=str(path), policy=policy.copy(), lr=hp.lr)
        accepted = is_better(row, best, baseline_clean)
        rows.append(dict(**row, accepted=accepted, epochs_run=len(history)))
        if accepted:
            best = row
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved["metadata"].update(validation_stress_macro_f1=row["stress_f1"],
                                  validation_stress_macro_recall=row["stress_recall"],
                                  validation_stress_selection_score=row["stress_selection_score"],
                                  initial_checkpoint_sha256=baseline_hash,
                                  optimization_stage=stage, optimization_seed=options.seed,
                                  training_epochs=len(history))
        with atomic_output(path) as temporary:
            torch.save(saved, temporary)
        pd.DataFrame(history).to_csv(output/f"{stage}_history.csv", index=False)
        write_json(output/f"{stage}_validation.json", records)
        pd.DataFrame(rows).to_csv(output/"optimization_summary.csv", index=False)
        write_json(output/"current_selection.json", best)
        if options.plots:
            plot_run(history, confusion_matrix(y, predictions, labels=np.arange(len(names))), names,
                     f"Validation / {stage}", output/f"{stage}_validation.png", split_name="validation")
            compare_plot(rows, output/"optimization_comparison.png")
        print(f"Accepted={accepted}; selected={best['stage']}; clean={row['clean_f1']:.5f}; "
              f"stress={row['stress_f1']:.5f}; stress_recall={row['stress_recall']:.5f}; "
              f"selection_score={row['stress_selection_score']:.5f}", flush=True)
        del model
        if device.type == "cuda": torch.cuda.empty_cache()

    if source_policy["segmented_probability"]:
        candidate_frame = attach_segmented(frame, base.segmented, require_all=False)
    candidate("01_continue_basic", source_policy.copy(), hp_base, options.candidate_epochs)
    policy = dict(best["policy"], augmentation="robust")
    candidate("02_robust", policy, hp_base, options.candidate_epochs)
    policy = dict(best["policy"], preprocessing="letterbox", training_crop=True)
    candidate("03_crop_letterbox", policy, hp_base, options.candidate_epochs)
    try:
        if "segmented" not in candidate_frame:
            candidate_frame = attach_segmented(frame, base.segmented, require_all=False)
        if candidate_frame.segmented.eq(candidate_frame.color).all():
            raise FileNotFoundError(f"No matching segmented images in {base.segmented}")
    except FileNotFoundError as error:
        protocol["skipped_stages"] = {"04_segmented_mix": str(error)}
        write_json(output/"protocol.json", protocol)
        print(f"Skipping segmented-image candidate: {error}", flush=True)
    else:
        candidate("04_segmented_mix", dict(best["policy"], segmented_probability=0.35),
                  hp_base, options.candidate_epochs)
    policy = dict(best["policy"], fine_tune_layers=2)
    candidate("05_deeper_finetune", policy, hp_base, options.candidate_epochs)
    # Keep preprocessing and augmentation fixed during the learning-rate trials.
    tuning_policy = best["policy"].copy()
    for label, lr in (("06_lr_3e-5", 3e-5), ("07_lr_3e-4", 3e-4)):
        candidate(label, tuning_policy.copy(), replace(hp_base, lr=lr), options.candidate_epochs)
    candidate("08_longer_training", best["policy"].copy(), replace(hp_base, lr=best["lr"]),
              options.final_epochs)
    # Freeze selection BEFORE reading test predictions. Test outcomes never change this choice.
    best["checkpoint_directory"] = str(checkpoint_dir)
    best["best_checkpoint"] = str(checkpoint_dir / "best_model.pt")
    write_json(output/"frozen_selection.json", best)
    best_path = checkpoint_dir / "best_model.pt"
    chosen = torch.load(best["path"], map_location="cpu", weights_only=True)
    chosen["metadata"].update(optimization_selected_by=protocol["selection"],
                              validation_clean_floor=baseline_clean-CLEAN_TOLERANCE,
                              optimization_seed=options.seed, split_sha256=split_sha256)
    with atomic_output(best_path) as temporary:
        torch.save(chosen, temporary)
    write_json(output/"status.json", dict(status="selection_complete", selected=best["stage"]))
    test = frame[frame.split.eq("test")].reset_index(drop=True)
    reports = {}
    for role, path in (("baseline", baseline_path), ("selected", best_path)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        settings = policy_settings(base, checkpoint_policy(checkpoint["metadata"]))
        hp = Hyperparameters(**checkpoint["metadata"]["hyperparameters"])
        model = load_model(checkpoint, device)
        records, (y, predictions) = measure(model, test, names, settings, hp, device, CONDITIONS)
        save_test_details(y, predictions, names, output, role, options.plots)
        reports[role] = records
        write_json(output/f"{role}_test.json", records)
        if options.plots:
            show_examples(test, names, y, predictions, "color", output/f"{role}_test_errors.png")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    # The original baseline stays intact. This candidate can be selected explicitly.
    destination = WEIGHTS_DIR/"model_optimized.pt"
    with atomic_output(destination) as temporary:
        shutil.copyfile(best_path, temporary)
    write_json(output/"status.json", dict(status="complete", selected=best["stage"],
                                          candidate_checkpoint=str(destination), test=reports))
    write_report(output)
    print(f"\nCOMPLETE. Selected: {best['stage']}; exported checkpoint: {destination}", flush=True)
    print(f"All artifacts: {output}", flush=True)
    return best


def run_optimization(options, settings, output, prepared=None, checkpoint_dir=None):
    output.mkdir(parents=True, exist_ok=True)
    with (output/"optimization.log").open("w", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print(f"Optimization output: {output}", flush=True)
            try:
                return execute(options, settings, output, prepared, checkpoint_dir)
            except BaseException as error:
                write_json(output/"status.json", dict(status="interrupted", error=str(error),
                                                       error_type=type(error).__name__))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Settings()
    baseline = WEIGHTS_DIR/"model_full.pt"
    demo = installed_demo() if not baseline.is_file() else None
    parser.add_argument("--baseline", type=Path, default=demo / baseline.name if demo else baseline)
    parser.add_argument("--baseline-split-manifest", type=Path,
                        help="Original split manifest for a legacy checkpoint without a split fingerprint")
    parser.add_argument("--candidate-epochs", type=int, default=8)
    parser.add_argument("--final-epochs", type=int, default=16)
    for field in ("color", "grayscale", "leaf_map", "segmented"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, default=getattr(defaults, field))
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--eval-workers", type=int, default=defaults.eval_workers)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--audit-only", action="store_true",
                        help="Check the baseline and dataset without fine-tuning or saving results")
    args = parser.parse_args()
    if min(args.candidate_epochs, args.final_epochs) < 1 or min(args.workers, args.eval_workers) < 0:
        parser.error("Epoch budgets must be positive and worker counts nonnegative")
    settings = replace(defaults, color=args.color, grayscale=args.grayscale, leaf_map=args.leaf_map,
                       segmented=args.segmented, workers=args.workers, eval_workers=args.eval_workers,
                       amp=not args.no_amp)
    options = OptimizationOptions(args.baseline, args.candidate_epochs, args.final_epochs,
                                  args.seed, args.device, args.baseline_split_manifest, not args.no_plots)
    if args.audit_only:
        packet, base, frame, names, _, _ = prepare_baseline(options, settings)
        device = select_device(args.device)
        model = load_model(packet, device)
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, base.image_size, base.image_size, device=device))
        if logits.shape != (1, len(names)) or not torch.isfinite(logits).all():
            raise ValueError("Invalid baseline model output.")
        print(f"Optimization audit passed: {len(frame)} images; {len(names)} classes; baseline={args.baseline}", flush=True)
        return
    run_optimization(options, settings, create_result_directory())


if __name__ == "__main__":
    main()
