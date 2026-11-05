"""Save training visualizations as PNG files without opening GUI windows."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def save_figure(fig, output_path):
    """Write one figure and release it immediately, including on save failure."""
    output_path = Path(output_path)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"Saved figure: {output_path}", flush=True)
    return output_path


def display_name(name):
    name = name.split("___", 1)[-1]
    name = name.replace("Spider_mites Two-spotted_spider_mite", "Spider mites")
    name = name.replace("Tomato_Yellow_Leaf_Curl_Virus", "Yellow leaf curl")
    return name.replace("_", " ")


def plot_run(history, matrix, names, title, output_path, split_name="test"):
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), layout="constrained")
    history = pd.DataFrame(history)
    axes[0].plot(history.epoch, history.train_loss, marker=".", label="Train")
    axes[0].plot(history.epoch, history.val_loss, marker=".", label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss curves")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    short_names = [display_name(name) for name in names]
    ConfusionMatrixDisplay(matrix, display_labels=short_names).plot(
        ax=axes[1], cmap="Blues", colorbar=False, xticks_rotation=45, values_format="d")
    axes[1].tick_params(labelsize=8)
    axes[1].set_title(f"Clean {split_name} confusion matrix")
    axes[2].plot(history.epoch, history.f1, marker=".", label="Validation macro-F1")
    axes[2].plot(history.epoch, history.recall, marker=".", label="Validation macro-recall")
    if "selection_score" in history:
        axes[2].plot(history.epoch, history.selection_score, linestyle="--", label="Mean F1 / recall (selection)")
    axes[2].set(xlabel="Epoch", ylabel="Score", ylim=(0, 1.02), title="Validation selection metrics")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    fig.suptitle(title)
    return save_figure(fig, output_path)


def plot_class_recall(validation, test, title, output_path):
    fig, axis = plt.subplots(figsize=(12, 6), layout="constrained")
    x = np.arange(len(validation))
    axis.bar(x - 0.2, [row["recall"] for row in validation], width=0.4, label="Selected validation")
    axis.bar(x + 0.2, [row["recall"] for row in test], width=0.4, label="Held-out clean test")
    axis.set_xticks(x, [display_name(row["class_name"]) for row in validation], rotation=35, ha="right")
    axis.set(ylabel="Recall", ylim=(0, 1.02), title=title)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    return save_figure(fig, output_path)


def plot_robustness(results, output_path):
    data = results[results.condition != "clean"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    for metric, label, row_axes in zip(("f1", "recall"), ("Macro-F1", "Macro-recall"), axes):
        for condition, xlabel, axis in zip(("brightness", "blur", "jpeg"),
                                            ("Brightness factor", "Blur radius (pixels)", "JPEG quality"), row_axes):
            part = data[data.condition == condition]
            for key, group in part.groupby(["representation", "model", "augmentation"]):
                stats = group.groupby("severity")[metric].agg(["mean", "std"]).sort_index()
                axis.errorbar(stats.index, stats["mean"], yerr=stats["std"].fillna(0),
                              marker="o", capsize=3, label="/".join(key))
            axis.set(title=condition, xlabel=xlabel, ylabel=label, ylim=(0, 1.02))
            axis.grid(alpha=0.25)
    axes[-1, -1].legend(fontsize=7)
    fig.suptitle("Robustness: mean and sample SD across training seeds")
    return save_figure(fig, output_path)


def show_examples(frame, names, y, predictions, representation, output_path, limit=6):
    from PIL import Image

    wrong = np.flatnonzero(y != predictions)
    _, first = np.unique(y[wrong], return_index=True)
    wrong = wrong[np.sort(first)][:limit]
    if not len(wrong):
        print("No errors in this clean test run.")
        return None
    fig, axes = plt.subplots(1, len(wrong), figsize=(3*len(wrong), 4), squeeze=False,
                             layout="constrained")
    for axis, index in zip(axes.ravel(), wrong):
        with Image.open(frame.iloc[index][representation]) as image:
            axis.imshow(image.convert("RGB"))
        truth = display_name(names[y[index]])
        pred = display_name(names[predictions[index]])
        axis.set_title(f"True: {truth}\nPred: {pred}", fontsize=8)
        axis.axis("off")
    fig.suptitle(f"Errors: {representation}; first error per true class, up to {limit} classes")
    return save_figure(fig, output_path)
