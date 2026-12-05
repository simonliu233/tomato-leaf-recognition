"""Opt-in export of the validation-selected model, including its label order."""

from dataclasses import asdict
from pathlib import Path

import torch

from data_processing.preprocessing import MEAN, STD
from model_training.selection import SELECTION_POLICY, selection_score, validation_key
from project_paths import atomic_output


class ModelExporter:
    def __init__(self, path, split_sha256=None):
        self.path = Path(path)
        self.split_sha256 = split_sha256
        self.best_key = None

    def consider(self, model, classes, architecture, representation, augmentation,
                 seed, hp, settings, info):
        # Same ordering as epoch selection and tuning, before test evaluation.
        key = validation_key(info["best_val_f1"], info.get("best_val_recall"),
                             info.get("best_val_loss", float("inf")))
        if self.best_key is not None and key <= self.best_key:
            return
        metadata = dict(architecture=architecture, classes=list(classes),
                        representation=representation, augmentation=augmentation,
                        seed=int(seed), split_seed=int(settings.split_seed),
                        image_size=int(settings.image_size), hyperparameters=asdict(hp),
                        mean=list(MEAN), std=list(STD),
                        validation_macro_f1=float(info["best_val_f1"]),
                        best_epoch=int(info["best_epoch"]), selected_by="validation_macro_f1",
                        torch_version=str(torch.__version__), preprocessing=settings.preprocessing,
                        training_crop=settings.training_crop,
                        segmented_probability=settings.segmented_probability,
                        fine_tune_layers=settings.fine_tune_layers,
                        backbone_lr_factor=settings.backbone_lr_factor,
                        class_balance=settings.class_balance)
        if self.split_sha256 is not None:
            metadata["split_sha256"] = self.split_sha256
        if "best_val_recall" in info:
            metadata.update(validation_macro_recall=float(info["best_val_recall"]),
                            validation_selection_score=selection_score(info["best_val_f1"], info["best_val_recall"]),
                            selected_by=SELECTION_POLICY,
                            selection_policy=SELECTION_POLICY)
        if "best_val_loss" in info:
            metadata["validation_loss"] = float(info["best_val_loss"])
        if "best_val_diagnostics" in info:
            metadata["validation_recall_diagnostics"] = info["best_val_diagnostics"]
            metadata["validation_per_class_recall"] = info["best_val_per_class_recall"]
        packet = dict(format_version=1, metadata=metadata,
                      state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()})
        with atomic_output(self.path) as temporary:
            torch.save(packet, temporary)
        self.best_key = key
        print(f"Exported model: {self.path} (validation macro-F1={info['best_val_f1']:.6f}, "
              f"selection score={key[0]:.6f}, "
              f"macro-recall={metadata.get('validation_macro_recall', 'unrecorded')})", flush=True)
