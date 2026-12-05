"""Training, validation selection, deterministic inference and macro metrics."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import math
import random
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from torch import nn

from data_processing.data import make_evaluation_loader, make_loader, perturb
from model_training.models import build_model, make_optimizer, set_training_stage
from model_training.selection import selection_score, validation_key


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select the CUDA-enabled Python environment (see README).")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else
                          "cpu" if requested == "auto" else requested)
    print(f"PyTorch {torch.__version__}; CUDA build {torch.version.cuda}; device={device}")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0))
        # Availability alone does not prove this PyTorch build supports sm_120.
        x = torch.ones((2, 2), device=device, requires_grad=True)
        (x @ x).sum().backward()
        torch.cuda.synchronize()
    return device


def metric_values(targets, predictions, classes):
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=np.arange(classes), average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(targets, predictions), precision=precision,
                recall=recall, f1=f1)


def recall_diagnostics(targets, predictions, names):
    """Separate exact disease classification from detecting any diseased leaf.

    All rates use true-class support, never the number of predicted positives.
    Undefined rates are None, rather than a misleading perfect or zero score.
    """
    healthy = names.index("Tomato___healthy")
    matrix = confusion_matrix(targets, predictions, labels=np.arange(len(names)))
    support = matrix.sum(axis=1)
    correct = matrix.diagonal()
    per_class = [dict(class_name=name, support=int(support[i]), correct=int(correct[i]),
                      recall=float(correct[i] / support[i]) if support[i] else None,
                      missed_as_healthy=int(matrix[i, healthy]) if i != healthy else 0)
                 for i, name in enumerate(names)]
    disease_rows = [row for i, row in enumerate(per_class) if i != healthy and row["support"]]
    disease_support = sum(row["support"] for row in disease_rows)
    missed = sum(row["missed_as_healthy"] for row in disease_rows)
    summary = dict(disease_support=disease_support, disease_predicted_healthy=missed,
                   disease_miss_rate=missed / disease_support if disease_support else None,
                   disease_detection_recall=1 - missed / disease_support if disease_support else None,
                   min_disease_recall=min((row["recall"] for row in disease_rows), default=None))
    return summary, per_class


def run_epoch(model, loader, device, amp, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    total_loss, total_weight, targets, predictions = 0.0, 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; check input data and learning rate.")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            weight = len(labels) if criterion.weight is None else criterion.weight[labels].sum().item()
            total_loss += loss.detach().item() * weight
            total_weight += weight
            targets.append(labels.detach().cpu().numpy())
            predictions.append(logits.detach().argmax(1).cpu().numpy())
    return total_loss / total_weight, np.concatenate(targets), np.concatenate(predictions)


def train_model(frame, names, representation, model_name, augmentation, hp, settings,
                seed, device, epochs=None, pretrained=True, verbose=True, initial_state=None):
    seed_everything(seed)
    train = frame[frame.split == "train"]
    val = frame[frame.split == "val"]
    train_loader = make_loader(train, representation, settings, hp, seed, augmentation)
    val_loader = make_loader(val, representation, settings, hp, seed)
    model = build_model(model_name, len(names), hp.dropout,
                        pretrained and initial_state is None, settings.image_size)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    model = model.to(device)
    optimizer = make_optimizer(model, model_name, hp, settings)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    amp = settings.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    weights = None
    if settings.class_balance:
        counts = np.bincount(train.label, minlength=len(names))
        weights = torch.tensor(len(train) / (len(names) * counts), dtype=torch.float32, device=device)
    train_loss = nn.CrossEntropyLoss(weight=weights)
    val_loss = nn.CrossEntropyLoss()
    history, best_state = [], None
    best_key, best_scores, best_diagnostics, best_per_class = None, None, None, None
    best_loss, stale, best_epoch = float("inf"), 0, 0
    started = perf_counter()
    for epoch in range(epochs or settings.epochs):
        epoch_started = perf_counter()
        fine_tune = epoch >= settings.warmup_epochs
        set_training_stage(model, model_name, fine_tune, settings.fine_tune_layers)
        loss, _, _ = run_epoch(model, train_loader, device, amp, train_loss, optimizer, scaler)
        model.eval()
        vloss, y, pred = run_epoch(model, val_loader, device, amp, val_loss)
        scores = metric_values(y, pred, len(names))
        diagnostics, per_class = recall_diagnostics(y, pred, names)
        combined = selection_score(scores["f1"], scores["recall"])
        history.append(dict(epoch=epoch + 1, train_loss=loss, val_loss=vloss,
                            selection_score=combined, **scores, **diagnostics))
        scheduler.step(combined)
        key = validation_key(scores["f1"], scores["recall"], vloss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_scores, best_loss, stale, best_epoch = key, scores, vloss, 0, epoch + 1
            best_diagnostics, best_per_class = diagnostics, per_class
            # Keep only the best checkpoint in RAM; nothing is saved to disk.
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if verbose:
            print(f"  epoch {epoch+1:02d}: train_loss={loss:.4f} val_loss={vloss:.4f} "
                  f"val_accuracy={scores['accuracy']:.4f} val_macro_f1={scores['f1']:.4f} "
                  f"val_macro_recall={scores['recall']:.4f} "
                  f"val_selection_score={combined:.4f} "
                  f"diseased_as_healthy={diagnostics['disease_predicted_healthy']}/{diagnostics['disease_support']} "
                  f"seconds={perf_counter()-epoch_started:.1f}", flush=True)
        if stale >= settings.patience and (model_name == "cnn" or fine_tune):
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, dict(best_val_f1=best_scores["f1"], best_val_recall=best_scores["recall"],
                                best_val_selection_score=selection_score(best_scores["f1"], best_scores["recall"]),
                                best_val_loss=best_loss, best_epoch=best_epoch,
                                best_val_diagnostics=best_diagnostics,
                                best_val_per_class_recall=best_per_class,
                                train_seconds=perf_counter()-started,
                                parameters=sum(p.numel() for p in model.parameters()))


def evaluate_conditions(model, frame, names, representation, settings, hp, device, conditions):
    """Decode each image once, then evaluate all fixed conditions on that batch."""
    if frame.empty or not conditions:
        raise ValueError("Evaluation needs images and at least one condition.")
    loader = make_evaluation_loader(frame, representation, settings, hp)
    transform = loader.dataset.transform
    model.eval()
    amp = settings.amp and device.type == "cuda"
    criterion = nn.CrossEntropyLoss()
    losses = [0.0 for _ in conditions]
    predictions = [[] for _ in conditions]
    targets = []
    timing = dict(read_wait_seconds=0.0, transform_seconds=0.0, model_seconds=0.0)
    with torch.inference_mode():
        batch_finished = perf_counter()
        for originals, labels in loader:
            timing["read_wait_seconds"] += perf_counter() - batch_finished
            targets.append(labels.numpy())
            model_labels = labels.to(device)
            for index, condition in enumerate(conditions):
                started = perf_counter()
                images = torch.stack([transform(perturb(image, condition)) for image in originals])
                timing["transform_seconds"] += perf_counter() - started
                started = perf_counter()
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(images.to(device))
                    loss = criterion(logits, model_labels).item()
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite evaluation loss.")
                losses[index] += loss * len(labels)
                predictions[index].append(logits.argmax(1).cpu().numpy())
                timing["model_seconds"] += perf_counter() - started
            batch_finished = perf_counter()
    y = np.concatenate(targets)
    results = []
    for total_loss, batches in zip(losses, predictions):
        pred = np.concatenate(batches)
        diagnostics, _ = recall_diagnostics(y, pred, names)
        results.append((dict(loss=total_loss / len(y), **metric_values(y, pred, len(names)),
                             **diagnostics), y, pred))
    return results, timing


def evaluate(model, frame, names, representation, settings, hp, seed, device,
             condition=("clean", 0)):
    results, _ = evaluate_conditions(model, frame, names, representation, settings, hp, device,
                                    (condition,))
    return results[0]


def detailed_results(y, predictions, names):
    print(classification_report(y, predictions, labels=np.arange(len(names)),
                                target_names=names, digits=4, zero_division=0))
    matrix = confusion_matrix(y, predictions, labels=np.arange(len(names)))
    print("Confusion matrix (rows=true, columns=predicted; class order as above):\n", matrix)
    return matrix


def inference_cost(model, size, device, amp):
    images = torch.zeros(1, 3, size, size, device=device)
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
        for _ in range(5):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(20):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (perf_counter() - start) / 20 * 1000
