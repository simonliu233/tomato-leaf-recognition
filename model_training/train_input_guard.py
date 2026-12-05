"""Train an independent tomato gate using fixed ImageNet features and real negatives.

Disease weights and the original coursework training protocol are never modified.
Selection uses validation only. The held-out test is opened after selection is frozen.
"""
import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from model_training.config import Settings
from data_processing.data import prepare_data, resolve_leaf
from model_training.input_guard import (
    ACCEPTANCE_RULE, DEFAULT_GUARD, GUARD_CLASSES, accepted_tomato, make_backbone,
    quality_reason, validate_guard,
)
from project_paths import CALTECH_ROOT, ROOT, atomic_output, create_result_directory, installed_demo, portable_image_path, resolve_image_path
from data_processing.preprocessing import canonical_image, inference_transform

EXCLUDED_OBJECTS = {"BACKGROUND_Google", "Faces_easy", "bonsai", "lotus", "sunflower", "water_lilly"}
SOURCE_URL = "https://data.caltech.edu/records/mzrjq-6wc02"
ARCHIVE_MD5 = "3138e1922a9193bfa496528edbbc45d0"


def stable_number(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def extract_objects(directory):
    if directory.is_dir() and any(folder.is_dir() and next(folder.glob("*.jpg"), None) is not None
                                  for folder in directory.iterdir()):
        return directory
    target = directory / "101_ObjectCategories"
    if target.is_dir():
        return target
    archive = directory / "caltech-101.zip"
    if not archive.is_file() or hashlib.md5(archive.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Download the checksum-verified official Caltech101 archive first (see model_training/README.md).")
    with zipfile.ZipFile(archive) as zipped:
        compressed = zipped.read("caltech-101/101_ObjectCategories.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            destination = (directory / member.name).resolve()
            if not destination.is_relative_to(directory.resolve()) or member.issym() or member.islnk():
                raise ValueError("Unexpected archive entry.")
        bundle.extractall(directory, filter="data")
    return target


def synthetic_image(seed):
    rng = np.random.default_rng(seed)
    mode = seed % 7
    size = 256
    if mode == 0:
        pixels = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    elif mode == 1:
        pixels = np.full((size, size, 3), rng.integers(0, 256, 3), dtype=np.uint8)
    elif mode == 2:
        a, b = rng.integers(0, 256, (2, 3))
        t = np.linspace(0, 1, size)[:, None, None]
        pixels = np.broadcast_to(a[None, None] * (1-t) + b[None, None] * t, (size, size, 3)).astype(np.uint8)
    else:
        im = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(0, 256, 3)))
        draw = ImageDraw.Draw(im)
        for i in range(15 if mode == 3 else 40):
            xy = sorted(rng.integers(0, size, 2).tolist()) + sorted(rng.integers(0, size, 2).tolist())
            box = (xy[0], xy[2], xy[1], xy[3])
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            if mode == 3:
                draw.rectangle(box, fill=color)
            elif mode == 4:
                draw.ellipse(box, fill=color)
            elif mode == 5:
                draw.line((0, i*7, size, i*7), fill=color, width=3)
            else:
                draw.text((int(rng.integers(0, 200)), int(rng.integers(0, 240))), f"Menu {i} 123 ABC", fill=color)
        return im
    return Image.fromarray(pixels)


def build_manifest(object_root, positive_manifest=None, settings=None):
    # Reconstruct the same audited split when no saved manifest is supplied.
    settings = settings or Settings()
    original = (pd.read_csv(positive_manifest) if positive_manifest is not None
                else prepare_data(settings)[0])
    if original.groupby("leaf_id").split.nunique().max() != 1:
        raise ValueError("Original physical-leaf split is invalid.")
    records = []
    for row in original.to_dict("records"):
        path = settings.color / row["image_id"]
        records.append(dict(path=str(path), group=row["leaf_id"], category=row["class"],
                            source="tomato", label=0, split=row["split"], variant="clean"))
    leaf_map = json.loads(settings.leaf_map.read_text(encoding="utf-8"))
    for folder in sorted(settings.color.iterdir()):
        if not folder.is_dir() or folder.name.startswith("Tomato___"):
            continue
        grouped = {}
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            group = resolve_leaf(path, folder.name, leaf_map)
            if group:
                grouped.setdefault(group, []).append(path)
        groups = sorted(grouped, key=stable_number)[:240]
        if len(groups) < 10:
            continue
        train, rest = train_test_split(groups, test_size=.3, random_state=42)
        val, test = train_test_split(rest, test_size=.5, random_state=42)
        for split, members in (("train", train), ("val", val), ("test", test)):
            for group in members:
                # One rendition per physical leaf limits redundant negatives.
                path = grouped[group][0]
                records.append(dict(path=str(path), group=group, category=folder.name,
                                    source="other_leaf", label=1, split=split, variant="clean"))
    for folder in sorted(object_root.iterdir()):
        if not folder.is_dir() or folder.name in EXCLUDED_OBJECTS:
            continue
        bucket = stable_number(folder.name) % 10
        for path in sorted(folder.glob("*.jpg")):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            value = int(digest[:12], 16) % 100
            # Entire categories are held out, beyond the usual image-level split.
            split = ("val" if bucket == 0 else "test" if bucket == 1
                     else "train" if value < 70 else "val" if value < 85 else "test")
            records.append(dict(path=str(path), group="object:"+digest, category=folder.name,
                                source="object_unseen" if bucket in {0, 1} else "object",
                                label=2, split=split, variant="clean"))
    for split, start, count in (("train", 1000, 560), ("val", 10000, 140), ("test", 20000, 140)):
        for seed in range(start, start+count):
            records.append(dict(path=f"synthetic:{seed}", group=f"synthetic:{seed}",
                                category="pattern", source="synthetic", label=2, split=split, variant="clean"))
    frame = pd.DataFrame(records)
    # Exact repeated files must not cross the split; conflicting labels are an error.
    if frame.groupby("group").label.nunique().max() != 1:
        raise ValueError("Conflicting input labels.")
    conflicts = frame.groupby("group").split.nunique()
    frame = frame[~frame.group.isin(conflicts[conflicts > 1].index)].copy()
    frame = frame.drop_duplicates(["group", "split"])
    # Cap training only; retain all independent original tomato validation/test leaves.
    keep = []
    for (source, split), part in frame.groupby(["source", "split"], sort=True):
        limit = 4000 if source == "tomato" and split == "train" else 1000000
        if len(part) > limit:
            part = part.sample(limit, random_state=42)
        keep.append(part)
    frame = pd.concat(keep, ignore_index=True)
    augment = frame[(frame.source == "tomato") & (frame.split == "train")].copy()
    augment["variant"] = "augmented"
    frame = pd.concat([frame, augment], ignore_index=True)
    if frame.groupby("group").split.nunique().max() != 1:
        raise AssertionError("Input guard split leakage.")
    frame["path"] = frame.path.map(lambda value: value if value.startswith("synthetic:")
                                  else portable_image_path(value).removeprefix("data_processing/"))
    return frame


class Images(Dataset):
    def __init__(self, frame):
        self.rows = frame.to_dict("records")
        self.transform = inference_transform(224, "color")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if row["path"].startswith("synthetic:"):
            image = synthetic_image(int(row["path"].split(":")[1]))
        else:
            with Image.open(resolve_image_path(row["path"])) as source:
                image = canonical_image(source)
        if row["variant"] == "augmented":
            seed = stable_number(row["group"])
            image = ImageOps.mirror(image)
            image = ImageEnhance.Brightness(image).enhance(.65 if seed % 2 else 1.35)
        return self.transform(image), quality_reason(image) is None


def encode(model, frame, device, workers):
    loader = DataLoader(Images(frame), batch_size=96, shuffle=False, num_workers=workers)
    features, quality = [], []
    with torch.inference_mode():
        for i, (images, detail_ok) in enumerate(loader):
            features.append(F.normalize(model(images.to(device)).float(), dim=1).cpu())
            quality.append(detail_ok)
            if i % 40 == 0:
                print(f"Features: {min((i+1)*96,len(frame))}/{len(frame)}", flush=True)
    return torch.cat(features).numpy(), torch.cat(quality).numpy()


def similarities(x, references):
    return np.concatenate([(x[i:i+256] @ references.T).max(axis=1) for i in range(0, len(x), 256)])


def metrics(frame, accepted):
    result = {}
    for source, part in frame.groupby("source"):
        mask = part.index.to_numpy()
        count = int(accepted[mask].sum())
        result[source] = dict(n=len(part), accepted=count, acceptance_rate=count/len(part))
    for category, part in frame[frame.source == "tomato"].groupby("category"):
        result[category] = dict(n=len(part), acceptance_rate=float(accepted[part.index.to_numpy()].mean()))
    return result


def deployed_probabilities(classifier, features):
    weight = torch.tensor(classifier.coef_, dtype=torch.float32)
    bias = torch.tensor(classifier.intercept_, dtype=torch.float32)
    with torch.inference_mode():
        embeddings = torch.from_numpy(features).float()
        return F.linear(embeddings, weight, bias).softmax(dim=1).numpy()


def calibrate(frame, probabilities, detail_ok):
    tomato = frame.label.to_numpy() == 0
    eligible_for_gate = accepted_tomato(probabilities, detail_ok, 0.0)
    threshold = .5
    for source, part in frame[~tomato].groupby("source"):
        indices = part.index.to_numpy()
        allowed = int(.01 * len(indices))
        eligible = sorted(probabilities[indices[eligible_for_gate[indices]], 0], reverse=True)
        if len(eligible) > allowed:
            threshold = max(threshold, float(eligible[allowed]) + .002)
    if threshold >= 1.:
        raise RuntimeError("No safe validation operating point found.")
    accepted = accepted_tomato(probabilities, detail_ok, threshold)
    rank = (float(accepted[tomato].mean()), -float(accepted[~tomato].mean()))
    return rank, threshold, 0., metrics(frame, accepted)


def load_feature_backbone(weights_path=None):
    """Load fixed ImageNet features from a local weight file or the shipped guard."""
    cached = Path(torch.hub.get_dir())/"checkpoints"/"resnet18-f37072fd.pth"
    demo = installed_demo() if weights_path is None and not DEFAULT_GUARD.is_file() else None
    guard = demo / DEFAULT_GUARD.name if demo is not None else DEFAULT_GUARD
    source = Path(weights_path) if weights_path is not None else (cached if cached.is_file() else guard)
    if not source.is_file():
        raise FileNotFoundError(
            "Fixed ImageNet features are missing. Supply --backbone-weights with "
            "resnet18-f37072fd.pth or a trusted input_guard.pt checkpoint.")
    packet = torch.load(source, map_location="cpu", weights_only=True)
    if packet.get("kind") == "tomato_input_guard":
        validate_guard(packet)
        state = packet["backbone_state_dict"]
    else:
        state = {key: value for key, value in packet.items() if not key.startswith("fc.")}
    model = make_backbone()
    model.load_state_dict(state, strict=True)
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite fixed backbone weights.")
        digest.update(name.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return model.eval(), digest.hexdigest()


def feature_signature(frame, backbone_digest):
    """Bind cached features to image content, row order and preprocessing."""
    canonical = frame.copy()
    digests = {}
    for value in frame.path.unique():
        if value.startswith("synthetic:"):
            digests[value] = value
        else:
            path = resolve_image_path(value)
            digests[value] = hashlib.sha256(path.read_bytes()).hexdigest()
    canonical["path"] = frame.path.map(lambda value: value if value.startswith("synthetic:")
                                      else portable_image_path(value).removeprefix("data_processing/"))
    canonical["image_sha256"] = frame.path.map(digests)
    return hashlib.sha256(("guard-features-v3:resize224-imagenet-exif-alpha-synthetic-v1-detail\n"
                           + backbone_digest + canonical.to_csv(index=False)).encode()).hexdigest()


def load_feature_cache(path, signature, rows):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["signature"]) != signature:
            raise ValueError("Feature cache belongs to different data or weights; choose a new --results folder.")
        features = saved["features"]
        quality = saved["quality"]
    if features.shape != (rows, 512) or not np.isfinite(features).all():
        raise ValueError("Invalid cached feature shape or values; choose a new --results folder.")
    if quality.shape != (rows,) or quality.dtype != np.bool_:
        raise ValueError("Invalid cached image-quality flags; choose a new --results folder.")
    return features, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--objects", type=Path, default=CALTECH_ROOT)
    defaults = Settings()
    parser.add_argument("--color", type=Path, default=defaults.color)
    parser.add_argument("--grayscale", type=Path, default=defaults.grayscale)
    parser.add_argument("--leaf-map", type=Path, default=defaults.leaf_map)
    parser.add_argument("--manifest", type=Path, help="Saved disease split; default: reconstruct the audited split")
    parser.add_argument("--output", type=Path, default=DEFAULT_GUARD,
                        help="Output checkpoint (default: %(default)s)")
    parser.add_argument("--results", type=Path, help="Results/cache folder; default: a new dated run folder")
    parser.add_argument("--backbone-weights", type=Path, help="Local ImageNet weights or a trusted input-guard checkpoint")
    parser.add_argument("--audit-only", action="store_true", help="Validate inputs and fixed features without training or writing results")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers must be >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device auto or --device cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    object_root = extract_objects(args.objects)
    settings = replace(defaults, color=args.color, grayscale=args.grayscale, leaf_map=args.leaf_map)
    frame = build_manifest(object_root, args.manifest, settings)
    print(frame.groupby(["source", "split"]).size().to_string(), flush=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    backbone, backbone_digest = load_feature_backbone(args.backbone_weights)
    backbone.to(device).eval()
    signature = feature_signature(frame, backbone_digest)
    cache = args.results/"features_with_quality.npz" if args.results is not None else None
    encoded = load_feature_cache(cache, signature, len(frame)) if cache is not None and cache.is_file() else None
    if args.audit_only:
        print(f"Input guard audit passed: {len(frame)} rows; device={device}; signature={signature}", flush=True)
        return
    if args.results is None:
        args.results = create_result_directory()/"input_guard"
    args.results.mkdir(parents=True, exist_ok=True)
    cache = args.results/"features_with_quality.npz"
    x, quality = encoded if encoded is not None else encode(backbone, frame, device, args.workers)
    if not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) < 1e-6).any():
        raise ValueError("Non-finite or empty features.")
    if not cache.is_file():
        with atomic_output(cache) as temporary:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, features=x, quality=quality, signature=signature)
    manifest = args.results/"manifest.csv"
    with atomic_output(manifest) as temporary:
        frame.to_csv(temporary, index=False)
    print(f"Input guard results: {args.results}", flush=True)
    train_mask = frame.split.to_numpy() == "train"
    val_mask = frame.split.to_numpy() == "val"
    test_mask = frame.split.to_numpy() == "test"
    # References contain training tomato leaves only, with balanced disease coverage.
    reference_rows = []
    for _, part in frame[train_mask & (frame.label == 0)].groupby("category"):
        reference_rows.extend(part.sample(min(len(part), 256), random_state=42).index.tolist())
    refs = x[reference_rows]
    val = frame[val_mask].reset_index(drop=True)
    selected = None
    for strength in (1., 10., 100.):
        classifier = LogisticRegression(C=strength, class_weight="balanced", max_iter=1500, random_state=42)
        classifier.fit(x[train_mask], frame.loc[train_mask,"label"].to_numpy())
        if classifier.classes_.tolist() != [0, 1, 2]:
            raise ValueError("Invalid gate class ordering.")
        probabilities = deployed_probabilities(classifier, x[val_mask])
        choice = calibrate(val, probabilities, quality[val_mask])
        print(f"VALIDATION C={strength} recall={choice[0][0]:.5f} false_accept={-choice[0][1]:.5f} threshold={choice[1]:.5f}", flush=True)
        if selected is None or choice[0] > selected[0][0]:
            selected = (choice, classifier, strength)
    choice, classifier, strength = selected
    if choice[0][0] < .95:
        raise RuntimeError("Gate rejected too many validation tomato leaves; refusing to deploy.")
    manifest = manifest.resolve()
    manifest_reference = manifest.relative_to(ROOT) if manifest.is_relative_to(ROOT) else manifest
    metadata = dict(classes=GUARD_CLASSES, architecture="imagenet_resnet18_linear",
                    examples_manifest=manifest_reference.as_posix(),
                    image_size=224, preprocessing="resize", threshold=choice[1],
                    similarity_threshold=choice[2], acceptance_rule=ACCEPTANCE_RULE, selected_C=strength,
                    selected_by="maximize_validation_tomato_recall_subject_to_each_negative_source_FAR_le_0.01",
                    split_seed=42, signature=signature, source_url=SOURCE_URL,
                    limitations="PlantVillage positive domain; Caltech image/object identity grouping is incomplete. No universal unknown-disease or field-photo guarantee.")
    # Freeze every selection parameter BEFORE accessing held-out test predictions.
    (args.results/"frozen_selection.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    packet = dict(kind="tomato_input_guard", format_version=1, metadata=metadata,
                  backbone_state_dict={k:v.detach().cpu() for k,v in backbone.state_dict().items()},
                  weight=torch.tensor(classifier.coef_, dtype=torch.float32),
                  bias=torch.tensor(classifier.intercept_, dtype=torch.float32),
                  references=torch.tensor(refs, dtype=torch.float32))
    test = frame[test_mask].reset_index(drop=True)
    probabilities = deployed_probabilities(classifier, x[test_mask])
    scores = probabilities[:, 0]
    sim = similarities(x[test_mask], refs)
    accepted = accepted_tomato(probabilities, quality[test_mask], choice[1])
    report = dict(validation=choice[3], test=metrics(test, accepted), metadata=metadata,
                  counts=frame.groupby(["source","split"]).size().to_dict())
    report["counts"] = {f"{a}/{b}":int(v) for (a,b),v in report["counts"].items()}
    (args.results/"evaluation.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
    pd.DataFrame(dict(path=test.path, source=test.source, category=test.category, label=test.label,
                       accepted=accepted, detail_ok=quality[test_mask],
                       tomato_score=scores, similarity=sim)).to_csv(args.results/"test_predictions.csv",index=False)
    with atomic_output(args.output) as temporary:
        torch.save(packet, temporary)
    print("HELD_OUT_TEST",json.dumps(report["test"],ensure_ascii=False),flush=True)
    print("SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()

