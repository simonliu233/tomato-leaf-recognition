"""Paired color/grayscale data and reproducible, class-stratified leaf splits."""

import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from data_processing.preprocessing import MEAN, STD, ResizeWithPadding, canonical_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_FIELDS = ("image_id", "leaf_id", "class", "split")


def split_fingerprint(frame):
    """Identify the exact image and physical-leaf split independently of paths."""
    manifest = frame.loc[:, list(SPLIT_FIELDS)].sort_values("image_id")
    if manifest.isna().any().any() or manifest.image_id.duplicated().any():
        raise ValueError("Split manifest contains missing fields or duplicate image IDs.")
    text = manifest.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def image_key(path):
    """Remove the UUID and known copy suffix, as in the official loader."""
    return Path(path).stem.split("___")[-1].split("copy")[0].strip().lower()


def resolve_leaf(path, class_name, leaf_map):
    candidates = leaf_map.get(image_key(path), [])
    if not isinstance(candidates, list):
        raise ValueError("leaf-map.json must map image names to lists of leaf IDs.")
    candidates = {v for v in candidates if v.startswith(class_name + ":::")}
    # Never manufacture independent leaf IDs for missing/ambiguous metadata.
    return next(iter(candidates)) if len(candidates) == 1 else None


def prepare_data(settings, classes=None):
    for path in (settings.color, settings.grayscale, settings.leaf_map):
        if not path.exists():
            raise FileNotFoundError(f"Data path does not exist: {path}")
    leaf_map = json.loads(settings.leaf_map.read_text(encoding="utf-8"))
    folders = sorted(p for p in settings.color.iterdir() if p.is_dir()
                     and p.name.startswith("Tomato___"))
    if classes:
        unknown = set(classes) - {p.name for p in folders}
        if unknown:
            raise ValueError(f"Unknown tomato classes: {sorted(unknown)}")
        folders = [p for p in folders if p.name in classes]
    records, audit = [], []
    for folder in folders:
        rows, counts = scan_class(folder, settings.grayscale, leaf_map)
        records.extend(rows)
        audit.append({"class": folder.name, **counts})
    print("\nMetadata/pairing audit (no unmatched image enters training):")
    print(pd.DataFrame(audit).to_string(index=False))
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No paired images with unambiguous leaf metadata remain.")
    names = sorted(frame["class"].unique())
    if "Tomato___healthy" not in names or len(names) < 4:
        raise ValueError("Need healthy tomato plus at least three disease classes after filtering.")
    empty = sorted({p.name for p in folders} - set(names))
    if empty:
        print("Excluded classes without usable leaf metadata:", ", ".join(empty))
    frame["label"] = frame["class"].map({name: i for i, name in enumerate(names)})
    frame = split_leaves(frame, settings.split_seed)
    print("\nImage counts per class/split:")
    print(pd.crosstab(frame["class"], frame.split).to_string())
    print("\nIndependent leaf counts per class/split:")
    print(pd.crosstab(frame.drop_duplicates("leaf_id")["class"],
                      frame.drop_duplicates("leaf_id").split).to_string())
    print(f"Split seed={settings.split_seed}; paired images={len(frame)}; classes={len(names)}")
    print(f"Image-level majority-class accuracy reference={frame.label.value_counts().max()/len(frame):.4f}")
    return frame, names


def scan_class(folder, grayscale, leaf_map):
    rows = []
    counts = dict(total=0, kept=0, skipped_metadata=0, skipped_pair=0)
    for color in sorted(folder.iterdir()):
        if color.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        counts["total"] += 1
        leaf_id = resolve_leaf(color, folder.name, leaf_map)
        if leaf_id is None:
            counts["skipped_metadata"] += 1
            continue
        gray = grayscale / folder.name / color.name
        if not gray.is_file():
            counts["skipped_pair"] += 1
            continue
        rows.append(dict(image_id=f"{folder.name}/{color.name}", color=str(color),
                         grayscale=str(gray), **{"class": folder.name}, leaf_id=leaf_id))
        counts["kept"] += 1
    return rows, counts


def split_leaves(frame, seed):
    groups = frame[["leaf_id", "label"]].drop_duplicates()
    if groups.leaf_id.duplicated().any():
        raise ValueError("One leaf has conflicting class labels.")
    if groups.label.value_counts().min() < 10:
        raise ValueError("Each class needs at least 10 independent leaves for the 70/15/15 split.")
    train, rest = train_test_split(groups, test_size=0.30, random_state=seed,
                                   stratify=groups.label)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=rest.label)
    assignment = pd.concat([part.assign(split=name) for name, part in
                            (("train", train), ("val", val), ("test", test))])
    result = frame.merge(assignment[["leaf_id", "split"]], on="leaf_id", validate="many_to_one")
    if result.groupby("leaf_id").split.nunique().max() != 1 or len(result) != len(frame):
        raise AssertionError("Invalid leaf-group split.")
    return result.sort_values("image_id").reset_index(drop=True)


def perturb(image, condition):
    name, severity = condition
    if name == "clean":
        return image
    if name == "brightness":
        return ImageEnhance.Brightness(image).enhance(severity)
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(severity))
    if name == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(severity))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")
    raise ValueError(f"Unknown perturbation: {name}")


class LeafDataset(Dataset):
    def __init__(self, frame, representation, size, augmentation=None, condition=("clean", 0), settings=None):
        self.paths = frame[representation].tolist()
        self.labels = frame.label.to_numpy(dtype=np.int64)
        self.ids = frame.image_id.tolist()
        self.condition = condition
        self.segmented_probability = (getattr(settings, "segmented_probability", 0.0)
                                      if augmentation and representation == "color" else 0.0)
        if self.segmented_probability and "segmented" not in frame:
            raise ValueError("Segmented training needs verified matching image paths.")
        self.segmented_paths = frame["segmented"].tolist() if self.segmented_probability else []
        if augmentation and getattr(settings, "training_crop", False):
            spatial = T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True)
        elif getattr(settings, "preprocessing", "resize") == "letterbox":
            spatial = ResizeWithPadding(size)
        else:
            spatial = T.Resize((size, size), antialias=True)
        operations = [spatial]
        if augmentation:
            operations += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                           T.RandomRotation(10, fill=(128, 128, 128))]
        if augmentation == "robust":
            operations += [T.ColorJitter(brightness=0.2, contrast=0.2),
                           T.RandomApply([T.GaussianBlur(5, (0.1, 1.0))], p=0.25)]
        operations += [T.ToTensor(), T.Normalize(MEAN, STD)]
        self.transform = T.Compose(operations)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        path = self.paths[index]
        if self.segmented_probability and random.random() < self.segmented_probability:
            path = self.segmented_paths[index]
        try:
            return self.transform(perturb(self.open_image(path), self.condition)), int(self.labels[index])
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot transform image: {path}") from error

    @staticmethod
    def open_image(path):
        try:
            with Image.open(path) as source:
                # Grayscale evaluation uses the actual source rendition.
                return canonical_image(source)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot decode image: {path}") from error


class EvaluationImages(LeafDataset):
    """Keep a batch of decoded images available to every evaluation condition."""

    def __getitem__(self, index):
        return self.open_image(self.paths[index]), int(self.labels[index])


def collate_evaluation_images(rows):
    images, labels = zip(*rows)
    return images, torch.tensor(labels, dtype=torch.long)


def make_evaluation_loader(frame, representation, settings, hp):
    dataset = EvaluationImages(frame, representation, settings.image_size, settings=settings)
    return DataLoader(dataset, batch_size=hp.batch_size, num_workers=settings.eval_workers,
                      collate_fn=collate_evaluation_images)


def attach_segmented(frame, root, require_all=True):
    """Match an existing rendition by exact class and photograph name; never add new rows."""
    result = frame.copy()
    lookups = {}
    for name in sorted(frame["class"].unique()):
        folder = Path(root) / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing segmented class folder: {folder}")
        lookups[name] = {p.name.casefold(): str(p) for p in folder.iterdir() if p.is_file()}
    paths, available = [], []
    for color, name in zip(frame.color, frame["class"]):
        expected = (Path(color).stem + "_final_masked.jpg").casefold()
        path = lookups[name].get(expected)
        if path is None and require_all:
            raise FileNotFoundError(f"No exact segmented rendition for {color}")
        available.append(path is not None)
        paths.append(path if path is not None else color)
    result["segmented"] = paths
    if not require_all:
        print(f"Segmented rendition audit: {sum(available)}/{len(available)} exact matches; "
              f"{len(available)-sum(available)} use their original photograph.", flush=True)
    return result


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(frame, representation, settings, hp, seed, augmentation=None,
                condition=("clean", 0)):
    dataset = LeafDataset(frame, representation, settings.image_size, augmentation, condition, settings)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=hp.batch_size, shuffle=augmentation is not None,
                      num_workers=settings.workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=generator,
                      persistent_workers=settings.workers > 0)
