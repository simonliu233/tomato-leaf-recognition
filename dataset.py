import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

DATASET_ROOT = Path(
    r"./data/PlantVillage-Dataset"
)

CLASSES = [
    "Tomato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot"
]

SEED = 42

class PlantDataset(Dataset):
    def __init__(self, samples, transform):
        super().__init__()
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, _ = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")

        image = self.transform(image)
        return image, label

def normalize_identifier(value):
    return re.sub(
        r"\s+\([^)]*conflicted copy[^)]*\)$",
        "",
        value.lower().strip()
    )

def prepare_splits():
    metadata_path = DATASET_ROOT / "leaf_grouping" / "leaf-map.json"

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    leaf_map = defaultdict(set)
    for identifier, leaf_ids in metadata.items():
        leaf_map[normalize_identifier(identifier)].update(leaf_ids)

    splits = {"train":[],"val":[],"test":[]}
    rng = random.Random(SEED)

    for label, name in enumerate(CLASSES):
        dir = DATASET_ROOT / "raw" / "color" / name
        if not dir.is_dir():
            raise FileNotFoundError(dir)

        groups = defaultdict(list)
        skipped = 0

        for path in sorted(dir.iterdir()):
            if not path.is_file():
                continue

            identifier = normalize_identifier(path.stem.split("___")[-1])
            candidates = [
                leaf_id
                for leaf_id in leaf_map.get(identifier, set())
                if leaf_id.startswith(name + ":::") 
                and leaf_id.split(":::",1)[1].strip().lower() 
                not in ("", "nan")
            ]

            if len(candidates) != 1:
                skipped += 1
                continue

            leaf_id = candidates[0]
            groups[leaf_id].append((path, label, leaf_id))

        leaf_ids = sorted(groups)
        rng.shuffle(leaf_ids)

        train_end = round(len(leaf_ids) * 0.7)
        val_end = train_end + round(len(leaf_ids) * 0.15)

        group_splits = {
            "train":leaf_ids[:train_end],
            "val":leaf_ids[train_end:val_end],
            "test":leaf_ids[val_end:]
        }

        if any(not ids for ids in group_splits.values()):
            raise ValueError(f"Too few verified leaf groups: {name}")

        counts = {}
        for split, ids in group_splits.items():
            samples = [
                sample
                for leaf_id in ids
                for sample in groups[leaf_id]
            ]
            splits[split].extend(samples)
            counts[split] = len(samples)

        print(f"{name}:{counts},skipped = {skipped}")

    leaf_sets = {
        split: {sample[2] for sample in samples}
        for split, samples in splits.items()
    }

    for left, right in [("train","val"),("train","test"),("val","test")]:
        if leaf_sets[left] & leaf_sets[right]:
            raise ValueError(f"Leaf leakage: {left} and {right}")

    return splits

def create_dataloaders(batch_size):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    training_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip()
    ])

    splits = prepare_splits()

    train_dataset = PlantDataset(samples=splits["train"], transform=training_transform)
    test_dataset = PlantDataset(samples=splits["test"], transform=transform)
    val_dataset = PlantDataset(samples=splits["val"], transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # this function must return three data loaders
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    torch.manual_seed(SEED)

    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=32
    )
    images, labels = next(iter(train_loader))

    print("Images:", images.shape)
    print("Labels:", labels.shape)
    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
