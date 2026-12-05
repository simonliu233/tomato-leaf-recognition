"""Select fixed held-out demo photos independently of model predictions."""

import csv
from pathlib import Path

from project_paths import resolve_image_path

EXAMPLE_CLASSES = ("Tomato___healthy", "Tomato___Early_blight", "Tomato___Bacterial_spot")
OBJECT_SAMPLE = "non_leaf"


def select_samples(manifest, classes=EXAMPLE_CLASSES, *, include_object=False):
    manifest = Path(manifest)
    wanted = tuple(classes) + ((OBJECT_SAMPLE,) if include_object else ())
    if not wanted:
        return []
    selected = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "category", "split", "variant"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid demo manifest: {manifest}")
        for row in reader:
            if row["split"] != "test" or row["variant"] != "clean":
                continue
            category = row["category"]
            key = OBJECT_SAMPLE if row.get("source") in {"object", "object_unseen"} else category
            if key not in wanted or key in selected or not row["path"]:
                continue
            try:
                path = Path(row["path"].replace("\\", "/"))
                if not path.is_absolute() and (manifest.parent / path).is_file():
                    path = (manifest.parent / path).resolve()
                else:
                    path = resolve_image_path(row["path"])
            except (OSError, ValueError):
                continue
            selected[key] = dict(row, path=path)
            if len(selected) == len(wanted):
                break
    return [selected[key] for key in wanted if key in selected]
