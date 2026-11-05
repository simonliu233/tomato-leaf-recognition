"""Central project paths and compatibility with previously saved image paths."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_PROCESSING_DIR = ROOT / "data_processing"
MODEL_TRAINING_DIR = ROOT / "model_training"
DATA_DIR = ROOT / "data"
PLANTVILLAGE_ROOT = DATA_DIR / "plantvillage"
CALTECH_ROOT = DATA_DIR / "caltech101"
TRAINING_RESULTS_DIR = ROOT / "results"
GUARD_RESULTS_DIR = TRAINING_RESULTS_DIR / "input_guard"
WEIGHTS_DIR = ROOT / "weights"


def resolve_image_path(value, root=ROOT):
    """Accept current paths, project-relative paths and known legacy data roots."""
    root = Path(root)
    path = Path(str(value).replace("\\", "/"))
    candidate = path if path.is_absolute() else root / path
    if candidate.is_file():
        return candidate.resolve()
    # Strip only known dataset packaging; keep class folders and filenames intact.
    for anchor, destination, wrappers in (
            ("PlantVillage-Dataset-master", "plantvillage", {"PlantVillage-Dataset-master", "raw"}),
            ("plantvillage", "plantvillage", set()),
            ("input_guard_data", "caltech101", {"caltech101", "101_ObjectCategories"}),
            ("caltech101", "caltech101", {"101_ObjectCategories"})):
        if anchor in path.parts:
            suffix = list(path.parts[path.parts.index(anchor) + 1:])
            while suffix and suffix[0] in wrappers:
                suffix.pop(0)
            candidate = root / "data" / destination / Path(*suffix)
            if candidate.is_file():
                return candidate.resolve()
    # Retain support for older custom dataset layouts as well.
    for anchor in ("PlantVillage-Dataset-master", "input_guard_data"):
        if anchor in path.parts:
            suffix = path.parts[path.parts.index(anchor):]
            for base in (root / "data_processing", root):
                candidate = base.joinpath(*suffix)
                if candidate.is_file():
                    return candidate.resolve()
    raise FileNotFoundError(f"Image not found: {value}. Check the project dataset folders.")


def portable_image_path(value, root=ROOT):
    path = resolve_image_path(value, root)
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()
