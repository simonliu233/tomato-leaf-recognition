"""Central project paths and compatibility with previously saved image paths."""

import hashlib
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


ROOT = Path(__file__).resolve().parent
DATA_PROCESSING_DIR = ROOT / "data_processing"
MODEL_TRAINING_DIR = ROOT / "model_training"
DATA_DIR = ROOT / "data"
PLANTVILLAGE_ROOT = DATA_DIR / "plantvillage"
CALTECH_ROOT = DATA_DIR / "caltech101"
TRAINING_RESULTS_DIR = ROOT / "results"
GUARD_RESULTS_DIR = TRAINING_RESULTS_DIR / "input_guard"
WEIGHTS_DIR = ROOT / "weights"
DEMO_RELEASES_DIR = ROOT / "assets" / "demo"


def valid_release_version(version):
    return (isinstance(version, str) and version.casefold() != "current.json"
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", version) is not None)


def installed_demo(releases_dir=None):
    directory = Path(releases_dir) if releases_dir is not None else DEMO_RELEASES_DIR
    try:
        version = json.loads((directory / "current.json").read_text(encoding="utf-8"))["version"]
        if valid_release_version(version) and (directory / version / "release.json").is_file():
            return directory / version
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def create_result_directory(root=None):
    """Allocate a dated folder without colliding with other runs."""
    root = Path(root) if root is not None else TRAINING_RESULTS_DIR
    name = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    index = 1
    while True:
        path = root / (name if index == 1 else f"{name}_{index}")
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            index += 1
        else:
            return path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_output(path):
    """Publish a completed file in one replace, using a unique temporary sibling."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        for attempt in range(5):
            try:
                temporary.replace(destination)
                break
            except PermissionError:
                # A Windows reader can momentarily hold the destination open.
                if attempt == 4:
                    raise
                sleep(0.05)
    finally:
        temporary.unlink(missing_ok=True)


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
