"""Prepare, verify, and install portable Leaf Lab demo assets."""

import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from data_processing.preprocessing import canonical_image
from demo_samples import EXAMPLE_CLASSES, OBJECT_SAMPLE, select_samples
from project_paths import DEMO_RELEASES_DIR, atomic_output, file_sha256, valid_release_version

CLASSIFIER_FILE = "model_full.pt"
GUARD_FILE = "input_guard.pt"
SPLIT_FILE = "model_full.split.csv"
RELEASE_FILE = "release.json"
MANIFEST_FILE = "samples.csv"
PHOTO_FILES = dict(zip((*EXAMPLE_CLASSES, OBJECT_SAMPLE),
                       ("samples/healthy.jpg", "samples/early-blight.jpg",
                        "samples/bacterial-spot.jpg", "samples/non-leaf.jpg")))
REQUIRED_FILES = {CLASSIFIER_FILE, GUARD_FILE, MANIFEST_FILE, *PHOTO_FILES.values()}


def checksum_sidecar(bundle):
    return bundle.with_suffix(bundle.suffix + ".sha256")


def pack_bundle(bundle, version, classifier, guard, manifest, split=None, provenance=""):
    if not valid_release_version(version):
        raise ValueError("Choose a version with letters, numbers, dots, dashes, or underscores.")
    rows = select_samples(manifest, include_object=True)
    if len(rows) != len(PHOTO_FILES):
        raise ValueError("Supply a manifest with held-out healthy, early blight, bacterial spot and object photos.")
    photo_rows = []
    files = {}
    for row in rows:
        category = OBJECT_SAMPLE if row.get("source") in {"object", "object_unseen"} else row["category"]
        filename = PHOTO_FILES[category]
        with Image.open(row["path"]) as source:
            buffer = io.BytesIO()
            canonical_image(source).save(buffer, format="JPEG", quality=95)
            files[filename] = buffer.getvalue()
        photo_rows.append({**{field: row.get(field, "") for field in ("category", "source", "split", "variant")},
                           "path": filename})
    sample_csv = io.StringIO(newline="")
    writer = csv.DictWriter(sample_csv, fieldnames=("path", "category", "source", "split", "variant"),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(photo_rows)
    files[MANIFEST_FILE] = sample_csv.getvalue().encode("utf-8")
    checkpoints = {CLASSIFIER_FILE: Path(classifier), GUARD_FILE: Path(guard)}
    if split is not None:
        checkpoints[SPLIT_FILE] = Path(split)
    specs = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
             for name, data in files.items()}
    specs.update({name: dict(bytes=path.stat().st_size, sha256=file_sha256(path))
                  for name, path in checkpoints.items()})
    release = dict(format_version=1, version=version, files=specs, provenance=provenance,
                   sample_sources=["https://github.com/spMohanty/PlantVillage-Dataset",
                                   "https://data.caltech.edu/records/mzrjq-6wc02"])
    with atomic_output(bundle) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr(RELEASE_FILE, json.dumps(release, indent=2) + "\n")
            for name, data in files.items():
                archive.writestr(name, data)
            for name, path in checkpoints.items():
                archive.write(path, name)
        verify_bundle(temporary)
    with atomic_output(checksum_sidecar(bundle)) as temporary:
        temporary.write_text(f"{file_sha256(bundle)}  {bundle.name}\n", encoding="utf-8")
    return release


def verify_bundle(bundle, expected_sha256=None, staging=None):
    sidecar = checksum_sidecar(bundle)
    if expected_sha256 is None and sidecar.is_file():
        fields = sidecar.read_text(encoding="utf-8").split()
        if not fields:
            raise ValueError("The archive checksum file is empty.")
        expected_sha256 = fields[0]
    if expected_sha256 is not None and file_sha256(bundle) != expected_sha256.strip().lower():
        raise ValueError("Demo archive SHA-256 does not match.")
    with ZipFile(bundle) as archive:
        release_bytes = archive.read(RELEASE_FILE)
        release = json.loads(release_bytes)
        if release.get("format_version") != 1 or not valid_release_version(release.get("version")):
            raise ValueError("Invalid demo release metadata.")
        files = release["files"]
        if set(files) not in (REQUIRED_FILES, REQUIRED_FILES | {SPLIT_FILE}):
            raise ValueError("Unexpected demo release files.")
        listed = archive.namelist()
        if set(listed) != {*files, RELEASE_FILE} or len(listed) != len(set(listed)):
            raise ValueError("The archive contents differ from the release manifest.")
        sample_rows = csv.DictReader(io.StringIO(archive.read(MANIFEST_FILE).decode("utf-8")))
        sample_paths = [row.get("path") for row in sample_rows
                        if row.get("split") == "test" and row.get("variant") == "clean"]
        if len(sample_paths) != len(PHOTO_FILES) or set(sample_paths) != set(PHOTO_FILES.values()):
            raise ValueError("Invalid held-out demo samples.")
        for name, spec in files.items():
            if archive.getinfo(name).file_size != spec["bytes"] or spec["bytes"] <= 0:
                raise ValueError(f"Incorrect size for demo asset: {name}")
            with archive.open(name) as stream:
                if staging is None:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                else:
                    destination = staging / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("wb") as output:
                        shutil.copyfileobj(stream, output)
                    digest = file_sha256(destination)
            if digest != spec["sha256"]:
                raise ValueError(f"Incorrect SHA-256 for demo asset: {name}")
        if staging is not None:
            (staging / RELEASE_FILE).write_bytes(release_bytes)
    return release


def install_bundle(bundle, releases_dir=DEMO_RELEASES_DIR, expected_sha256=None):
    directory = Path(releases_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix="install-") as temporary:
        staging = Path(temporary).resolve()
        release = verify_bundle(bundle, expected_sha256, staging)
        destination = directory / release["version"]
        if destination.resolve().parent != directory or staging.parent != directory:
            raise ValueError("Invalid installation path.")
        if not destination.exists():
            try:
                staging.rename(destination)
            except FileExistsError:
                pass  # Another installation can publish the same version first.
        installed = json.loads((destination / RELEASE_FILE).read_text(encoding="utf-8"))
        if installed != release or any(file_sha256(destination / name) != spec["sha256"]
                                       for name, spec in release["files"].items()):
            raise ValueError("This version already exists with different contents. Pack a new version.")
        with atomic_output(directory / "current.json") as pointer:
            pointer.write_text(json.dumps(dict(version=release["version"])) + "\n", encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    pack = command.add_parser("pack", help="Create a release archive and its SHA-256 file")
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--version", required=True)
    pack.add_argument("--classifier", type=Path, required=True)
    pack.add_argument("--guard", type=Path, required=True)
    pack.add_argument("--manifest", type=Path, required=True)
    pack.add_argument("--split-manifest", type=Path)
    pack.add_argument("--provenance", default="")
    for name in ("verify", "install"):
        action = command.add_parser(name)
        action.add_argument("bundle", type=Path)
        action.add_argument("--sha256")
    args = parser.parse_args()
    if args.command == "pack":
        release = pack_bundle(args.output, args.version, args.classifier, args.guard,
                              args.manifest, args.split_manifest, args.provenance)
        print(f"Packed demo {release['version']}: {args.output}")
    elif args.command == "verify":
        release = verify_bundle(args.bundle, args.sha256)
        print(f"Verified demo {release['version']}: {len(release['files'])} assets")
    else:
        print(f"Installed demo: {install_bundle(args.bundle, expected_sha256=args.sha256)}")


if __name__ == "__main__":
    main()
