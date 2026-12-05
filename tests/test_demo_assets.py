from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from demo_assets import GUARD_FILE, PHOTO_FILES, checksum_sidecar, install_bundle, pack_bundle, verify_bundle
from demo_samples import EXAMPLE_CLASSES, select_samples
from project_paths import atomic_output, installed_demo


class AssetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_interrupted_write_preserves_existing_asset(self):
        target = self.root / "checkpoint"
        target.write_bytes(b"old")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with atomic_output(target) as draft:
                draft.write_bytes(b"incomplete")
                self.assertEqual(target.read_bytes(), b"old")
                raise RuntimeError("interrupted")
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [target])
        with atomic_output(target) as finished:
            finished.write_bytes(b"new")
        self.assertEqual(target.read_bytes(), b"new")

    def test_bundle_install_is_portable_idempotent_and_rejects_corruption(self):
        classifier, guard = (self.root / name for name in ("classifier.pt", "guard.pt"))
        classifier.write_bytes(b"classifier")
        guard.write_bytes(b"input gate")
        manifest = self.root / "source.csv"
        lines = ["path,category,source,split,variant\n"]
        for index, category in enumerate((*EXAMPLE_CLASSES, "other")):
            image = self.root / f"{index}.jpg"
            Image.new("RGB", (64, 64), (index * 40, 60, 80)).save(image)
            source = "object" if category == "other" else "tomato"
            lines.append(f"{image.name},{category},{source},test,clean\n")
        manifest.write_text("".join(lines), encoding="utf-8")
        bundle = self.root / "demo.zip"
        release = pack_bundle(bundle, "test-v1", classifier, guard, manifest)
        self.assertTrue(checksum_sidecar(bundle).is_file())
        self.assertEqual(verify_bundle(bundle), release)
        releases = self.root / "releases"
        target = install_bundle(bundle, releases)
        active_release = installed_demo(releases)
        self.assertIsNotNone(active_release)
        self.assertTrue(active_release.samefile(target))
        self.assertEqual(install_bundle(bundle, releases), target)
        self.assertEqual(len(select_samples(target / "samples.csv", include_object=True)), len(PHOTO_FILES))

        damaged = self.root / "damaged.zip"
        with ZipFile(bundle) as original, ZipFile(damaged, "w") as altered:
            for name in original.namelist():
                data = original.read(name)
                altered.writestr(name, bytes([data[0] ^ 1]) + data[1:] if name == GUARD_FILE else data)
        with self.assertRaisesRegex(ValueError, "Incorrect SHA-256"):
            install_bundle(damaged, releases)
        active_release = installed_demo(releases)
        self.assertIsNotNone(active_release)
        self.assertTrue(active_release.samefile(target))
        self.assertEqual((target / GUARD_FILE).read_bytes(), b"input gate")
