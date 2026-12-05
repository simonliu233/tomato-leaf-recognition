import contextlib
import io
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from model_training.checkpoint import ModelExporter
from model_training.config import Hyperparameters, Settings
from model_training.models import build_model
from web_visualization import inference
from web_visualization.inference import MAX_BYTES, Predictor, decode_image


def encoded(image, format="PNG", **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format, **kwargs)
    return buffer.getvalue()


class UploadTests(unittest.TestCase):
    def test_corrupt_oversized_and_tiny_uploads_are_rejected(self):
        for data in (b"", b"not an image", b"x" * (MAX_BYTES + 1),
                     encoded(Image.new("RGB", (16, 16)))):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                decode_image(data)

    def test_rgba_and_exif_rotation_are_normalized(self):
        image = decode_image(encoded(Image.new("RGBA", (60, 40), (255, 0, 0, 0))))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        exif = Image.Exif()
        exif[274] = 6
        rotated = decode_image(encoded(Image.new("RGB", (60, 40)), "JPEG", exif=exif))
        self.assertEqual(rotated.size, (40, 60))

    def test_pixel_limit_and_animation_are_rejected(self):
        data = encoded(Image.new("RGB", (64, 64)))
        with patch("web_visualization.inference.MAX_PIXELS", 100), self.assertRaises(ValueError):
            decode_image(data)
        frames = [Image.new("RGB", (40, 40), color) for color in ("red", "blue")]
        animated = encoded(frames[0], "PNG", save_all=True, append_images=frames[1:])
        with self.assertRaises(ValueError):
            decode_image(animated)


class CheckpointUnavailableTests(unittest.TestCase):
    def test_missing_checkpoint_disables_service(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            predictor = Predictor(Path(temporary) / "missing.pt")
        self.assertFalse(predictor.status()["ready"])
        with self.assertRaises(RuntimeError):
            predictor.predict(Image.new("RGB", (100, 100)))


class CheckpointRefreshTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory(prefix="leaflab-refresh-")
        self.root = Path(self.temp.name)
        self.patch = patch.object(inference, "WEIGHTS_DIR", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        no_release = patch.object(inference, "installed_demo", return_value=None)
        no_release.start()
        self.addCleanup(no_release.stop)
        self.names = ["Tomato___Early_blight", "Tomato___healthy"]
        self.stamp = 1_000_000_000_000
        self.image = Image.new("RGB", (56, 56), "green")

    def tearDown(self):
        self.temp.cleanup()

    def mark_newer(self, path):
        self.stamp += 1_000_000_000
        os.utime(path, ns=(self.stamp, self.stamp))

    def export(self, name, winner=0, score=.8):
        path = self.root / name
        model = build_model("cnn", 2, dropout=0, pretrained=False, image_size=56)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.fill_(-5)
            model.classifier.bias[winner] = 5
        with contextlib.redirect_stdout(io.StringIO()):
            ModelExporter(path).consider(model, self.names, "cnn", "color", "basic", 42,
                                        Hyperparameters(dropout=0), replace(Settings(), image_size=56),
                                        dict(best_val_f1=score, best_val_recall=score,
                                             best_val_loss=.1, best_epoch=1))
        self.mark_newer(path)
        return path

    def predictor(self, path=None):
        predictor = Predictor(path)
        predictor.guard = Mock()
        predictor.guard.metadata = {}
        predictor.guard.status.return_value = dict(ready=True, message="ready")
        predictor.guard.check.return_value = dict(accepted=True, reason="passed")
        return predictor

    def test_newest_release_wins_by_time_and_archived_test_weights_are_ignored(self):
        trained = self.export("trained_model.pt")
        optimized = self.export("model_optimized.pt")
        self.export("archive/trained_model.pt", score=1.)
        self.export("smoke_model.pt", score=1.)
        (self.root / "input_guard.pt").touch()
        self.assertEqual(inference.default_checkpoint(), optimized)
        self.mark_newer(trained)
        self.assertEqual(inference.default_checkpoint(), trained)

    def test_next_prediction_reloads_new_checkpoint_and_atomic_same_name_replacement(self):
        self.export("model_full.pt", winner=0)
        predictor = self.predictor()
        before = predictor.predict(self.image)
        self.assertEqual(before["predictions"][0]["class_name"], self.names[0])
        self.export("trained_model.pt", winner=1, score=.9)
        after = predictor.predict(self.image)
        self.assertEqual(after["model"]["name"], "trained_model.pt")
        self.assertEqual(after["model"]["selection_mode"], "latest")
        self.assertEqual(after["model"]["validation_selection_score"], .9)
        self.assertEqual(after["predictions"][0]["class_name"], self.names[1])
        self.export("trained_model.pt", winner=0, score=.92)
        updated = predictor.predict(self.image)
        self.assertEqual(updated["model"]["validation_selection_score"], .92)
        self.assertEqual(updated["predictions"][0]["class_name"], self.names[0])
        self.assertNotEqual(after["model"]["checkpoint_updated_at"], updated["model"]["checkpoint_updated_at"])

    def test_explicit_checkpoint_is_pinned_but_reloads_its_own_updates(self):
        pinned = self.export("model_full.pt", winner=0)
        predictor = self.predictor(pinned)
        self.export("trained_model.pt", winner=1)
        result = predictor.predict(self.image)
        self.assertEqual(result["model"]["name"], "model_full.pt")
        self.assertEqual(result["model"]["selection_mode"], "fixed")
        self.assertEqual(result["predictions"][0]["class_name"], self.names[0])
        self.export("model_full.pt", winner=1)
        self.assertEqual(predictor.predict(self.image)["predictions"][0]["class_name"], self.names[1])

    def test_corrupt_newest_never_silently_uses_old_weights_and_can_recover(self):
        self.export("model_full.pt")
        predictor = self.predictor()
        newest = self.root / "trained_model.pt"
        newest.write_bytes(b"corrupt")
        self.mark_newer(newest)
        with contextlib.redirect_stdout(io.StringIO()):
            status = predictor.status()
        self.assertFalse(status["ready"])
        self.assertEqual(status["model"]["name"], "trained_model.pt")
        self.assertEqual(status["model"]["classes"], [])
        with self.assertRaises(RuntimeError):
            predictor.predict(self.image)
        self.export("trained_model.pt", winner=1)
        self.assertTrue(predictor.status()["ready"])
        self.assertEqual(predictor.predict(self.image)["predictions"][0]["class_name"], self.names[1])

    def test_unchanged_checkpoint_is_not_reloaded_on_every_request(self):
        self.export("model_full.pt")
        predictor = self.predictor()
        with patch.object(predictor, "load", wraps=predictor.load) as load:
            predictor.status()
            predictor.predict(self.image)
            load.assert_not_called()
            self.export("trained_model.pt")
            predictor.status()
            self.assertEqual(load.call_count, 1)


    def test_examples_follow_guard_manifest_without_reloading_disease_model(self):
        self.export("model_full.pt")
        predictor = self.predictor()
        manifest = self.root / "manifest.csv"
        predictor.guard.metadata["examples_manifest"] = str(manifest)
        self.assertEqual(predictor.status()["examples"], [])
        Image.new("RGB", (100, 100), "green").save(self.root / "leaf.jpg")
        manifest.write_text("path,category,split,variant,source\n"
                            "leaf.jpg,Tomato___healthy,test,clean,tomato\n", encoding="utf-8")
        with patch.object(predictor, "load", wraps=predictor.load) as load:
            examples = predictor.status()["examples"]
            self.assertEqual([row["english"] for row in examples], ["Healthy leaf"])
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
