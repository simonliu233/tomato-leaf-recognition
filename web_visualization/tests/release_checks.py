"""Integration tests run explicitly against the installed, verified demo release."""

from contextlib import closing
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from demo_samples import select_samples
from project_paths import installed_demo
from web_visualization.inference import Predictor
from web_visualization.server import DemoServer


class DemoReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        release = installed_demo()
        if release is None:
            raise RuntimeError("Install a verified demo release first. See README.md.")
        cls.manifest = release / "samples.csv"
        cls.predictor = Predictor(release / "model_full.pt", guard_path=release / "input_guard.pt",
                                  examples_manifest=cls.manifest)
        cls.original = torch.load(release / "model_full.pt", map_location="cpu",
                                  weights_only=True)["metadata"]

    def test_model_reports_the_metadata_it_actually_has(self):
        status = self.predictor.status()
        self.assertTrue(status["ready"], status["message"])
        model = status["model"]
        self.assertEqual([row["class_name"] for row in model["classes"]], self.original["classes"])
        self.assertEqual(model["validation_macro_recall"], self.original.get("validation_macro_recall"))
        self.assertEqual(model["validation_selection_score"], self.original.get("validation_selection_score"))

    def test_real_non_leaf_and_blank_never_reach_classifier(self):
        rows = select_samples(self.manifest, include_object=True)
        non_leaf = next(row for row in rows if row["source"] in {"object", "object_unseen"})
        with Image.open(non_leaf["path"]) as image:
            images = (image.convert("RGB"), Image.new("RGB", (100, 100), "green"))
        model = self.predictor.model
        for image in images:
            with self.subTest(size=image.size), patch.object(model, "forward") as forward:
                result = self.predictor.predict(image)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["predictions"], [])
                forward.assert_not_called()

    def test_http_status_samples_predictions_and_upload_error(self):
        with DemoServer(("127.0.0.1", 0), self.predictor) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(method, path, body=None):
                    with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=10)) as conn:
                        conn.request(method, path, body)
                        response = conn.getresponse()
                        return response.status, response.read()

                self.assertEqual(request("GET", "/")[0], 200)
                status, body = request("GET", "/api/status")
                self.assertEqual(status, 200)
                examples = json.loads(body)["examples"]
                self.assertEqual(len(examples), 3)
                for example in examples:
                    with self.subTest(example=example["english"]):
                        status, image_bytes = request("GET", example["url"])
                        self.assertEqual(status, 200)
                        status, body = request("POST", "/api/predict", image_bytes)
                        self.assertEqual(status, 200)
                        result = json.loads(body)
                        self.assertEqual(result["status"], "ok")
                        self.assertEqual(result["predictions"][0]["title"], example["title"])
                        scores = [row["score"] for row in result["predictions"]]
                        self.assertEqual(scores, sorted(scores, reverse=True))
                        self.assertAlmostEqual(sum(scores), 1.0, places=5)
                        self.assertGreaterEqual(result["timing_ms"]["request"], result["timing_ms"]["classifier"])
                buffer = BytesIO()
                Image.new("RGB", (40, 40), "green").save(buffer, format="PNG")
                status, body = request("POST", "/api/predict", buffer.getvalue())
                self.assertEqual(status, 200)
                rejected = json.loads(body)
                self.assertEqual(rejected["status"], "rejected")
                self.assertEqual(rejected["predictions"], [])
                self.assertEqual(request("POST", "/api/predict", b"not an image")[0], 400)
            finally:
                server.shutdown()
                thread.join()
