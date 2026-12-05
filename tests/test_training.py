import contextlib
from dataclasses import replace
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

from data_processing.data import LeafDataset, make_loader, split_fingerprint
from model_training import train
from model_training.config import Hyperparameters, Settings
from model_training.engine import evaluate_conditions, run_epoch
from model_training.input_guard import accepted_tomato
from model_training.optimize import OptimizationOptions, prepare_baseline
from model_training.train_input_guard import calibrate

CLASSES = ["Tomato___Bacterial_spot", "Tomato___healthy"]


def make_frame():
    return pd.DataFrame([{"image_id": f"{index}.jpg", "leaf_id": f"leaf{index}",
                          "class": CLASSES[index % 2], "label": index % 2,
                          "split": ("train", "val", "test")[index // 2]} for index in range(6)])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.frame = make_frame()
        self.settings = replace(Settings(), image_size=56, workers=0, eval_workers=0, amp=False)

    def test_baseline_rejects_a_changed_split_and_accepts_its_legacy_manifest(self):
        checkpoint = self.root / "model_full.pt"
        digest = split_fingerprint(self.frame)
        self.assertEqual(digest, split_fingerprint(self.frame.iloc[::-1]))
        metadata = dict(architecture="resnet18", representation="color", classes=CLASSES,
                        image_size=56, split_seed=42, split_sha256=digest)
        torch.save(dict(metadata=metadata), checkpoint)
        options = OptimizationOptions(checkpoint, device="cpu")
        reordered = self.frame.iloc[::-1].reset_index(drop=True)
        self.assertEqual(prepare_baseline(options, self.settings, (reordered, CLASSES))[-1], digest)
        changed = self.frame.copy()
        changed.loc[0, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "differs from the baseline"):
            prepare_baseline(options, self.settings, (changed, CLASSES))
        metadata.pop("split_sha256")
        torch.save(dict(metadata=metadata), checkpoint)
        with self.assertRaisesRegex(ValueError, "original split manifest"):
            prepare_baseline(options, self.settings, (self.frame, CLASSES))
        self.frame.to_csv(checkpoint.with_suffix(".split.csv"), index=False)
        self.assertEqual(prepare_baseline(options, self.settings, (self.frame, CLASSES))[-1], digest)

    def test_optimize_receives_the_color_resnet_baseline_from_the_current_run(self):
        output = self.root / "result"
        output.mkdir()
        weights = self.root / "weights"
        selected = []

        def record_run(frame, names, representation, model, augmentation, seed, *args, **kwargs):
            if kwargs["optimization_baseline"] is not None:
                selected.append((representation, model, kwargs["optimization_baseline"]))
            return [dict(f1=.5)], []

        arguments = ["train", "--models", "cnn", "resnet18", "--representations", "grayscale",
                     "color", "--seeds", "42", "--no-plots", "--no-tune", "--optimize",
                     "--optimization-candidate-epochs", "1", "--optimization-final-epochs", "2"]
        with patch.object(sys, "argv", arguments), patch.object(train, "WEIGHTS_DIR", weights), \
                patch.object(train, "prepare_data", return_value=(self.frame, CLASSES)), \
                patch.object(train, "select_device", return_value=torch.device("cpu")), \
                patch.object(train, "create_result_directory", return_value=output), \
                patch.object(train, "run_experiment", side_effect=record_run), \
                patch.object(train, "summarize"), patch.object(train, "run_optimization") as run, \
                contextlib.redirect_stdout(StringIO()):
            train.main()
        self.assertEqual([(color, model) for color, model, _ in selected], [("color", "resnet18")])
        options, _, run_output = run.call_args.args
        self.assertEqual(options.baseline, selected[0][2].path)
        self.assertEqual(selected[0][2].split_sha256, split_fingerprint(self.frame))
        self.assertEqual((options.candidate_epochs, options.final_epochs), (1, 2))
        self.assertEqual(run_output, output / "optimization")

    def test_shared_decoding_matches_one_pass_per_condition(self):
        paths = []
        for index in range(len(self.frame)):
            path = self.root / f"{index}.png"
            Image.new("RGB", (40, 50), (20 + index * 35, 90, 100)).save(path)
            paths.append(str(path))
        frame = self.frame.assign(color=paths)
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)).eval()
        device = torch.device("cpu")
        hp = Hyperparameters(batch_size=2)
        conditions = (("clean", 0), ("brightness", 0.6), ("jpeg", 30))
        with patch.object(LeafDataset, "open_image", wraps=LeafDataset.open_image) as opens:
            actual, timing = evaluate_conditions(model, frame, CLASSES, "color", self.settings,
                                                  hp, device, conditions)
        self.assertEqual(opens.call_count, len(frame))
        self.assertEqual(set(timing), {"read_wait_seconds", "transform_seconds", "model_seconds"})
        for condition, (scores, y, pred) in zip(conditions, actual):
            loader = make_loader(frame, "color", self.settings, hp, 42, condition=condition)
            loss, expected_y, expected_pred = run_epoch(model, loader, device, False, nn.CrossEntropyLoss())
            np.testing.assert_array_equal(y, expected_y)
            np.testing.assert_array_equal(pred, expected_pred)
            self.assertAlmostEqual(scores["loss"], loss, places=6)

    def test_gate_calibration_counts_the_same_quality_rejections_as_the_website(self):
        frame = pd.DataFrame(dict(label=[0, 0, 2, 2],
                                  source=["tomato", "tomato", "object", "object"],
                                  category=["leaf", "leaf", "box", "box"]))
        probabilities = np.array([[.9, .05, .05], [.97, .01, .02],
                                  [.99, .005, .005], [.03, .02, .95]], dtype=np.float32)
        detail_ok = np.array([True, False, False, True])
        rank, threshold, _, report = calibrate(frame, probabilities, detail_ok)
        self.assertEqual(threshold, .5)
        self.assertEqual(rank, (.5, 0))
        self.assertEqual(report["object"]["accepted"], 0)
        torch_rule = accepted_tomato(torch.from_numpy(probabilities), torch.from_numpy(detail_ok), threshold)
        self.assertEqual(torch_rule.tolist(), [True, False, False, False])
