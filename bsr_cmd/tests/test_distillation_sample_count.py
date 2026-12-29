"""Feature packs use actual row counts without changing training settings."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .. import baseline
from ..common import read_json


class DistillationSampleCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline.verify_snapshot()
        cls.config_class = baseline._load_module(
            "_sample_count_frozen_config", baseline.SNAPSHOT / "dis_config.py"
        ).DistillationConfig

    def test_actual_counts_preserve_hyperparameters(self):
        with tempfile.TemporaryDirectory() as directory:
            reference, defaults = baseline._make_config(
                self.config_class, "cifar10", 10, 42, directory
            )
            reference_values = {
                k: v for k, v in vars(reference).items() if k.isupper()
            }
            for count in (50000, 10000, 137):
                with self.subTest(count=count):
                    config, original = baseline._make_config(
                        self.config_class, "cifar10", 10, 42, directory,
                        actual_samples=count,
                    )
                    self.assertEqual(original, defaults)
                    self.assertEqual(original["NUM_SAMPLES"], 50000)
                    self.assertEqual(config.NUM_SAMPLES, count)
                    effective = {
                        k: v for k, v in vars(config).items() if k.isupper()
                    }
                    expected = dict(reference_values, NUM_SAMPLES=count)
                    self.assertEqual(effective, expected)

    def test_training_receives_all_50000_rows_and_reports_effective_count(self):
        image = np.zeros((50000, 2), dtype=np.float32)
        text = np.ones((50000, 2), dtype=np.float32)
        received = {}

        class RecordingDistiller:
            lambda_align = 1.0
            lambda_mutual = lambda_pseudo = 0.3
            lambda_entropy = 0.5
            lambda_assignment_consistency = 0.2

            def __init__(self, image_dim, text_dim, config):
                received["dimensions"] = (image_dim, text_dim)
                received["config"] = config

            def train(self, image_features, text_features, true_labels):
                received.update(image=image_features, text=text_features,
                                true_labels=true_labels)

        modules = (
            SimpleNamespace(DistillationConfig=self.config_class),
            SimpleNamespace(ClusteringGuidedMutualDistillation=RecordingDistiller),
        )
        with tempfile.TemporaryDirectory() as directory, patch.object(
            baseline, "_original_modules", return_value=modules
        ):
            _, config, report = baseline._train_original_distiller(
                image, text, "cifar10", 10, 42, directory
            )
            saved = read_json(
                Path(directory) / "original_distillation_config.json"
            )
        self.assertIs(received["image"], image)
        self.assertIs(received["text"], text)
        self.assertIsNone(received["true_labels"])
        self.assertEqual(config.NUM_SAMPLES, 50000)
        self.assertEqual(saved["actual_samples"], 50000)
        self.assertEqual(saved["effective_config"]["NUM_SAMPLES"], 50000)
        self.assertEqual(saved["original_defaults"]["NUM_SAMPLES"], 50000)
        self.assertNotIn("LAMBDA_CLUSTER", saved["effective_config"])
        self.assertEqual(saved["objective"]["weights"]["marginal_balance"], 0.5)
        self.assertEqual(saved["objective"]["weights"]["pseudo_label"], 0.3)
        self.assertEqual(saved, report)

    def test_bad_pair_counts_fail_before_loading_or_training(self):
        for image_count, text_count in ((50000, 49999), (0, 0), (9, 9)):
            with self.subTest(counts=(image_count, text_count)), patch.object(
                baseline, "_original_modules"
            ) as load:
                with self.assertRaisesRegex(ValueError, "feature counts"):
                    baseline._train_original_distiller(
                        np.empty((image_count, 2)), np.empty((text_count, 2)),
                        "cifar10", 10, 42, "unused",
                    )
                load.assert_not_called()

    def test_count_is_inferred_and_cannot_be_overridden_to_truncate(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                baseline._make_config(
                    self.config_class, "cifar10", 10, 42, directory,
                    {"NUM_SAMPLES": 10000}, actual_samples=50000,
                )
            for count in (0, 9, 50000.0, True):
                with self.subTest(count=count):
                    with self.assertRaisesRegex(ValueError, "feature counts"):
                        baseline._make_config(
                            self.config_class, "cifar10", 10, 42, directory,
                            actual_samples=count,
                        )


if __name__ == "__main__":
    unittest.main()
