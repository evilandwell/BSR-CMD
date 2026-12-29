"""Offline routing and record checks. No model, dataset or subprocess is used."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import reproduce
from .. import baseline, spcmd
from ..baseline_snapshot.vision_model_config import VisionModelConfig
from ..bidirectional_visual_guard import BidirectionalConfig
from ..category_consensus_review import PUBLIC_CATEGORIES
from ..common import digest, read_json


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_dataset_registry_and_description_settings_match(self):
        expected = {"cifar10", "cifar20", "stl10", "imagenet10", "imagenet_dogs"}
        directory = reproduce.ROOT / "configs/main_results"
        self.assertEqual({p.stem for p in directory.glob("*.json")}, expected)
        self.assertEqual(set(reproduce.DATASETS), expected)
        for mapping in (PUBLIC_CATEGORIES, VisionModelConfig.DATASET_CLASSES,
                        VisionModelConfig.DATASET_CLASS_IDS, VisionModelConfig.DATASET_SIZES,
                        VisionModelConfig.DATASET_PROMPT_RULES):
            self.assertEqual(set(mapping), expected)
        for name in expected:
            with self.subTest(dataset=name):
                cfg = read_json(directory / f"{name}.json")
                self.assertEqual(tuple(VisionModelConfig.DATASET_CLASSES[name]), PUBLIC_CATEGORIES[name])
                self.assertEqual(len(PUBLIC_CATEGORIES[name]), cfg["n_clusters"])
                self.assertEqual(VisionModelConfig.DATASET_SIZES[name][cfg["split"]], cfg["samples"])

    def test_dataset_configs_reach_the_snapshot(self):
        baseline.verify_snapshot()
        config_type = baseline._load_module(
            "_test_config", baseline.SNAPSHOT / "dis_config.py"
        ).DistillationConfig
        bvg = BidirectionalConfig(**read_json(
            reproduce.ROOT / "configs/bidirectional_visual_guard.json"
        )).validate()
        for dataset in reproduce.DATASETS:
            with self.subTest(dataset=dataset):
                cfg = read_json(reproduce.ROOT / f"configs/main_results/{dataset}.json")
                self.assertEqual(cfg["dataset"], dataset)
                self.assertEqual(cfg["vlm_model"], bvg.model)
                config, _ = baseline._make_config(
                    config_type, dataset, cfg["n_clusters"], cfg["seed"], self.work,
                    cfg["overrides"], actual_samples=cfg["samples"],
                )
                self.assertEqual(vars(config), vars(config_type(dataset)))
                self.assertEqual(config.NUM_SAMPLES, cfg["samples"])
                self.assertEqual(config.RANDOM_SEED, cfg["seed"])
                self.assertEqual(config.N_CLUSTERS, cfg["n_clusters"])
                for key, value in cfg["overrides"].items():
                    self.assertEqual(getattr(config, key), value)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            baseline._make_config(config_type, "cifar10", 10, 43, self.work,
                                  {"LAMBDA_CLUSTER": 0.5})

    def test_default_paths_and_stage_specific_options(self):
        for stage in ("describe", "encode", "tpvr", "bvg-prepare", "bvg-review", "bvg-build", "train"):
            args = reproduce.parse_args([stage, "cifar10"])
            self.assertEqual(args.work, reproduce.ROOT / "runs/cifar10")
        self.assertEqual(args.output, reproduce.ROOT / "runs/cifar10-spcmd")
        for stage, option in (("describe", "--device"), ("encode", "--workers"),
                              ("bvg-build", "--max-requests"), ("tpvr", "--review-fraction"),
                              ("train", "--anchor-weight")):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                reproduce.parse_args([stage, "cifar10", option, "1"])

    def stage(self, name, *extra):
        with patch.object(reproduce, "run_module") as run, redirect_stdout(io.StringIO()):
            reproduce.main([name, "cifar10", "--work", str(self.work), *extra])
        return [call.args for call in run.call_args_list]

    def test_main_commands(self):
        self.assertEqual(self.stage("describe")[0][0], "baseline_snapshot.vision_model_dataset_descriptions")
        self.assertEqual([a[0] for a in self.stage("encode")], ["prepare_images", "image_features", "features"])
        tpvr, encode = self.stage("tpvr")
        self.assertEqual(tpvr[0], "semantic_review")
        self.assertEqual(tpvr[tpvr.index("--category-anchor-weight") + 1], 0.6)
        self.assertIn("--c1-evidence", encode)
        prepare, = self.stage("bvg-prepare")
        self.assertEqual(prepare[prepare.index("--model-dir") + 1], reproduce.ROOT / "models/dinov2-base")
        self.assertEqual(self.stage("bvg-build")[0][1], "build")

    def test_review_with_and_without_candidates(self):
        (self.work / "bvg").mkdir()
        plan = self.work / "bvg/plan.json"
        plan.write_text('{"candidates": []}', encoding="utf-8")
        build, = self.stage("bvg-review")
        self.assertEqual(build[:2], ("bidirectional_visual_guard", "build"))
        self.assertNotIn("--max-requests", build)
        plan.write_text('{"candidates": [{}], "maximum_physical_requests": 4}', encoding="utf-8")
        review, = self.stage("bvg-review")
        self.assertEqual(review[1], "review")
        self.assertEqual(review[review.index("--max-requests") + 1], 4)
        limited, = self.stage("bvg-review", "--max-requests", "2")
        self.assertEqual(limited[limited.index("--max-requests") + 1], 2)
        events = [json.loads(line) for line in (self.work / "stages.jsonl").read_text().splitlines()]
        self.assertTrue(events[0]["review_skipped"])
        self.assertEqual(events[0]["executed_stage"], "bvg-build")
        self.assertEqual(events[2]["request_limit"], 2)

    def test_failed_stage_logs_status_without_error_payload(self):
        with patch.object(reproduce, "run_module", side_effect=ValueError("private detail")), \
                self.assertRaises(ValueError):
            reproduce.main(["describe", "cifar10", "--work", str(self.work)])
        log = (self.work / "stages.jsonl").read_text()
        self.assertEqual(json.loads(log)["status"], "failed")
        self.assertNotIn("private detail", log)

    def test_training_record_uses_pack_identity_and_actual_seed(self):
        path = self.work / "features.npz"
        path.write_bytes(b"fixture")
        pack = SimpleNamespace(
            metadata={"dataset": "cifar10", "split": "train", "generation": "G1",
                      "generation_provenance": {"semantic_anchor_weight": 0.6}},
            image=range(50000), text=range(50000), labels=np.full(50000, -1, dtype=np.int64),
        )
        torch = SimpleNamespace(set_num_threads=lambda n: None, get_num_threads=lambda: 8,
                                __version__="fixture", version=SimpleNamespace(cuda=None))
        report = {"objective": {"weights": {"marginal_balance": 0.5}}, "device": "cpu",
                  "source_sha256": "fixture", "manifest_sha256": "fixture"}
        for seed, origin in ((43, "dataset_config"), (12, "command_line")):
            out = self.work / str(seed)
            args = ["train", "cifar10", "--features", str(path), "--output", str(out)]
            if origin == "command_line":
                args.extend(["--seed", str(seed)])
            with patch.dict("sys.modules", {"torch": torch}), \
                    patch("bsr_cmd.common.FeaturePack.load", return_value=pack), \
                    patch.object(spcmd, "fit_shared_prototype_guided_cross_modal_mutual_distillation",
                                 return_value=(np.zeros(len(pack.labels), dtype=np.int64), None, report)) as fit, redirect_stdout(io.StringIO()):
                reproduce.main(args)
                self.assertEqual(fit.call_args.args[4], seed)
                with self.assertRaises(SystemExit):
                    reproduce.main(args)
                fit.assert_called_once()
            saved = read_json(out / "run.json")
            self.assertEqual(saved["seed"], seed)
            self.assertEqual(saved["inputs"]["feature_sha256"], digest(path))
            self.assertEqual(saved["inputs"]["seed_source"], origin)
            self.assertEqual(saved["objective"], report["objective"])
            self.assertEqual(saved["evaluated_samples"], 0)
            self.assertIsNone(saved["metrics_percent"]["ACC"])
