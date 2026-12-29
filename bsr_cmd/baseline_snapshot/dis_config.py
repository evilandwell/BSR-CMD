"""SP-CMD settings shared by the five reproduction configurations."""

import json
import math
from pathlib import Path


CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs" / "main_results"
TRAINING_KEYS = frozenset({
    "EPOCHS", "V2_CONTRASTIVE_CHUNK_SIZE", "LAMBDA_MUTUAL",
    "MUTUAL_TEMPERATURE", "V2_LAMBDA_ALIGN", "V2_BALANCE_TEMPERATURE",
    "V2_LAMBDA_ASSIGNMENT_CONSISTENCY", "V2_ASSIGNMENT_TEMPERATURE",
})


class DistillationConfig:
    """Use the dataset JSON for every dataset-dependent training default."""

    def __init__(self, dataset=None):
        if dataset is None:
            raise SystemExit("Use python reproduce.py train <dataset> with a G1 feature pack.")
        if dataset not in {p.stem for p in CONFIG_ROOT.glob("*.json")}:
            raise ValueError(f"Unknown dataset: {dataset}")
        cfg = json.loads((CONFIG_ROOT / f"{dataset}.json").read_text(encoding="utf-8"))
        if cfg["dataset"] != dataset:
            raise ValueError("Dataset name does not match the configuration file")
        self.DATA_SOURCE = dataset
        self.NUM_SAMPLES = cfg["samples"]
        self.N_CLUSTERS = cfg["n_clusters"]
        self.RANDOM_SEED = cfg["seed"]
        self.LEARNING_RATE = 1e-3
        self.TEMPERATURE = 0.07
        self.V2_COMMON_DIM = 0
        self.V2_FALSE_NEGATIVE_START_EPOCH = 10
        self.V2_FALSE_NEGATIVE_MIN_RELIABILITY = 0.2
        self.V2_RELIABILITY_FLOOR = 0.05
        self.V2_LOG_INTERVAL = 10
        self.V2_KMEANS_N_INIT = 10
        self.V2_KMEANS_MAX_ITER = 300
        missing = TRAINING_KEYS.difference(cfg["overrides"])
        if missing:
            raise ValueError(f"Missing training settings: {sorted(missing)}")
        self.apply_settings(cfg["overrides"])

    def apply_settings(self, settings):
        unsupported = set(settings) - TRAINING_KEYS
        if unsupported:
            raise ValueError(f"Unsupported training settings: {sorted(unsupported)}")
        for key, value in settings.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid training setting: {key}")
            if key in ("EPOCHS", "V2_CONTRASTIVE_CHUNK_SIZE") and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
            setattr(self, key, value)
        for key in ("N_CLUSTERS", "NUM_SAMPLES"):
            value = getattr(self, key)
            if type(value) is not int or value < 2:
                raise ValueError(f"Invalid {key}")
        if self.NUM_SAMPLES < self.N_CLUSTERS:
            raise ValueError("Sample count cannot be smaller than cluster count")
        if type(self.RANDOM_SEED) is not int or not 0 <= self.RANDOM_SEED < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        for key in ("EPOCHS", "V2_CONTRASTIVE_CHUNK_SIZE", "MUTUAL_TEMPERATURE",
                    "V2_ASSIGNMENT_TEMPERATURE", "V2_BALANCE_TEMPERATURE"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
