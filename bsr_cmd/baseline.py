"""Load the verified SP-CMD snapshot and run the paper training protocol."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from .common import digest, read_json, write_json

SNAPSHOT = Path(__file__).resolve().parent / "baseline_snapshot"
ALGORITHM = "shared_prototype_guided_cross_modal_mutual_distillation.py"


def verify_snapshot():
    """Verify every executable source recorded by this package's own manifest."""
    manifest_path = SNAPSHOT / "manifest.json"
    manifest = read_json(manifest_path)
    entries = manifest.get("files", []) if isinstance(manifest, dict) else []
    if not entries:
        raise ValueError(f"Qwen baseline snapshot manifest is empty: {manifest_path}")
    for entry in entries:
        path = SNAPSHOT / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Qwen baseline snapshot file is missing: {path}")
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Qwen baseline snapshot changed: {entry['file']}")
    return manifest


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load frozen module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _original_modules():
    verify_snapshot()
    config_module = _load_module("_qwen_frozen_config", SNAPSHOT / "dis_config.py")
    sentinel = object()
    previous = sys.modules.get("dis_config", sentinel)
    sys.modules["dis_config"] = config_module
    try:
        algorithm_module = _load_module(
            "_qwen_frozen_online_v2", SNAPSHOT / ALGORITHM
        )
    finally:
        if previous is sentinel:
            sys.modules.pop("dis_config", None)
        else:
            sys.modules["dis_config"] = previous
    return config_module, algorithm_module


def _make_config(
    config_class,
    dataset,
    n_clusters,
    seed,
    output_dir,
    overrides=None,
    *,
    actual_samples=None,
):
    config = config_class(dataset)
    original = vars(config).copy()
    config.N_CLUSTERS, config.RANDOM_SEED = n_clusters, seed
    if actual_samples is not None:
        if type(actual_samples) is not int or actual_samples < n_clusters:
            raise ValueError("Invalid original-distillation feature counts")
        config.NUM_SAMPLES = actual_samples
    config.apply_settings(overrides or {})
    return config, original


def _train_original_distiller(
    image,
    text,
    dataset,
    n_clusters,
    seed,
    output_dir,
    overrides=None,
):
    """Train SP-CMD with the five-loss objective."""
    if len(image) != len(text) or len(image) < n_clusters:
        raise ValueError("Invalid original-distillation feature counts")
    config_module, algorithm = _original_modules()
    config, defaults = _make_config(
        config_module.DistillationConfig,
        dataset,
        n_clusters,
        seed,
        output_dir,
        overrides,
        actual_samples=len(image),
    )
    report = {
        "implementation": ALGORITHM,
        "source_sha256": digest(SNAPSHOT / ALGORITHM),
        "config_sha256": digest(SNAPSHOT / "dis_config.py"),
        "manifest_sha256": digest(SNAPSHOT / "manifest.json"),
        "original_defaults": defaults,
        "effective_config": vars(config).copy(),
        "explicit_overrides": overrides or {},
        "actual_samples": len(image),
        "protocol": "five-loss SP-CMD -> reliability fused features -> final KMeans",
        "ground_truth_passed_to_train": False,
    }
    report["objective"] = {
        "version": "spcmd_five_loss",
        "enabled_terms": ["a", "pl", "md", "b", "as"],
    }
    distiller = algorithm.ClusteringGuidedMutualDistillation(
        image.shape[1], text.shape[1], config
    )

    report["objective"]["weights"] = {
        "alignment": distiller.lambda_align,
        "pseudo_label": distiller.lambda_pseudo,
        "mutual_distillation": distiller.lambda_mutual,
        "marginal_balance": distiller.lambda_entropy,
        "assignment_consistency": distiller.lambda_assignment_consistency,
    }
    write_json(Path(output_dir) / "original_distillation_config.json", report)
    distiller.train(image, text, true_labels=None)
    return distiller, config, report


def _save_distiller(distiller, output_dir):
    import torch

    state = {
        name: {
            key: value.detach().cpu()
            for key, value in getattr(distiller, name).state_dict().items()
        }
        for name in (
            "image_projector",
            "text_projector",
            "cluster_classifier_img",
            "cluster_classifier_txt",
        )
    }
    state["shared_prototypes"] = distiller.shared_prototypes.detach().cpu()
    torch.save(state, Path(output_dir) / "original_distillation_weights.pt")


def fit_original_distillation(image, text, dataset, n_clusters, seed, output_dir, overrides=None):
    """Fit without labels, fuse the final projections, then run K-means."""
    import torch
    from sklearn.cluster import KMeans

    distiller, config, report = _train_original_distiller(
        image, text, dataset, n_clusters, seed, output_dir, overrides
    )
    embedding = distiller.get_distilled_features(image, text)
    predictions = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=config.V2_KMEANS_N_INIT,
        max_iter=config.V2_KMEANS_MAX_ITER,
    ).fit_predict(embedding)
    _save_distiller(distiller, output_dir)
    report["device"] = str(distiller.device)
    del distiller
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions, embedding, report
