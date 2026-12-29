"""Run the manuscript pipeline or train SP-CMD from an existing feature pack."""

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PACKAGE = "bsr_cmd"
DATASETS = ("cifar10", "cifar20", "stl10", "imagenet10", "imagenet_dogs")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_module(module, *arguments):
    subprocess.run(
        [sys.executable, "-m", f"{PACKAGE}.{module}", *map(str, arguments)],
        cwd=ROOT,
        check=True,
    )


def run_stage(args, cfg, record):
    if args.stage in ("describe", "encode"):
        data = args.data_root.resolve()
    work = args.work.resolve()
    raw = work / "descriptions.json"
    images = work / "images"
    manifest = images / "manifest.json"
    image_features = work / "clip_images.npz"
    g0 = work / "G0_features.npz"
    pre_json = work / "tpvr_descriptions.json"
    pre_features = work / "tpvr_features.npz"
    bvg = work / "bvg"
    if args.stage in ("encode", "tpvr"):
        clip = ("--clip-model", cfg["clip_model"], "--device", args.device, "--batch-size", 64)
    model = ("--provider", "qwen", "--model", cfg["vlm_model"])

    if args.stage == "describe":
        run_module(
            "baseline_snapshot.vision_model_dataset_descriptions",
            "--dataset", args.dataset, "--split", cfg["split"], "--provider", "qwen",
            "--model_name", cfg["vlm_model"], "--data_root", data,
            "--output_dir", work, "--output_file", raw,
        )
    elif args.stage == "encode":
        image_root = data / args.dataset / cfg["split"] if args.dataset.startswith("imagenet") else data
        run_module("prepare_images", "--input-json", raw, "--data-root", image_root, "--output-dir", images)
        run_module("image_features", "--input-json", raw, "--image-manifest", manifest, "--output", image_features, *clip)
        run_module("features", "--input-json", raw, "--image-features", image_features, "--output", g0, *clip)
    elif args.stage == "tpvr":
        run_module(
            "semantic_review",
            "--input-json", raw, "--image-features", image_features, "--image-manifest", manifest,
            "--output-json", pre_json, "--candidate-cache", work / "tpvr_cache.json",
            "--category-query-fraction", cfg["tpvr_fraction"], "--category-neighbors", cfg["tpvr_neighbors"],
            "--category-min-confidence", cfg["tpvr_confidence"], "--category-anchor-weight", cfg["anchor_weight"],
            "--qwen-workers", args.workers, "--qwen-max-retries", 0, "--qwen-validation-retries", 1,
            *clip, *model,
        )
        run_module("features", "--input-json", pre_json, "--image-features", image_features,
                   "--output", pre_features, "--c1-evidence", *clip)
    else:
        from bsr_cmd.common import digest

        model_dir = args.model_dir or ROOT / "models" / Path(cfg["dinov2_model"]).name
        bvg_cfg = read_json(args.bvg_config)
        if bvg_cfg["provider"] != "qwen" or bvg_cfg["model"] != cfg["vlm_model"]:
            raise SystemExit("BVG and dataset review models must match")
        record["bvg_config_sha256"] = digest(args.bvg_config)
        bvg_stage = args.stage.removeprefix("bvg-")
        extra = []
        if bvg_stage == "review":
            plan = read_json(bvg / "plan.json")
            if not plan["candidates"]:
                print("No BVG supplementary candidates. Skipping review and building G1.", flush=True)
                bvg_stage = "build"
                record["review_skipped"] = True
            else:
                limit = args.max_requests
                if limit is None:
                    limit = plan["maximum_physical_requests"]
                if limit < 1:
                    raise SystemExit("BVG review requires a positive request limit when candidates exist")
                record["request_limit"] = limit
                extra = ["--max-requests", limit]
        record["executed_stage"] = "bvg-" + bvg_stage
        if bvg_stage == "review":
            extra.extend(["--workers", args.workers])
        run_module(
            "bidirectional_visual_guard", bvg_stage,
            "--g0-features", g0, "--pre-g1-features", pre_features, "--pre-g1-json", pre_json,
            "--image-manifest", manifest, "--model-dir", model_dir.resolve(),
            "--output-dir", bvg, "--config", args.bvg_config.resolve(),
            "--device", args.device, "--batch-size", 64, *extra,
        )


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fit_arrays(image, text, labels, dataset, clusters, seed, output, overrides, inputs):
    import numpy as np
    import torch
    from bsr_cmd.common import digest, write_json
    from bsr_cmd.evaluation import evaluate
    from bsr_cmd.spcmd import (
        fit_shared_prototype_guided_cross_modal_mutual_distillation as fit_spcmd,
    )

    output.mkdir(parents=True, exist_ok=False)
    started = timestamp()
    predictions, _, report = fit_spcmd(image, text, dataset, clusters, seed, output, overrides)
    scores = evaluate(labels, predictions)
    metrics = {k: None if scores[k] is None else 100 * scores[k] for k in ("ACC", "NMI", "ARI")}
    np.savez_compressed(output / "predictions.npz", clusters=predictions)
    device = report["device"]
    result = {
        "dataset": dataset, "seed": seed, "samples": len(image), "clusters": clusters,
        "started_utc": started, "finished_utc": timestamp(), "inputs": inputs,
        "evaluated_samples": scores["evaluated_samples"], "metrics_percent": metrics,
        "objective": report["objective"], "runtime_overrides": overrides,
        "source_sha256": report["source_sha256"], "manifest_sha256": report["manifest_sha256"],
        "entrypoint_sha256": digest(Path(__file__)),
        "device": device,
        "environment": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "scikit_learn": version("scikit-learn"),
            "cuda_runtime": torch.version.cuda, "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        },
    }
    write_json(output / "run.json", result)
    print(json.dumps(result))


def train(args, cfg, config_hash):
    import torch
    from bsr_cmd.common import FeaturePack, digest

    if args.output.exists():
        raise SystemExit("Choose a new --output directory for each training run")
    torch.set_num_threads(8)
    feature_path = args.features or args.work / "bvg/G1_features.npz"
    pack = FeaturePack.load(feature_path)
    expected = (args.dataset, cfg["split"], cfg["samples"])
    actual = (pack.metadata.get("dataset"), pack.metadata.get("split"), len(pack.image))
    if actual != expected:
        raise SystemExit(f"Expected dataset, split, samples {expected}, received {actual}")
    generation = pack.metadata.get("generation")
    if generation not in ("G0", "G1") or (args.features is None and generation != "G1"):
        raise SystemExit("Expected G1 for the main workflow or G0/G1 via --features")
    provenance = pack.metadata.get("generation_provenance") or {}
    weight = provenance.get("semantic_anchor_weight")
    if args.features is None and weight is not None and weight != cfg["anchor_weight"]:
        raise SystemExit("G1 anchor weight differs from the dataset configuration")
    seed = cfg["seed"] if args.seed is None else args.seed
    inputs = {
        "split": cfg["split"], "generation": generation,
        "feature_sha256": digest(feature_path), "dataset_config_sha256": config_hash,
        "clip_model": pack.metadata.get("clip_model"),
        "semantic_anchor_weight": weight if generation == "G1" else None,
        "review_model": provenance.get("qwen_model"),
        "review_config": provenance.get("review_config"),
        "review_fingerprint": provenance.get("review_fingerprint"),
        "seed_source": "dataset_config" if args.seed is None else "command_line",
    }
    fit_arrays(pack.image, pack.text, pack.labels, args.dataset, cfg["n_clusters"],
               seed, args.output, dict(cfg["overrides"]), inputs)


def smoke(output):
    import numpy as np
    import torch
    from bsr_cmd.common import normalize

    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(3), 8)
    centers = np.eye(512, dtype=np.float32)[labels]
    image, text = (normalize(centers + rng.normal(0, 0.015, centers.shape).astype(np.float32))
                   for _ in range(2))
    fit_arrays(image, text, labels, "cifar10", 3, 42, output,
               {"EPOCHS": 2, "V2_CONTRASTIVE_CHUNK_SIZE": 12}, {"generation": "synthetic"})


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("describe", "encode", "tpvr", "bvg-prepare", "bvg-review", "bvg-build", "train"):
        p = sub.add_parser(stage, allow_abbrev=False)
        p.add_argument("dataset", choices=DATASETS)
        inputs = p.add_mutually_exclusive_group() if stage == "train" else p
        inputs.add_argument("--work", type=Path, help="default: runs/<dataset>")
        if stage in ("describe", "encode"):
            p.add_argument("--data-root", type=Path, default=ROOT / "data")
        if stage not in ("describe", "train"):
            p.add_argument("--device", default="cuda")
        if stage in ("tpvr", "bvg-review"):
            p.add_argument("--workers", type=positive, default=8)
        if stage.startswith("bvg-"):
            p.add_argument("--model-dir", type=Path, help="default: models/dinov2-base")
            p.add_argument("--bvg-config", type=Path, default=ROOT / "configs/bidirectional_visual_guard.json")
        if stage == "bvg-review":
            p.add_argument("--max-requests", type=positive)
        if stage == "train":
            inputs.add_argument("--features", type=Path)
            p.add_argument("--output", type=Path, help="new directory, default: runs/<dataset>-spcmd")
            p.add_argument("--seed", type=int)
    p = sub.add_parser("smoke", help="synthetic training check only", allow_abbrev=False)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage != "smoke" and args.work is None:
        args.work = ROOT / "runs" / args.dataset
    if args.stage == "train" and args.output is None:
        args.output = ROOT / "runs" / f"{args.dataset}-spcmd"
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.stage == "smoke":
        smoke(args.output)
        return
    from bsr_cmd.common import digest

    path = ROOT / "configs/main_results" / f"{args.dataset}.json"
    cfg = read_json(path)
    if cfg["dataset"] != args.dataset:
        raise SystemExit("Dataset name does not match the configuration file")
    config_hash = digest(path)
    if args.stage == "train":
        train(args, cfg, config_hash)
        return

    args.work.mkdir(parents=True, exist_ok=True)
    record = {
        "stage": args.stage, "dataset": args.dataset, "started_utc": timestamp(),
        "dataset_config_sha256": config_hash, "entrypoint_sha256": digest(Path(__file__)),
        "status": "failed",
    }
    for key in ("device", "workers"):
        if hasattr(args, key):
            record[key] = getattr(args, key)
    try:
        run_stage(args, cfg, record)
        record["status"] = "complete"
    finally:
        record["finished_utc"] = timestamp()
        with (args.work / "stages.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
