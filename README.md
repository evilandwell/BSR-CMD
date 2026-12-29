# BSR-CMD

Code for **Deep Image Clustering via Bidirectional Semantic Review and Cross-Modal Mutual Distillation**.

BVNSR refines image descriptions through two-pass VLM review and visual neighborhood verification, then encodes them with category anchors. SP-CMD learns image and text representations using shared prototypes and mutual distillation. At inference, K-means clusters the fused representations.

## Setup

Use Python 3.10+ and install PyTorch and torchvision compatible with your CUDA version. Run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

- Set `DASHSCOPE_API_KEY` in your environment or copy `.env.example` to `.env` and enter your key locally. Description generation and review send images to the Qwen API and may incur charges.
- Place the [DINOv2-Base model files](models/dinov2-base/README.md) in `models/dinov2-base/`. CLIP ViT-B/32 uses its own model cache.

## Reproduce CIFAR-10

Run the commands in order from the repository root. The first command downloads the CIFAR-10 training set to `data/` if needed. See the [dataset guide](data/README.md) and [experiment configurations](configs/main_results/) for all five datasets.

Use `reproduce.py` as the entry point for every stage. The files under `bsr_cmd/baseline_snapshot/` are internal dependencies.

The default work directory is `runs/cifar10/`. Use the same `--work` value for every stage if you change it. Start with a fresh work directory after changing code, models or settings.

**1. Generate descriptions, encode image–text pairs, and run two-pass VLM review (TPVR).**

```bash
python reproduce.py describe cifar10
python reproduce.py encode cifar10
python reproduce.py tpvr cifar10
```

**2. Prepare visual neighborhood verification (BVG).**

```bash
python reproduce.py bvg-prepare cifar10
```

Check `maximum_physical_requests` in `runs/cifar10/bvg/plan.json` before continuing. If `candidates` is empty, `bvg-review` automatically builds G1. The subsequent `bvg-build` command verifies and reuses the completed outputs.

**3. Complete verification, build G1 features, and train SP-CMD.**

```bash
python reproduce.py bvg-review cifar10
python reproduce.py bvg-build cifar10
python reproduce.py train cifar10
```

The training command uses the [dataset seed](docs/server-environment.md#training-protocol) and writes to a new `runs/cifar10-spcmd/` directory by default. Use `--output` to choose a different directory and `--seed` to specify another seed. For stage-specific options, run `python reproduce.py <stage> --help`.

## Outputs

- `runs/cifar10/descriptions.json` — initial image descriptions.
- `runs/cifar10/bvg/G1_features.npz` — paired features for SP-CMD.
- `runs/cifar10/stages.jsonl` — preprocessing history and BVG routing.
- `runs/cifar10-spcmd/run.json` — evaluation counts, metrics (%), seed, input fingerprints, loss weights and runtime environment.
- `runs/cifar10-spcmd/predictions.npz` — cluster assignments.

Results may vary with VLM responses and the computing environment.

[Server environment](docs/server-environment.md) · [Optional inputs](inputs/README.md) · [Local runs](runs/README.md)

The source code is released under the [MIT License](LICENSE).
