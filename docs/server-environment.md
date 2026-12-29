# Reproduction environment

The manuscript reports an NVIDIA Tesla V100-SXM2-32GB GPU. The separate server check below used a Tesla P40 to run SP-CMD on [precomputed G1 features](../inputs/README.md) with the [STL-10 configuration](../configs/main_results/stl10.json).

## Previous server check

| Component | Recorded version or device |
| --- | --- |
| Operating system | Linux |
| Python | 3.10.14 |
| GPU | NVIDIA Tesla P40 |
| NVIDIA driver | 580.196.07 |
| PyTorch CUDA runtime | 11.8 |
| cuDNN | 9.1.0 |
| PyTorch | 2.7.1+cu118 |
| torchvision | 0.22.1+cu118 |

This check predates the repository cleanup. It covered SP-CMD training and clustering on 5,000 images with seed 42 for 100 epochs. It skipped VLM calls and feature extraction.

## Dependencies

Install from the repository root using the [standard setup](../README.md#setup).

```bash
python -m pip install -r requirements.txt
```

Choose a PyTorch and torchvision build compatible with your hardware. The table above records the builds used in the previous server check. The other direct dependency versions observed in that environment are listed below for reference.

| Package | Recorded version |
| --- | --- |
| numpy | 1.26.4 |
| scipy | 1.14.0 |
| scikit-learn | 1.5.1 |
| Pillow | 10.4.0 |
| matplotlib | 3.9.1 |
| tqdm | 4.66.4 |
| ftfy | 6.3.1 |
| regex | 2026.2.28 |
| transformers | 5.3.0 |
| openai | 2.34.0 |
| python-dotenv | 1.2.2 |
| safetensors | 0.7.0 |

## Model versions

- CLIP ViT-B/32 — CLIP 1.0, commit `ded190a052fdf4585bd685cee5bc96e0310d2c93`.
- [DINOv2-Base](../models/dinov2-base/README.md) — cached `facebook/dinov2-base` snapshot `f9e44c814b77203eaa57a6bdbbd535f21ede1415`.
- Qwen — the [experiment configurations](../configs/main_results/) specify `qwen3.8-flash`. This API identifier does not pin a model revision.

## Training protocol

The [dataset files](../configs/main_results/) define the split, sample count, number of clusters, seed, review settings and training overrides. The [BVG file](../configs/bidirectional_visual_guard.json) defines neighborhood and review thresholds. BVG uses the anchor weight and neighbor count recorded by TPVR.

The legacy experiment script documents the default seeds as the highest-ACC runs among seeds 42–46, with ties resolved in favor of the smaller seed. The configuration values match that script. The original run logs have not been independently checked here. The reproduction command trains once with the specified seed and never searches over evaluation scores.

The frozen SP-CMD implementation fixes the pseudo-label and marginal balance weights at 0.3 and 0.5. The other three weights come from `V2_LAMBDA_ALIGN`, `LAMBDA_MUTUAL` and `V2_LAMBDA_ASSIGNMENT_CONSISTENCY`. Check `objective.weights` in the [training record](../runs/README.md) for the values used.
