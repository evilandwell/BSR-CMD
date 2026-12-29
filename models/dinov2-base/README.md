# DINOv2-Base

BVG uses a local copy of `facebook/dinov2-base` to extract visual neighborhood features. Place these files from the same model snapshot in `models/dinov2-base/`.

- `config.json`
- `preprocessor_config.json`
- `model.safetensors`

All three BVG commands use this directory by default. To use another location, pass the same `--model-dir` to each command. CLIP ViT-B/32 uses its own cache. Git ignores downloaded model files in this directory.

[Reproduction steps](../../README.md#reproduce-cifar-10) · [Recorded model versions](../../docs/server-environment.md#model-versions)
