# Optional inputs

The [full CIFAR-10 workflow](../README.md#reproduce-cifar-10) generates its own descriptions and features. No precomputed files are required.

## Reuse initial descriptions

Place a complete `descriptions.json` from the same CIFAR-10 training split in `runs/cifar10/`. Prepare the [matching images](../data/README.md) in the original order, then start with `encode` and continue through training. TPVR and BVG may still call the Qwen API.

## Train from G1 features

Place a compatible CIFAR-10 G1 feature pack in `inputs/G1_features.npz`. From the repository root, run the following command to skip preprocessing and VLM calls.

```bash
python reproduce.py train cifar10 --features inputs/G1_features.npz --output runs/cifar10-from-g1
```

The `--features` option also accepts standard G0 packs for training on the initial features. Experimental adapter packs are not supported. Use a new [output directory](../runs/README.md) for each training run.
