# Local runs

The [CIFAR-10 example](../README.md#reproduce-cifar-10) defaults to `runs/cifar10/` for preprocessing and `runs/cifar10-spcmd/` for training. Git ignores generated files in `runs/`.

| Stage | Main files relative to `--work` |
| --- | --- |
| `describe` | `descriptions.json` |
| `encode` | `images/manifest.json`, `clip_images.npz`, `G0_features.npz` |
| `tpvr` | `tpvr_descriptions.json`, `tpvr_features.npz` |
| `bvg-prepare` | `bvg/plan.json` |
| `bvg-review` | `bvg/review_state.json`, `bvg/review_cache.sqlite` |
| `bvg-build` | `bvg/G1_descriptions.json`, `bvg/G1_features.npz` |

Keep the same `--work` path throughout a run. Use a fresh work directory when regenerating features and a new `--output` directory for each training run.

`stages.jsonl` logs each preprocessing invocation, timestamps, status and configuration hashes. If the BVG plan has no candidates, the review command records a skip and runs the build directly. No review cache is needed in this case.

## Training outputs

| File | Contents |
| --- | --- |
| `run.json` | Seed and source, sample counts, feature and configuration hashes, objective weights, runtime environment and ACC/NMI/ARI in percent |
| `original_distillation_config.json` | Snapshot defaults, applied settings and five loss weights read from the model before training |
| `original_distillation_weights.pt` | Projectors, auxiliary heads and shared prototypes |
| `predictions.npz` | Cluster assignments in feature-pack order |

Only samples with known labels contribute to evaluation. Metrics are null if no labels are available. Keep the input features and configuration alongside the records for future checks.
