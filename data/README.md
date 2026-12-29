# Datasets

The [reproduction commands](../README.md#reproduce-cifar-10) use `data/` by default. If you set `--data-root`, use the same path for `describe` and `encode`. All five [dataset configurations](../configs/main_results/) use the training split.

| Dataset | Command argument | Images | Preparation |
| --- | --- | ---: | --- |
| CIFAR-10 | `cifar10` | 50,000 | Download through torchvision |
| CIFAR-20 | `cifar20` | 50,000 | Use the 20 coarse classes of CIFAR-100 |
| STL-10 | `stl10` | 5,000 | Download through torchvision |
| ImageNet-10 | `imagenet10` | 13,000 | [Prepare 10 class folders](imagenet10/train/README.md) |
| ImageNet-Dogs | `imagenet_dogs` | 19,500 | [Prepare 15 breed folders](imagenet_dogs/train/README.md) |

For CIFAR-10, CIFAR-20, and STL-10, `describe` downloads any missing data through torchvision. If you [reuse descriptions](../inputs/README.md), prepare the matching images in the original order before running `encode`.

Supply both ImageNet subsets separately. Git ignores the dataset files.
