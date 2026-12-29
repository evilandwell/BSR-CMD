# ImageNet-10 training split

Place 1,300 training images per class in `data/imagenet10/train/<WNID>/` for a total of 13,000 images. Use the 10 WordNet IDs (WNIDs) listed under `imagenet10` in the [subset registry](../../../bsr_cmd/baseline_snapshot/imagenet_subsets.py).

For example, place king penguin images in `data/imagenet10/train/n02056570/`. Keep the same files and ordering for description generation and feature encoding.

[Dataset guide](../../README.md) · [ImageNet-10 configuration](../../../configs/main_results/imagenet10.json)
