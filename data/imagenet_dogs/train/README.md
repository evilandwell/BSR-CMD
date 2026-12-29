# ImageNet-Dogs training split

Place 1,300 training images per breed in `data/imagenet_dogs/train/<WNID>/` for a total of 19,500 images. Use the 15 WordNet IDs (WNIDs) listed under `imagenet_dogs` in the [subset registry](../../../bsr_cmd/baseline_snapshot/imagenet_subsets.py).

For example, place golden retriever images in `data/imagenet_dogs/train/n02099601/`. Keep the same files and ordering for description generation and feature encoding.

[Dataset guide](../../README.md) · [ImageNet-Dogs configuration](../../../configs/main_results/imagenet_dogs.json)
