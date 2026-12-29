"""Export Qwen-dataset images in their sequential order for evidence scoring.

No model inference, label-based query or dataset download. IDs must be sequential
indices emitted by vision_model_dataset_descriptions.py. Boxes/masks can then be added
to the manifest, or inferred when semantic_review is run with --detector-model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import digest, records, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="CIFAR/STL cache root, or exact ImageNet split directory",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Image export preserves dataset ordering; it does not consume text attributes.
    document, rows, ids = records(args.input_json, require_intrinsic=False)
    if ids.tolist() != [str(i) for i in range(len(ids))]:
        raise ValueError(
            "Exporter requires original sequential sample IDs; supply a manifest for custom IDs"
        )
    if args.output_dir.exists():
        raise FileExistsError("Choose a new export directory")
    from torchvision.datasets import CIFAR10, CIFAR100, STL10, ImageFolder
    from tqdm import tqdm

    dataset, split = document["dataset"], document["split"]
    if dataset in {"cifar10", "cifar20"}:
        if split not in {"train", "test"}:
            raise ValueError("CIFAR split must be train or test")
        dataset_type = CIFAR10 if dataset == "cifar10" else CIFAR100
        source = dataset_type(
            str(args.data_root), train=split == "train", download=False,
        )
    elif dataset == "stl10":
        if split not in {"train", "test"}:
            raise ValueError("STL baseline split must be train or test")
        source = STL10(str(args.data_root), split=split, download=False)
    elif dataset in {"imagenet10", "imagenet_dogs", "folder"}:
        source = ImageFolder(str(args.data_root))
    else:
        raise ValueError("Unsupported dataset; supply your own image manifest")
    if len(source) < len(rows):
        raise ValueError("Source dataset has fewer samples than the JSON")
    args.output_dir.mkdir(parents=True)
    entries = []
    for i, sample_id in enumerate(tqdm(
            ids, total=len(ids), desc="导出图片", unit="张", dynamic_ncols=True)):
        image, _unused_label = source[i]
        path = args.output_dir / f"{i:08d}.png"
        with image.convert("RGB") as rgb:
            # Derived evidence PNGs need pixel data, not inherited ICC/EXIF metadata.
            # Large JPEG ICC profiles can exceed Pillow's PNG decompression limit.
            rgb.info.clear()
            rgb.save(path)
        entries.append({"sample_id": str(sample_id), "path": path.name})
    write_json(args.output_dir / "manifest.json", {
        "dataset": dataset, "split": split, "source_json_sha256": digest(args.input_json),
        "ordering": "original dataset sequential prefix; labels excluded",
        "images": entries,
    })
    print(f"Saved image manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
