"""Canonical definitions and validation helpers for ImageNet clustering subsets."""

from pathlib import Path


# Keep WNIDs as stable machine-readable IDs and display names as metadata.
IMAGENET_SUBSETS = {
    "imagenet10": (
        ("n02056570", "king penguin"),
        ("n02085936", "Maltese dog"),
        ("n02128757", "snow leopard"),
        ("n02690373", "airliner"),
        ("n02692877", "airship"),
        ("n03095699", "container ship"),
        ("n04254680", "soccer ball"),
        ("n04285008", "sports car"),
        ("n04467665", "trailer truck"),
        ("n07747607", "orange"),
    ),
    "imagenet_dogs": (
        ("n02085936", "Maltese dog"),
        ("n02086646", "Blenheim spaniel"),
        ("n02088238", "basset hound"),
        ("n02091467", "Norwegian elkhound"),
        ("n02097130", "giant schnauzer"),
        ("n02099601", "golden retriever"),
        ("n02101388", "Brittany spaniel"),
        ("n02101556", "Clumber spaniel"),
        ("n02102177", "Welsh springer spaniel"),
        ("n02105056", "Groenendael"),
        ("n02105412", "kelpie"),
        ("n02105855", "Shetland sheepdog"),
        ("n02107142", "Doberman"),
        ("n02110958", "pug"),
        ("n02112137", "chow"),
    ),
}

# Standard clustering benchmark sizes: ImageNet train and validation subsets.
IMAGENET_SUBSET_SIZES = {
    "imagenet10": {"train": 13000, "val": 500},
    "imagenet_dogs": {"train": 19500, "val": 750},
}


def get_class_ids(dataset_name):
    return [wnid for wnid, _ in IMAGENET_SUBSETS[dataset_name]]


def get_class_names(dataset_name):
    return [name for _, name in IMAGENET_SUBSETS[dataset_name]]


def normalize_split(dataset_name, split):
    """Use ``test`` as a backward-compatible alias for ImageNet ``val``."""
    if dataset_name in IMAGENET_SUBSETS and split == "test":
        return "val"
    return split


def get_split_directory(data_root, dataset_name, split):
    normalized_split = normalize_split(dataset_name, split)
    return Path(data_root) / dataset_name / normalized_split


def validate_and_build_label_mapping(dataset_name, class_to_idx):
    """Validate WNID folders and map ImageFolder indices to canonical order."""
    expected_ids = get_class_ids(dataset_name)
    actual_ids = set(class_to_idx)
    expected_set = set(expected_ids)

    missing = sorted(expected_set - actual_ids)
    unexpected = sorted(actual_ids - expected_set)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing WNID folders: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected folders: {', '.join(unexpected)}")
        raise ValueError(f"Invalid {dataset_name} directory: {'; '.join(details)}")

    canonical_index = {wnid: index for index, wnid in enumerate(expected_ids)}
    return {
        imagefolder_index: canonical_index[wnid]
        for wnid, imagefolder_index in class_to_idx.items()
    }


def validate_sample_count(dataset_name, split, actual_count):
    """Require the complete benchmark split instead of silently using partial data."""
    normalized_split = normalize_split(dataset_name, split)
    expected_count = IMAGENET_SUBSET_SIZES[dataset_name][normalized_split]
    if actual_count != expected_count:
        raise ValueError(
            f"Invalid {dataset_name}/{normalized_split} sample count: "
            f"expected {expected_count}, found {actual_count}"
        )
