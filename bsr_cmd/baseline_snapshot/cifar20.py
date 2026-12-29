"""CIFAR-100 fine-label to CIFAR-20 coarse-label mapping."""

# torchvision.datasets.CIFAR100 uses the 100 fine labels in alphabetical order.
# The values below are the corresponding official CIFAR-100 coarse-label IDs.
CIFAR100_FINE_TO_COARSE = (
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
)


def to_cifar20_label(fine_label):
    """Return the official CIFAR-20 coarse label for a CIFAR-100 fine label."""
    if not 0 <= fine_label < len(CIFAR100_FINE_TO_COARSE):
        raise ValueError(f"CIFAR-100 fine label out of range: {fine_label}")
    return CIFAR100_FINE_TO_COARSE[fine_label]
