"""Shared prototype-guided cross-modal mutual distillation."""

from .baseline import fit_original_distillation


def fit_shared_prototype_guided_cross_modal_mutual_distillation(
    image, text, dataset, n_clusters, seed, output_dir, overrides=None
):
    return fit_original_distillation(
        image, text, dataset, n_clusters, seed, output_dir, overrides
    )
