import numpy as np


def evaluate(labels, predictions):
    """Evaluate clusters after fitting; labels never enter a fitting function."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.shape != predictions.shape:
        raise ValueError("Evaluation arrays must have equal shapes")
    known = labels >= 0
    if not known.any():
        return {
            "evaluated_samples": 0,
            "ACC": None,
            "NMI": None,
            "ARI": None,
        }
    labels, predictions = labels[known], predictions[known]
    _, label_index = np.unique(labels, return_inverse=True)
    _, prediction_index = np.unique(predictions, return_inverse=True)
    counts = np.zeros(
        (label_index.max() + 1, prediction_index.max() + 1),
        dtype=np.int64,
    )
    np.add.at(counts, (label_index, prediction_index), 1)
    left, right = linear_sum_assignment(-counts)
    return {
        "evaluated_samples": int(known.sum()),
        "ACC": float(counts[left, right].sum() / len(labels)),
        "NMI": float(normalized_mutual_info_score(labels, predictions)),
        "ARI": float(adjusted_rand_score(labels, predictions)),
    }
