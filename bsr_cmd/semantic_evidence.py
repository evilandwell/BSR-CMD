"""Encode category anchors and retain label-free evidence in feature packs."""
from __future__ import annotations

import numpy as np
from .common import normalize
from .category_consensus_review import category_vectors, category_from_text, risk_scores


def evidence_targets(scores, support, category_ids, reviewed, temperature=.05):
    scores = np.asarray(scores, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    ids = np.asarray(category_ids, dtype=np.int64)
    reviewed = np.asarray(reviewed, dtype=bool)
    n, k = scores.shape
    if (support.shape != scores.shape or ids.shape != (n,) or reviewed.shape != (n,)
            or not np.isfinite(scores).all() or not np.isfinite(support).all()
            or np.any((support < 0) | (support > 1)) or np.any((ids < -1) | (ids >= k))
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid category evidence")
    logits = (scores - scores.max(axis=1, keepdims=True)) / temperature
    image_probability = np.exp(logits)
    image_probability /= image_probability.sum(axis=1, keepdims=True)
    neighbor_probability = support / np.maximum(support.sum(axis=1, keepdims=True), 1e-8)
    onehot = np.zeros_like(scores)
    known = ids >= 0
    idx = np.flatnonzero(known)
    onehot[idx, ids[idx]] = 1
    probability = .5 * onehot + .25 * image_probability + .25 * neighbor_probability
    probability /= probability.sum(axis=1, keepdims=True)
    reliability = np.zeros(n, dtype=np.float32)
    own = support[idx, ids[idx]]
    margin = scores[idx, ids[idx]] - scores.max(axis=1)[idx]
    # Unreviewed observations need BOTH image and neighbors to agree.
    agrees = (scores[idx].argmax(axis=1) == ids[idx]) & (own >= .5)
    # Two-pass VLM correction can tolerate a tiny CLIP ambiguity, not conflict.
    verified = reviewed[idx] & (margin >= -.03) & (own >= .2)
    active = agrees | verified
    reliability[idx[active]] = np.sqrt(own[active]) * np.exp(margin[active] / .05)
    return probability.astype(np.float32), reliability


def encode_evidence(encoder, rows, descriptions, image, categories, anchor_weight=.6,
                    encoding="uniform_v2", neighbors=30):
    if encoding != "uniform_v2":
        raise ValueError("Unknown evidence encoding")
    if not np.isfinite(anchor_weight) or not 0 <= anchor_weight <= 1:
        raise ValueError("anchor_weight must be in [0,1]")
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("neighbors must be a positive integer")
    names = [r.get("semantic_category") or category_from_text(t, categories)
             for r, t in zip(rows, descriptions)]
    ids = np.array([categories.index(c) if c in categories else -1 for c in names])
    text = encoder.texts(descriptions, truncate=True, progress_desc="C1证据文本编码")
    anchors = category_vectors(encoder, categories)
    _, scores, support = risk_scores(image, text, ids, anchors, neighbors)
    reviewed = np.array([bool(r.get("category_review", {}).get("accepted")) for r in rows])
    probabilities, reliability = evidence_targets(scores, support, ids, reviewed)
    known = ids >= 0
    weight = anchor_weight
    text[known] = normalize((1-weight)*text[known] + weight*anchors[ids[known]])
    report = {"method": "uniform_category_encoding_reliability_gated_teacher_v2",
              "active_samples": int((reliability > 0).sum()),
              "reviewed_active_samples": int(((reliability > 0) & reviewed).sum()),
              "mean_anchor_weight": float(anchor_weight*known.mean()),
              "encoding_weight": float(anchor_weight),
              "public_taxonomy_used": True, "labels_used": False}
    return text, anchors, probabilities, reliability, report
