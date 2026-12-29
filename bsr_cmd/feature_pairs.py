"""Validate the G0 and TPVR feature pair for BVG."""

import numpy as np

from .common import FeaturePack, align_rows


def paired_packs(g0_path, g1_path):
    g0 = FeaturePack.load(g0_path)
    g1 = FeaturePack.load(g1_path)
    if g0.metadata.get("generation") != "G0":
        raise ValueError("g0_features 不是 G0 特征包")
    if g1.metadata.get("generation") != "G1":
        raise ValueError("g1_features 不是 G1 特征包")

    order = align_rows(g1.sample_ids, g0.sample_ids)
    for field in (
        "sample_ids", "image", "text", "attributes", "mask", "support", "labels"
    ):
        setattr(g1, field, getattr(g1, field)[order])
    for field in ("c1_probabilities", "c1_reliability"):
        value = getattr(g1, field)
        if value is not None:
            setattr(g1, field, value[order])

    for field in (
        "dataset",
        "split",
        "clip_model",
        "image_features_sha256",
        "raw_observations_sha256",
        "text_source",
    ):
        if g0.metadata.get(field) != g1.metadata.get(field):
            raise ValueError(f"G0/G1 的 {field} 不一致")
    if g0.image.shape != g1.image.shape or not np.allclose(
        g0.image, g1.image, rtol=0, atol=1e-6
    ):
        raise ValueError("G0/G1 图像特征不同，不能进行受控比较")
    if not np.array_equal(g0.labels, g1.labels):
        raise ValueError("G0/G1 评价标签不同")

    provenance = g1.metadata.get("generation_provenance") or {}
    if provenance.get("input_json_sha256") != g0.metadata.get("json_sha256"):
        raise ValueError("G1 不是由当前 G0 JSON 派生")
    if provenance.get("image_features_sha256") != g0.metadata.get(
        "image_features_sha256"
    ):
        raise ValueError("G1 贡献一使用了不同的图像特征")
    if provenance.get("method") in (
        "visual_review_description_correction", "category_consensus_visual_review"
    ):
        if provenance.get("optimized_text_field") != "aggregated_description":
            raise ValueError("视觉复核G1的聚类文本字段声明不正确")
    else:
        raise ValueError("不支持或缺失的G1贡献一方法声明")
    return {"G0": g0, "G1": g1}
