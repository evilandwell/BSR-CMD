"""Encode aligned G0/G1 Qwen descriptions and cached image features."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import (
    INTRINSIC,
    SCHEMA,
    FeaturePack,
    image_features,
    digest,
    implementation_hashes,
    observations_digest,
    qwen_records,
)
from .encoders import ClipEncoder

TEXT_SOURCE = "qwen_clustering_description"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--image-features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--assume-row-order", action="store_true")
    parser.add_argument("--clip-model", default="ViT-B/32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--c1-evidence", action="store_true",
                        help="Encode anchors and retain evidence for BVG (G1 only)")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError("特征包已经存在，请使用新的输出路径")
    if args.batch_size < 1:
        raise ValueError("batch-size 必须大于 0")

    print("加载 Qwen 描述 JSON 并核对样本...", flush=True)
    document, rows, ids = qwen_records(args.input_json)
    generation = document.get("generation", "G0")
    provenance = document.get("research_provenance") or {}
    visual_review_mode = provenance.get("method") == "category_consensus_visual_review"
    if generation not in ("G0", "G1") or generation == "G1" and not visual_review_mode:
        raise ValueError("Expected raw G0 or category-reviewed G1")
    field = "raw_output" if generation == "G0" else "aggregated_description"
    descriptions = [row[field] for row in rows]

    print(f"加载图像特征：{len(rows)} 个样本...", flush=True)
    image = image_features(
        args.image_features, ids, args.assume_row_order,
        dataset=document["dataset"], split=document["split"],
        clip_model=args.clip_model,
    )
    print(f"加载 CLIP：{args.clip_model}，设备：{args.device}...", flush=True)
    encoder = ClipEncoder(args.clip_model, args.device, args.batch_size)
    if image.shape[1] != encoder.dimension:
        raise ValueError("图像特征和文本编码器维度不一致")

    if generation == "G1":
        if provenance.get("clip_model") != args.clip_model:
            raise ValueError("G1 视觉证据与最终文本必须使用同一个 CLIP 模型")
        if provenance.get("image_features_sha256") != digest(args.image_features):
            raise ValueError("G1 贡献一和当前编码使用了不同的图像特征")

    lengths = [
        encoder.token_count(text)
        for text in tqdm(
            descriptions,
            desc=f"{generation} 聚类文本长度检查",
            unit="条",
            dynamic_ncols=True,
        )
    ]
    retained_g0 = [
        generation == "G1"
        and row.get("description_guard", {}).get("final_source") == "G0"
        and row.get("description_guard", {}).get("accepted") is False
        and row.get("baseline_text", {}).get("aggregated_description") == text
        for row, text in zip(rows, descriptions)
    ]
    if (
        generation == "G1"
        and any(
            length > encoder.context_length and not retained
            for length, retained in zip(lengths, retained_g0)
        )
    ):
        raise ValueError("新生成的 G1 文本超过 CLIP 上限；仅原样保留的 G0 可截断")

    text = encoder.texts(
        descriptions,
        truncate=(
            generation == "G0"
            or any(retained_g0)
        ),
        progress_desc=f"{generation} 聚类文本编码",
    )
    c1_anchors = c1_probabilities = c1_reliability = c1_report = None
    if args.c1_evidence:
        from .semantic_evidence import encode_evidence
        from .category_consensus_review import PUBLIC_CATEGORIES
        if generation != "G1" or not visual_review_mode:
            raise ValueError("--c1-evidence requires a visual/category-reviewed G1 JSON")
        text, c1_anchors, c1_probabilities, c1_reliability, c1_report = encode_evidence(
            encoder, rows, descriptions, image, PUBLIC_CATEGORIES[document["dataset"]],
            float(provenance["semantic_anchor_weight"]),
            encoding=provenance.get("evidence_encoding", "uniform_v2"),
            neighbors=provenance.get("review_config", {}).get("neighbors", 30))
        print(f"C1组合证据：{c1_report}", flush=True)
    elif generation == "G1" and provenance.get("method") == "category_consensus_visual_review":
        from .category_consensus_review import encode_category_text
        text = encode_category_text(encoder, descriptions,
            [row.get("semantic_category") for row in rows],
            provenance["public_candidate_categories"],
            float(provenance["semantic_anchor_weight"]))
    attributes = np.zeros(
        (len(rows), len(INTRINSIC), encoder.dimension), dtype=np.float32
    )
    mask = np.zeros((len(rows), len(INTRINSIC)), dtype=bool)
    support = np.zeros((len(rows), len(INTRINSIC)), dtype=np.float32)
    labels = np.asarray(
        [int(row.get("true_label_index", -1)) for row in rows],
        dtype=np.int64,
    )
    metadata = {
        "schema": SCHEMA,
        "pipeline_schema": "qwen_raw_research_v1",
        "generation": generation,
        "dataset": document["dataset"],
        "split": document["split"],
        "clip_model": args.clip_model,
        "implementation_sha256": implementation_hashes(),
        "json_path": str(args.input_json.resolve()),
        "json_sha256": digest(args.input_json),
        "raw_observations_sha256": observations_digest(rows),
        "image_features_sha256": digest(args.image_features),
        "image_model_identity": (
            "row_order_assumed" if args.image_features.suffix.lower() == ".npy"
            else "sample_ids_aligned; model checked when metadata is available"
        ),
        "assumed_image_row_order": args.assume_row_order,
        "text_source": TEXT_SOURCE,
        "physical_text_field": field,
        "attribute_source": "none_for_minimal_qwen_g0" if generation == "G0" else "none_for_direct_reviewed_text",
        "truncated_descriptions": sum(
            length > encoder.context_length for length in lengths
        ),
        "retained_G0_descriptions": sum(retained_g0),
        "excluded_attributes": [],
        "phrase_residual": None,
        "generation_provenance": provenance or None,
        "c1_evidence": c1_report,
    }
    print(f"保存特征包：{args.output}", flush=True)
    FeaturePack(
        ids,
        image,
        text,
        attributes,
        mask,
        support,
        labels,
        metadata,
        c1_anchor_vectors=c1_anchors,
        c1_probabilities=c1_probabilities,
        c1_reliability=c1_reliability,
    ).save(args.output)
    print(f"已保存 {generation} 特征包：{args.output}")


if __name__ == "__main__":
    main()
