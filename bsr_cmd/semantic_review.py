"""Run two-pass VLM review on the selected image-description pairs."""

import argparse
from pathlib import Path

from .common import PIPELINE_SCHEMA, digest, image_features, qwen_records, write_json
from .encoders import ClipEncoder
from .model_provider import resolve_model
from .vlm_client import ReviewClient
from .visual_evidence import load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-json", "image-features", "image-manifest", "output-json"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--clip-model", default="ViT-B/32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--assume-row-order", action="store_true")
    parser.add_argument("--category-query-fraction", type=float, default=0.20)
    parser.add_argument("--category-neighbors", type=int, default=30)
    parser.add_argument("--category-min-confidence", type=float, default=0.85)
    parser.add_argument("--category-anchor-weight", type=float, default=0.60)
    parser.add_argument("--provider", choices=("qwen", "glm", "deepseek"), default=None,
                        help="默认使用原千问；glm 使用 GLM-4.6V-FlashX；deepseek 使用百炼 deepseek-v4.1-flash-1017")
    parser.add_argument("--model", "--qwen-model", dest="qwen_model", default=None,
                        help="审查模型；未指定时按 provider 选择默认模型")
    parser.add_argument(
        "--qwen-workers",
        type=int,
        default=8,
        help="Qwen 复核并发请求数；遇到限流时调低",
    )
    parser.add_argument("--qwen-request-timeout", type=float, default=120.0)
    parser.add_argument("--qwen-max-retries", type=int, default=2)
    parser.add_argument("--qwen-validation-retries", type=int, default=2)
    parser.add_argument("--qwen-max-tokens-per-item", type=int, default=650)
    parser.add_argument(
        "--candidate-cache",
        type=Path,
        help="Create or resume a TPVR review cache",
    )
    args = parser.parse_args()
    try:
        args.provider, args.qwen_model = resolve_model(args.provider, args.qwen_model)
    except ValueError as error:
        parser.error(str(error))

    if args.output_json.exists() or args.output_json.resolve() == args.input_json.resolve():
        raise FileExistsError("请使用一个新的 G1 输出文件名")
    if (
        args.qwen_workers < 1
        or args.batch_size < 1
        or args.qwen_request_timeout <= 0
        or args.qwen_max_retries < 0
        or args.qwen_validation_retries < 0
        or args.qwen_max_tokens_per_item < 1
    ):
        raise ValueError("Qwen 并发、批量、超时、重试及缓存间隔参数不合法")
    source_document, _, ids = qwen_records(args.input_json)
    if source_document.get("generation", "G0") != "G0":
        raise ValueError("贡献一必须从冻结的 Qwen G0 原始描述开始")
    from .category_consensus_review import CategoryReviewConfig, run_category_review

    config = CategoryReviewConfig(query_fraction=args.category_query_fraction,
        neighbors=args.category_neighbors,
        minimum_confidence=args.category_min_confidence,
        anchor_weight=args.category_anchor_weight)
    config.validate()
    features = image_features(args.image_features, ids, args.assume_row_order,
        dataset=source_document["dataset"], split=source_document["split"],
        clip_model=args.clip_model)
    entries = load_manifest(args.image_manifest, ids, source_document["dataset"],
        source_document["split"], digest(args.input_json))
    encoder = ClipEncoder(args.clip_model, args.device, args.batch_size)
    client = ReviewClient(model=args.qwen_model,
        provider=args.provider,
        request_timeout=args.qwen_request_timeout, max_retries=args.qwen_max_retries,
        validation_retries=args.qwen_validation_retries,
        max_tokens=max(600, args.qwen_max_tokens_per_item))
    provenance = {"schema": PIPELINE_SCHEMA, "clip_model": args.clip_model,
        "input_json_sha256": digest(args.input_json),
        "image_features_sha256": digest(args.image_features),
        "manifest_sha256": digest(args.image_manifest),
        "implementation_package": "bsr_cmd"}
    output = run_category_review(source_document, features, entries, encoder,
        client, config, provenance,
        args.candidate_cache or args.output_json.with_suffix(".category_cache.json"),
        workers=args.qwen_workers,
        semantic_mapping=True)
    write_json(args.output_json, output)
    print(f"已保存G1类别共识描述：{args.output_json}；{output['visual_review_summary']}")


if __name__ == "__main__":
    main()
