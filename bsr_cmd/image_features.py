"""Encode manifest-aligned CLIP image vectors without using evaluation labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import digest, implementation_hashes, qwen_records
from .encoders import ClipEncoder
from .visual_evidence import load_evidence_image, load_manifest


def encode_manifest_images(entries, encoder, batch_size):
    vectors = []
    for start in tqdm(
        range(0, len(entries), batch_size),
        desc="CLIP图像特征编码",
        unit="批",
        dynamic_ncols=True,
    ):
        images = []
        try:
            for item in entries[start : start + batch_size]:
                image, _icc_recovered = load_evidence_image(item["path"])
                images.append(image)
            vectors.append(encoder.images(images))
        finally:
            for image in images:
                image.close()
    return np.concatenate(vectors).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-model", default="ViT-B/32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Image feature output already exists; choose a new path")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    document, _rows, ids = qwen_records(args.input_json)
    if document.get("generation", "G0") != "G0":
        raise ValueError("Image encoding must use the frozen G0 source JSON")
    entries = load_manifest(
        args.image_manifest, ids, document["dataset"], document["split"],
        digest(args.input_json),
    )
    encoder = ClipEncoder(args.clip_model, args.device, args.batch_size)
    vectors = encode_manifest_images(entries, encoder, args.batch_size)
    if vectors.shape != (len(ids), encoder.dimension) or not np.isfinite(vectors).all():
        raise ValueError("Encoded image shape or values are invalid")
    metadata = {
        "dataset": document["dataset"], "split": document["split"],
        "clip_model": args.clip_model,
        "source_json_sha256": digest(args.input_json),
        "image_manifest_sha256": digest(args.image_manifest),
        "implementation_sha256": implementation_hashes(),
        "labels_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(
            handle,
            sample_ids=ids,
            image_vectors=vectors,
            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        )
    print(f"Saved aligned image features: {args.output}")


if __name__ == "__main__":
    main()
