"""Contracts and provenance helpers for the minimal Qwen JSON workflow."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INTRINSIC = (
    "color_pattern",
    "shape_outline",
    "part_structure",
    "texture_surface",
    "material",
    "size_proportion",
)
CONTEXT = (
    "pose_action",
    "state_condition",
    "spatial_composition",
    "viewpoint_visibility",
    "background_environment",
    "lighting_quality",
)
DIMENSIONS = INTRINSIC + CONTEXT
SCHEMA = "attribute_research_v1"
PIPELINE_SCHEMA = "qwen_raw_research_v1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """Write a new artifact without silently overwriting an existing result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def default(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(
            f"Object of type {item.__class__.__name__} is not JSON serializable"
        )

    payload = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
        default=default,
    )
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def observations_digest(rows):
    payload = [[str(row["sample_id"]), row["raw_output"]] for row in rows]
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def implementation_hashes():
    folder = Path(__file__).resolve().parent
    return {
        path.name: digest(path)
        for path in sorted(folder.glob("*.py"))
    }


def unique_ids(values):
    """Normalize IDs without importing contracts from another package."""
    ids = np.asarray([str(value) for value in values], dtype=np.str_)
    if (
        ids.ndim != 1
        or len(ids) == 0
        or len(set(ids.tolist())) != len(ids)
    ):
        raise ValueError(
            "sample_ids must be nonempty and unique after string conversion"
        )
    return ids


def align_rows(source_ids, target_ids):
    source, target = unique_ids(source_ids), unique_ids(target_ids)
    if set(source) != set(target):
        raise ValueError(
            "Sample ID sets differ; no truncation or implicit subset is allowed"
        )
    lookup = {key: index for index, key in enumerate(source)}
    return np.asarray([lookup[key] for key in target], dtype=np.int64)


def ensure_complete_generation(document):
    """A marked partial G0 must not silently become a full-dataset experiment."""
    expected = document.get("expected_num_samples")
    if (document.get("generation_status") == "incomplete"
            or document.get("generation_failures")
            or (expected is not None and int(expected) != len(document.get("results", [])))):
        raise ValueError("描述生成尚未完整；请检查 generation_failures 并补齐样本，不能作为完整数据集实验输入")


def records(path, require_intrinsic=True, require_aggregated=False):
    """Read the full attribute contract used by local support modules."""
    document = read_json(path)
    ensure_complete_generation(document)
    rows = document.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON results list")
    ids = unique_ids([row["sample_id"] for row in rows])
    recognized_schema = False
    for row in rows:
        if not isinstance(row.get("raw_output"), str) or not row["raw_output"].strip():
            raise ValueError(f"Missing full raw_output for sample {row['sample_id']}")
        if require_intrinsic and not str(row.get("intrinsic_description", "")).strip():
            raise ValueError("JSON has no intrinsic_description")
        if require_aggregated and not str(row.get("aggregated_description", "")).strip():
            raise ValueError("JSON has no aggregated_description")
        attributes = row.get("dimension_descriptions", {})
        if not isinstance(attributes, dict):
            raise ValueError("dimension_descriptions must be an object")
        recognized_schema = recognized_schema or bool(
            set(attributes).intersection(DIMENSIONS)
        )
        for key, value in attributes.items():
            if key in DIMENSIONS and not isinstance(value, str):
                raise ValueError(f"Attribute {key} must be text")
    if require_intrinsic and not recognized_schema:
        raise ValueError(
            f"No record uses the current attribute dimensions: {Path(path).resolve()}"
        )
    if not document.get("dataset") or not document.get("split"):
        raise ValueError("JSON must identify dataset and split")
    return document, rows, ids


def normalize(values, allow_zero=False):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Feature values must be finite")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not allow_zero and np.any(norms < 1e-8):
        raise ValueError("Non-missing features cannot have zero norm")
    return values / np.maximum(norms, 1e-8)


@dataclass
class FeaturePack:
    sample_ids: np.ndarray
    image: np.ndarray
    text: np.ndarray
    attributes: np.ndarray
    mask: np.ndarray
    support: np.ndarray
    labels: np.ndarray
    metadata: dict
    c1_anchor_vectors: np.ndarray | None = None
    c1_probabilities: np.ndarray | None = None
    c1_reliability: np.ndarray | None = None

    def validate(self):
        self.sample_ids = unique_ids(self.sample_ids)
        count = len(self.sample_ids)
        evidence = (self.c1_anchor_vectors, self.c1_probabilities, self.c1_reliability)
        if any(x is not None for x in evidence):
            if not all(x is not None for x in evidence):
                raise ValueError("C1 evidence arrays must appear together")
            anchors, probability, reliability = evidence
            if (anchors.ndim != 2 or anchors.shape[1] != self.text.shape[1]
                    or len(anchors) < 2 or probability.shape != (count, len(anchors))
                    or reliability.shape != (count,)
                    or not all(np.isfinite(x).all() for x in evidence)
                    or np.any(probability < 0) or not np.allclose(probability.sum(1), 1, atol=1e-5)
                    or np.any((reliability < 0) | (reliability > 1))
                    or np.any(np.linalg.norm(anchors, axis=1) < 1e-8)):
                raise ValueError("Invalid C1 semantic evidence contract")
        if self.image.ndim != 2 or self.text.ndim != 2:
            raise ValueError("Image/text features must be matrices")
        if self.image.shape != self.text.shape or self.image.shape[0] != count:
            raise ValueError(
                "Image/text must use the same CLIP space and sample IDs"
            )
        if self.attributes.shape != (
            count,
            len(INTRINSIC),
            self.text.shape[1],
        ):
            raise ValueError("Expected N x 6 x D attribute features")
        if self.mask.shape != (count, 6) or self.support.shape != (count, 6):
            raise ValueError("Expected N x 6 mask/support")
        if self.labels.shape != (count,):
            raise ValueError("Evaluation label count differs")
        if not np.isfinite(self.support).all() or np.any(
            (self.support < 0) | (self.support > 1)
        ):
            raise ValueError("Support weights must be finite and in [0, 1]")
        if not np.isfinite(self.attributes).all():
            raise ValueError("Attribute vectors must be finite")
        if np.any(np.linalg.norm(self.attributes[self.mask], axis=-1) < 1e-8):
            raise ValueError("Present attributes need a nonzero vector")
        if np.any(self.attributes[~self.mask] != 0) or np.any(
            self.support[~self.mask] != 0
        ):
            raise ValueError(
                "Missing attributes must have zero vector and zero support"
            )
        self.image, self.text = normalize(self.image), normalize(self.text)
        self.attributes = normalize(self.attributes, allow_zero=True)
        if self.metadata.get("schema") != SCHEMA:
            raise ValueError("Unknown feature schema")
        return self

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
                "sample_ids": self.sample_ids,
                "image_vectors": self.image,
                "text_vectors": self.text,
                "attribute_vectors": self.attributes,
                "attribute_mask": self.mask,
                "attribute_support": self.support,
                "label_indices": self.labels,
                "dimensions": np.asarray(INTRINSIC),
                "metadata": np.asarray(
                    json.dumps(self.metadata, ensure_ascii=False)
                ),
        }
        if self.c1_anchor_vectors is not None:
            payload.update(c1_anchor_vectors=self.c1_anchor_vectors,
                           c1_probabilities=self.c1_probabilities,
                           c1_reliability=self.c1_reliability)
        with path.open("xb") as handle:
            np.savez_compressed(handle, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["dimensions"].tolist()) != INTRINSIC:
                raise ValueError("Attribute dimension order differs")
            if data["attribute_mask"].dtype != np.bool_:
                raise ValueError("attribute_mask must be boolean")
            if any(key.startswith(("base_text_", "phrase_", "prototype_", "semantic_group_"))
                   for key in data.files):
                raise ValueError("Expected a standard G0/G1 pack, not an experimental adapter pack")
            result = cls(
                data["sample_ids"],
                data["image_vectors"],
                data["text_vectors"],
                data["attribute_vectors"],
                data["attribute_mask"],
                data["attribute_support"],
                data["label_indices"],
                json.loads(str(data["metadata"].item())),
                data["c1_anchor_vectors"] if "c1_anchor_vectors" in data.files else None,
                data["c1_probabilities"] if "c1_probabilities" in data.files else None,
                data["c1_reliability"] if "c1_reliability" in data.files else None,
            )
        return result.validate()


def image_features(path, target_ids, assume_row_order=False, *, dataset=None, split=None, clip_model=None):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        if not assume_row_order:
            raise ValueError(
                "Legacy image NPY has no IDs; use --assume-row-order or an ID-bearing NPZ"
            )
        values = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            if "metadata" in data.files:
                metadata = json.loads(str(data["metadata"].item()))
                for key, expected in (("dataset", dataset), ("split", split), ("clip_model", clip_model)):
                    if expected is not None and metadata.get(key, expected) != expected:
                        raise ValueError(f"Image feature {key} differs from the requested configuration")
            order = align_rows(data["sample_ids"], target_ids)
            values = data["image_vectors"][order]
    if values.ndim != 2 or len(values) != len(target_ids):
        raise ValueError(
            "Image feature count/shape does not match JSON; no truncation is allowed"
        )
    return normalize(values)


def qwen_records(path):
    """Load either a minimal Qwen G0 file or this pipeline's G1 file."""
    document = read_json(path)
    if not isinstance(document, dict):
        raise ValueError("Qwen JSON 顶层必须是对象")
    ensure_complete_generation(document)
    if not str(document.get("dataset", "")).strip():
        raise ValueError("Qwen JSON 缺少 dataset")
    if not str(document.get("split", "")).strip():
        raise ValueError("Qwen JSON 缺少 split")
    rows = document.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Qwen JSON 必须包含非空 results 列表")

    ids = unique_ids([row.get("sample_id") for row in rows])
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"results[{position}] 必须是对象")
        raw = row.get("raw_output")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"sample_id={row.get('sample_id')} 缺少非空 raw_output")
        if "true_label_index" in row:
            try:
                int(row["true_label_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError("true_label_index 必须是整数") from exc

    declared = document.get("num_samples")
    if declared is not None and int(declared) != len(rows):
        raise ValueError("num_samples 与 results 实际数量不一致")

    generation = document.get("generation", "G0")
    if generation not in {"G0", "G1"}:
        raise ValueError("generation 只能是 G0 或 G1")
    if generation == "G1":
        for row in rows:
            if not str(row.get("aggregated_description", "")).strip():
                raise ValueError("G1 样本缺少 aggregated_description")
            if not isinstance(row.get("dimension_descriptions"), dict):
                raise ValueError("G1 样本缺少 dimension_descriptions 对象")
    return document, rows, ids
