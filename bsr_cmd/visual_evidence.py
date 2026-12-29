"""Load and validate the manifest and input images."""
from __future__ import annotations

from pathlib import Path
from io import BytesIO

from .common import align_rows, read_json


def _png_without_icc(path):
    """Remove only iCCP chunks in memory; retain image data and other chunks verbatim.

    Do not decompress the ICC payload or relax Pillow's global safety limits.
    The original PNG on disk remains unchanged, including its provenance hash.
    """
    data = Path(path).read_bytes()
    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        raise ValueError("ICC recovery is supported only for PNG files")
    output = bytearray(signature)
    offset, removed = len(signature), False
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("Truncated PNG chunk header")
        length = int.from_bytes(data[offset:offset + 4], "big")
        end = offset + 12 + length  # length + type + payload + CRC
        if end > len(data):
            raise ValueError("Truncated PNG chunk payload")
        kind = data[offset + 4:offset + 8]
        if kind == b"iCCP":
            removed = True
        else:
            output.extend(data[offset:end])
        offset = end
        if kind == b"IEND":
            if not removed:
                raise ValueError("No ICC chunk found; cannot recover this metadata error")
            return bytes(output)
    raise ValueError("PNG has no IEND chunk")


def load_evidence_image(path):
    """Return decoded RGB pixels and whether an oversized ICC profile was ignored."""
    from PIL import Image

    try:
        with Image.open(path) as source:
            return source.convert("RGB"), False
    except ValueError as error:
        if "Decompressed Data Too Large" not in str(error):
            raise
        # Retry narrowly without iCCP. Errors in image data or other metadata still fail.
        with BytesIO(_png_without_icc(path)) as buffer:
            with Image.open(buffer) as source:
                return source.convert("RGB"), True


def load_manifest(path, sample_ids, dataset=None, split=None, source_json_sha256=None):
    path = Path(path).resolve()
    document = read_json(path)
    for field, expected in (("dataset", dataset), ("split", split), ("source_json_sha256", source_json_sha256)):
        if expected is not None and field in document and document[field] != expected:
            raise ValueError(f"Image manifest {field} differs from G0 observations")
    entries = document["images"]
    order = align_rows([item["sample_id"] for item in entries], sample_ids)
    result = []
    for index in order:
        item = dict(entries[int(index)])
        item["path"] = str((path.parent / item["path"]).resolve())
        if item.get("mask_path"):
            item["mask_path"] = str((path.parent / item["mask_path"]).resolve())
        if not Path(item["path"]).is_file() or (item.get("mask_path") and not Path(item["mask_path"]).is_file()):
            raise FileNotFoundError("Image manifest contains a missing image or mask")
        result.append(item)
    return result
