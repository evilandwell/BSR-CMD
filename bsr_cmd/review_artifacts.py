"""Shared review artifact utilities; contains no candidate review algorithm."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path
import numpy as np
from .common import align_rows, normalize, write_json



def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def safe_error(error):
    """Persist useful error codes without credentials, request bodies or images."""
    result = {"type": type(error).__name__}
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        result["http_status"] = status
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        code = (body.get("error") or {}).get("code") if isinstance(body.get("error"), dict) else body.get("code")
        if isinstance(code, (str, int)):
            result["provider_code"] = str(code)[:40]
    if isinstance(error, (ValueError, TypeError, KeyError)):
        # Only our schema messages are safe to retain; arbitrary SDK ValueErrors
        # may include header or request data and must not be copied verbatim.
        detail = str(error)
        if detail.startswith(("read.", "read ", "comparison.", "comparison ",
                              "confidence must", "breed evidence", "description must")):
            result["validation"] = detail[:180]
    return result


class ReviewCache:
    """One SQLite cache with atomic per-stage commits and an exact run signature."""

    def __init__(self, path, signature):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS identity (signature TEXT NOT NULL)")
        row = self.db.execute("SELECT signature FROM identity").fetchone()
        if row is not None and row[0] != signature:
            self.db.close()
            raise ValueError("review cache signature differs; use a new output directory")
        if row is None:
            self.db.execute("INSERT INTO identity VALUES (?)", (signature,))
        self.db.execute("CREATE TABLE IF NOT EXISTS stages (sample TEXT, stage TEXT, payload TEXT, PRIMARY KEY(sample,stage))")
        self.db.execute("CREATE TABLE IF NOT EXISTS failures (sample TEXT, stage TEXT, attempt INTEGER, detail TEXT)")
        self.db.commit()
        self.reused = 0

    def get(self, sample, stage):
        with self.lock:
            row = self.db.execute("SELECT payload FROM stages WHERE sample=? AND stage=?",
                                  (str(sample), stage)).fetchone()
            self.reused += int(row is not None)
        return json.loads(row[0]) if row else None

    def put(self, sample, stage, value):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO stages VALUES (?,?,?)",
                            (str(sample), stage, json.dumps(value, ensure_ascii=False, allow_nan=False)))

    def failure(self, sample, stage, attempt, detail):
        with self.lock, self.db:
            self.db.execute("INSERT INTO failures VALUES (?,?,?,?)",
                            (str(sample), stage, attempt, json.dumps(detail, ensure_ascii=False)))

    def close(self):
        self.db.close()


def atomic_json(path, value):
    temporary = path.with_name("." + path.name + ".pending")
    try:
        write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def restore_rejected(original_text, g0_text, original_names, categories, anchors, rejected, weight):
    """Only rejected original modifications change; retain the same anchor policy."""
    if not 0 <= weight <= 1:
        raise ValueError("invalid anchor weight")
    result = np.array(original_text, copy=True)
    for i in rejected:
        name = original_names[i]
        result[i] = g0_text[i]
        if name in categories:
            result[i] = normalize(((1-weight)*g0_text[i] + weight*anchors[categories.index(name)])[None])[0]
    return result


def save_preserving_original(path, source_path, target_ids, text, rejected, probabilities, reliability, metadata):
    """Bypass FeaturePack.save's renormalization of every existing vector."""
    with np.load(source_path, allow_pickle=False) as source:
        payload = {key: source[key].copy() for key in source.files}
    order = align_rows(payload["sample_ids"], target_ids)
    for key in ("sample_ids", "image_vectors", "text_vectors", "attribute_vectors",
                "attribute_mask", "attribute_support", "label_indices", "c1_probabilities", "c1_reliability"):
        if key in payload:
            payload[key] = payload[key][order]
    original_text = payload["text_vectors"].copy()
    payload["text_vectors"][rejected] = text[rejected]
    payload["c1_probabilities"] = probabilities
    payload["c1_reliability"] = reliability
    payload["metadata"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
    keep = np.ones(len(target_ids), dtype=bool)
    keep[rejected] = False
    if not np.array_equal(payload["text_vectors"][keep], original_text[keep]):
        raise AssertionError("stored unmodified vectors changed")
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **payload)
    return dict(unmodified_stored_text_bitwise_equal_original=True,
                image_vectors_copied_from_original_storage=True)



@contextmanager
def output_lock(output):
    """OS advisory lock released on crash; safe on Linux and Windows."""
    output.mkdir(parents=True, exist_ok=True)
    handle = (output/".run.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"0"); handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("another BVG process owns this output directory") from None
    try:
        yield
    finally:
        if os.name == "nt":
            handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
