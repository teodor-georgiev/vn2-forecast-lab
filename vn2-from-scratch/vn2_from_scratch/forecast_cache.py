"""Versioned, atomic, numeric-only cache for causal forecast stages.

Policy parameters deliberately do not participate in the producer fingerprint.
Cache files contain only forecast components and pre-origin calibration data.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CV_ORIGINS, HISTORY_WEEKS
from .ensemble_sweep import HOLDOUT

SCHEMA_VERSION = 1


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def array_digest(value):
    a = np.ascontiguousarray(value)
    if a.dtype.kind not in "biuf":
        raise ValueError("numeric arrays required")
    h = hashlib.sha256()
    h.update(canonical([a.dtype.str, list(a.shape)]).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def producer_digest(*objects, extra=()):
    h = hashlib.sha256()
    for obj in objects:
        h.update(inspect.getsource(obj).encode("utf-8"))
        h.update(b"\0")
    h.update(canonical(list(extra)).encode())
    return h.hexdigest()


def fold_split(origin):
    if origin in CV_ORIGINS:
        return "cv"
    if origin in HOLDOUT:
        return "holdout"
    if origin == HISTORY_WEEKS:
        return "replay"
    raise ValueError("unexpected forecast origin")


class ForecastCache:
    def __init__(self, root, kind, producer, model, ds, *, required=False):
        if kind not in ("hierarchy", "opus"):
            raise ValueError("unknown forecast producer")
        self.root = Path(root)
        self.kind = kind
        self.required = required
        self.model = model
        self.hits = self.misses = 0
        self.build_seconds = self.read_seconds = 0.0
        self.common = {
            "schema": SCHEMA_VERSION, "kind": kind, "producer": producer,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {p: version(p) for p in
                             ("numpy", "pandas", "scipy", "scikit-learn",
                              "catboost", "lightgbm")},
            "series_keys": array_digest(ds.keys),
            "master": hashlib.sha256(ds.master.to_csv(index=False).encode()).hexdigest(),
        }

    def identity(self, origin):
        # Last decision is origin+5, so observations stop strictly before it.
        # Calendar dates are known ahead through the final forecast horizon.
        return self.common | {
            "split": fold_split(origin), "origin": origin,
            "last_decision": origin + 5,
            "observed_panel": array_digest(self.model.c[:, :origin+5]),
            "calendar": array_digest(self.model.woy[:origin+8]),
        }

    @staticmethod
    def validate(arrays, schema):
        if set(arrays) != set(schema):
            raise ValueError("forecast cache keys mismatch")
        for key, (shape, allow_nan) in schema.items():
            a = arrays[key]
            if a.dtype.kind != "f" or a.shape != shape:
                raise ValueError("forecast cache shape or dtype mismatch: " + key)
            if np.isinf(a).any() or (not allow_nan and np.isnan(a).any()):
                raise ValueError("nonfinite forecast cache: " + key)
            if np.any(a < 0):
                raise ValueError("negative forecast cache: " + key)

    def get(self, origin, schema, build):
        identity = self.identity(origin)
        token = hashlib.sha256(canonical(identity).encode()).hexdigest()
        path = self.root / self.kind / identity["split"] / (token + ".npz")
        start = time.monotonic()
        if path.exists():
            if path.stat().st_size > 32 * 1024 * 1024:
                raise ValueError("forecast cache exceeds size bound")
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != set(schema) | {"metadata"}:
                    raise ValueError("unexpected forecast cache members")
                metadata = json.loads(archive["metadata"].item())
                if metadata["identity"] != identity:
                    raise ValueError("forecast cache identity mismatch")
                arrays = {key: archive[key] for key in schema}
            self.validate(arrays, schema)
            if metadata["digests"] != {key: array_digest(a) for key, a in arrays.items()}:
                raise ValueError("forecast cache checksum mismatch")
            self.hits += 1
            self.read_seconds += time.monotonic() - start
            return arrays
        if self.required:
            raise FileNotFoundError("required forecast cache missing: " + str(path))
        arrays = {key: np.asarray(a) for key, a in build().items()}
        self.validate(arrays, schema)
        metadata = canonical({"identity": identity,
                              "digests": {key: array_digest(a) for key, a in arrays.items()}})
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".forecast-", suffix=".npz", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, metadata=np.asarray(metadata), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        self.misses += 1
        self.build_seconds += time.monotonic() - start
        return arrays

    def summary(self):
        return {"hits": self.hits, "misses": self.misses,
                "build_seconds": self.build_seconds, "read_seconds": self.read_seconds,
                "required": self.required}
