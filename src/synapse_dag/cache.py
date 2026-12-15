"""Content-addressed SHA-256 canonical JSON hashing for synapse-dag."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import inspect
import json
from typing import Any, Callable


def _normalize_for_json(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_for_json(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(v) for v in obj]
    if isinstance(obj, set):
        return sorted((_normalize_for_json(v) for v in obj), key=lambda x: canonical_json(x))
    return obj


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic canonical JSON with sorted keys."""
    normalized = _normalize_for_json(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_value(obj: Any) -> str:
    """Compute SHA-256 hex digest of an object's canonical JSON representation."""
    payload = canonical_json(obj).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_cache_key(
    *,
    node_id: str,
    code_hash: str,
    inputs_hash: str,
    schema_version: str,
) -> str:
    """Compute the exact content-addressed cache key for a node invocation."""
    envelope = {
        "node_id": node_id,
        "code_hash": code_hash,
        "inputs_hash": inputs_hash,
        "schema_version": schema_version,
    }
    return hashlib.sha256(canonical_json(envelope).encode("utf-8")).hexdigest()


def compute_code_hash(fn: Callable[..., Any]) -> str:
    """Derive a deterministic SHA-256 hash of a callable's implementation."""
    h = hashlib.sha256()
    try:
        src = inspect.getsource(fn)
        h.update(src.encode("utf-8"))
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        if code is not None:
            h.update(code.co_code)
            h.update(repr(code.co_consts).encode("utf-8"))
            h.update(repr(code.co_names).encode("utf-8"))
        else:
            h.update(repr(fn).encode("utf-8"))
    return h.hexdigest()[:16]
