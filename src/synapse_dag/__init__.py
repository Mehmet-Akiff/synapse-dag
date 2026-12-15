"""synapse-dag: Deterministic, resumable, content-addressed DAG workflow engine."""

from .breaker import BudgetBreaker, BudgetTrippedError, NodeTimeoutError
from .cache import canonical_json, compute_cache_key, compute_code_hash, hash_value
from .executor import DAGExecutor, ExecutionSummary, NodeResult
from .graph import DAG, CycleDetectedError, MissingDependencyError, NodeSpec
from .schema import FieldSpec, SchemaValidationError, validate_value
from .store import CheckpointRecord, RunRecord, SQLiteWALStore
from .trace_html import export_trace_html

__all__ = [
    "BudgetBreaker",
    "BudgetTrippedError",
    "NodeTimeoutError",
    "canonical_json",
    "compute_cache_key",
    "compute_code_hash",
    "hash_value",
    "DAGExecutor",
    "ExecutionSummary",
    "NodeResult",
    "DAG",
    "CycleDetectedError",
    "MissingDependencyError",
    "NodeSpec",
    "FieldSpec",
    "SchemaValidationError",
    "validate_value",
    "CheckpointRecord",
    "RunRecord",
    "SQLiteWALStore",
    "export_trace_html",
]
