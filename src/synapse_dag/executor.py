"""Deterministic, resumable, content-addressed DAG executor & time-travel replay."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any
import uuid

from .breaker import BudgetBreaker, BudgetTrippedError, NodeTimeoutError
from .cache import compute_cache_key, hash_value
from .graph import DAG, NodeSpec
from .schema import SchemaValidationError, validate_value
from .store import CheckpointRecord, SQLiteWALStore

SUCCESS_STATUSES = frozenset({"EXECUTED", "CACHE_HIT", "REPLAYED_CACHED"})


@dataclass(frozen=True, slots=True)
class NodeResult:
    """Optional structured return value carrying token & USD telemetry."""

    output: Any
    tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class ExecutionSummary:
    run_id: str
    parent_run_id: str | None
    status: str
    total_tokens: int
    total_cost_usd: float
    checkpoints: dict[str, CheckpointRecord]


def _unwrap_result(raw: Any) -> NodeResult:
    if isinstance(raw, NodeResult):
        return raw
    return NodeResult(output=raw, tokens=0, cost_usd=0.0)


class DAGExecutor:
    """Executes and replays DAGs with SQLite WAL checkpointing on the coordinator thread."""

    def __init__(self, store: SQLiteWALStore) -> None:
        self.store = store

    @staticmethod
    def _assemble_node_inputs(
        spec: NodeSpec,
        outputs: dict[str, Any],
        initial_inputs: dict[str, dict[str, Any]] | None,
        node_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if initial_inputs and spec.node_id in initial_inputs:
            payload.update(initial_inputs[spec.node_id])
        if spec.deps:
            payload["deps"] = {dep: outputs[dep] for dep in spec.deps}
        if node_overrides:
            payload.update(node_overrides)
        return payload

    def run(
        self,
        dag: DAG,
        *,
        initial_inputs: dict[str, dict[str, Any]] | None = None,
        breaker: BudgetBreaker | None = None,
        use_cache: bool = True,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionSummary:
        order = dag.topological_order()
        rid = run_id or f"run-{uuid.uuid4().hex[:12]}"
        active_breaker = breaker or BudgetBreaker()
        self.store.create_run(rid, metadata=metadata)

        return self._execute_order(
            dag=dag,
            order=order,
            run_id=rid,
            parent_run_id=None,
            initial_inputs=initial_inputs,
            breaker=active_breaker,
            use_cache=use_cache,
            prior_checkpoints=None,
            replay_affected=None,
            from_node_id=None,
            overrides=None,
        )

    def replay(
        self,
        dag: DAG,
        *,
        run_id: str,
        from_node_id: str,
        overrides: dict[str, Any] | None = None,
        initial_inputs: dict[str, dict[str, Any]] | None = None,
        breaker: BudgetBreaker | None = None,
        new_run_id: str | None = None,
    ) -> ExecutionSummary:
        """Time-travel replay from ``from_node_id`` with downstream invalidation."""
        if from_node_id not in dag.nodes:
            raise KeyError(f"Unknown node {from_node_id!r} in DAG.")
        prior_run = self.store.get_run(run_id)
        if prior_run is None:
            raise KeyError(f"Unknown run_id {run_id!r} in store.")

        order = dag.topological_order()
        prior_checkpoints = self.store.get_checkpoints(run_id)
        affected = {from_node_id} | dag.get_descendants(from_node_id)

        rid = new_run_id or f"replay-{uuid.uuid4().hex[:10]}"
        active_breaker = breaker or BudgetBreaker()
        self.store.create_run(
            rid,
            parent_run_id=run_id,
            metadata={"replay_from": from_node_id, "overrides": overrides or {}},
        )

        return self._execute_order(
            dag=dag,
            order=order,
            run_id=rid,
            parent_run_id=run_id,
            initial_inputs=initial_inputs,
            breaker=active_breaker,
            use_cache=True,
            prior_checkpoints=prior_checkpoints,
            replay_affected=affected,
            from_node_id=from_node_id,
            overrides=overrides,
        )

    def _execute_order(
        self,
        *,
        dag: DAG,
        order: list[str],
        run_id: str,
        parent_run_id: str | None,
        initial_inputs: dict[str, dict[str, Any]] | None,
        breaker: BudgetBreaker,
        use_cache: bool,
        prior_checkpoints: dict[str, CheckpointRecord] | None,
        replay_affected: set[str] | None,
        from_node_id: str | None,
        overrides: dict[str, Any] | None,
    ) -> ExecutionSummary:
        outputs: dict[str, Any] = {}
        total_tokens = 0
        total_cost_usd = 0.0
        final_status = "COMPLETED"

        nodes = dag.nodes

        for nid in order:
            spec = nodes[nid]
            node_override = overrides if (nid == from_node_id and overrides) else None
            node_inputs = self._assemble_node_inputs(spec, outputs, initial_inputs, node_override)
            inputs_hash = hash_value(node_inputs)
            code_hash = spec.resolved_code_hash()
            cache_key = compute_cache_key(
                node_id=nid,
                code_hash=code_hash,
                inputs_hash=inputs_hash,
                schema_version=spec.schema_version,
            )

            # 1. Check replay restoration for unaffected upstream or unchanged downstream nodes
            if prior_checkpoints is not None and nid in prior_checkpoints:
                prior = prior_checkpoints[nid]
                if prior.status in SUCCESS_STATUSES:
                    if replay_affected is not None and nid not in replay_affected:
                        outputs[nid] = prior.output
                        self.store.save_checkpoint(
                            run_id=run_id,
                            node_id=nid,
                            cache_key=prior.cache_key,
                            inputs_hash=prior.inputs_hash,
                            code_hash=prior.code_hash,
                            schema_version=prior.schema_version,
                            status="REPLAYED_CACHED",
                            output=prior.output,
                            duration_ms=0.0,
                            tokens=0,
                            cost_usd=0.0,
                            attempt=0,
                            store_artifact=False,
                        )
                        continue
                    if nid != from_node_id and prior.cache_key == cache_key:
                        outputs[nid] = prior.output
                        self.store.save_checkpoint(
                            run_id=run_id,
                            node_id=nid,
                            cache_key=cache_key,
                            inputs_hash=inputs_hash,
                            code_hash=code_hash,
                            schema_version=spec.schema_version,
                            status="REPLAYED_CACHED",
                            output=prior.output,
                            duration_ms=0.0,
                            tokens=0,
                            cost_usd=0.0,
                            attempt=0,
                            store_artifact=False,
                        )
                        continue

            # 2. Validate input schema
            try:
                validate_value(node_inputs, spec.input_schema, path=f"{nid}.input")
            except SchemaValidationError as exc:
                final_status = "FAILED"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="FAILED",
                    output=None,
                    duration_ms=0.0,
                    tokens=0,
                    cost_usd=0.0,
                    attempt=0,
                    error=str(exc),
                )
                break

            # 3. Check content-addressed artifact cache (skip if node is explicitly overridden replay root)
            allow_artifact_hit = use_cache and not (nid == from_node_id and overrides is not None)
            if allow_artifact_hit:
                artifact = self.store.get_artifact(cache_key)
                if artifact is not None:
                    outputs[nid] = artifact["output"]
                    self.store.save_checkpoint(
                        run_id=run_id,
                        node_id=nid,
                        cache_key=cache_key,
                        inputs_hash=inputs_hash,
                        code_hash=code_hash,
                        schema_version=spec.schema_version,
                        status="CACHE_HIT",
                        output=artifact["output"],
                        duration_ms=0.0,
                        tokens=0,
                        cost_usd=0.0,
                        attempt=0,
                        store_artifact=False,
                    )
                    continue

            # 4. Pre-execution budget gate
            try:
                breaker.can_start_next(total_tokens, total_cost_usd)
            except BudgetTrippedError as exc:
                final_status = "TRIPPED_BUDGET"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="TRIPPED_BUDGET",
                    output=None,
                    duration_ms=0.0,
                    tokens=0,
                    cost_usd=0.0,
                    attempt=0,
                    error=str(exc),
                )
                break

            # 5. Execute node with timeout & retry circuit breaker
            t0 = time.perf_counter()
            attempts_used = 1
            try:
                raw_res, attempts_used = breaker.execute_with_policy(nid, spec.fn, node_inputs)
            except NodeTimeoutError as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                final_status = "TIMED_OUT"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="TIMED_OUT",
                    output=None,
                    duration_ms=elapsed_ms,
                    tokens=0,
                    cost_usd=0.0,
                    attempt=attempts_used,
                    error=str(exc),
                )
                break
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                final_status = "FAILED"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="FAILED",
                    output=None,
                    duration_ms=elapsed_ms,
                    tokens=0,
                    cost_usd=0.0,
                    attempt=breaker.max_retries + 1,
                    error=f"{type(exc).__name__}: {exc}",
                )
                break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            node_res = _unwrap_result(raw_res)

            # 6. Post-execution budget gate
            next_tokens = total_tokens + node_res.tokens
            next_cost = total_cost_usd + node_res.cost_usd
            try:
                breaker.check_budget(next_tokens, next_cost)
            except BudgetTrippedError as exc:
                final_status = "TRIPPED_BUDGET"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="TRIPPED_BUDGET",
                    output=None,
                    duration_ms=elapsed_ms,
                    tokens=node_res.tokens,
                    cost_usd=node_res.cost_usd,
                    attempt=attempts_used,
                    error=str(exc),
                )
                break

            # 7. Output schema validation before commit
            try:
                validate_value(node_res.output, spec.output_schema, path=f"{nid}.output")
            except SchemaValidationError as exc:
                final_status = "FAILED"
                self.store.save_checkpoint(
                    run_id=run_id,
                    node_id=nid,
                    cache_key=cache_key,
                    inputs_hash=inputs_hash,
                    code_hash=code_hash,
                    schema_version=spec.schema_version,
                    status="FAILED",
                    output=None,
                    duration_ms=elapsed_ms,
                    tokens=node_res.tokens,
                    cost_usd=node_res.cost_usd,
                    attempt=attempts_used,
                    error=str(exc),
                )
                break

            # 8. Commit checkpoint & artifact on coordinator thread
            total_tokens = next_tokens
            total_cost_usd = next_cost
            outputs[nid] = node_res.output
            self.store.save_checkpoint(
                run_id=run_id,
                node_id=nid,
                cache_key=cache_key,
                inputs_hash=inputs_hash,
                code_hash=code_hash,
                schema_version=spec.schema_version,
                status="EXECUTED",
                output=node_res.output,
                duration_ms=elapsed_ms,
                tokens=node_res.tokens,
                cost_usd=node_res.cost_usd,
                attempt=attempts_used,
                store_artifact=True,
            )

        self.store.finalize_run(
            run_id,
            status=final_status,
            total_tokens=total_tokens,
            total_cost_usd=total_cost_usd,
        )
        return ExecutionSummary(
            run_id=run_id,
            parent_run_id=parent_run_id,
            status=final_status,
            total_tokens=total_tokens,
            total_cost_usd=total_cost_usd,
            checkpoints=self.store.get_checkpoints(run_id),
        )
