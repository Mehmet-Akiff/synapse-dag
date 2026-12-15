"""Comprehensive test suite for synapse-dag."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import pytest

from synapse_dag import (
    BudgetBreaker,
    CycleDetectedError,
    DAG,
    DAGExecutor,
    FieldSpec,
    MissingDependencyError,
    NodeResult,
    SQLiteWALStore,
    canonical_json,
    compute_cache_key,
    export_trace_html,
)
from synapse_dag.cli import build_demo_dag, main as cli_main


def test_topological_order_and_cycle_detection() -> None:
    dag = DAG()
    dag.node("a", lambda _: {"v": 1})
    dag.node("b", lambda x: {"v": x["deps"]["a"]["v"] + 1}, deps=("a",))
    dag.node("c", lambda x: {"v": x["deps"]["a"]["v"] + 2}, deps=("a",))
    dag.node("d", lambda x: {"v": x["deps"]["b"]["v"] + x["deps"]["c"]["v"]}, deps=("b", "c"))

    assert dag.topological_order() == ["a", "b", "c", "d"]
    assert dag.topological_layers() == [["a"], ["b", "c"], ["d"]]

    cyclic = DAG()
    cyclic.node("x", lambda _: {}, deps=("z",))
    cyclic.node("y", lambda _: {}, deps=("x",))
    cyclic.node("z", lambda _: {}, deps=("y",))
    with pytest.raises(CycleDetectedError) as exc_info:
        cyclic.topological_order()
    assert exc_info.value.cycle[0] == exc_info.value.cycle[-1]
    assert set(exc_info.value.cycle) == {"x", "y", "z"}

    missing = DAG()
    missing.node("orphan", lambda _: {}, deps=("ghost",))
    with pytest.raises(MissingDependencyError):
        missing.topological_order()


def test_content_addressed_cache_key_canonical_json() -> None:
    a = {"b": 2, "a": [1, {"y": 4, "x": 3}]}
    b = {"a": [1, {"x": 3, "y": 4}], "b": 2}
    assert canonical_json(a) == canonical_json(b)
    assert canonical_json(a) == '{"a":[1,{"x":3,"y":4}],"b":2}'

    key = compute_cache_key(
        node_id="embed",
        code_hash="abc123",
        inputs_hash="def456",
        schema_version="1.0",
    )
    expected = hashlib.sha256(
        b'{"code_hash":"abc123","inputs_hash":"def456","node_id":"embed","schema_version":"1.0"}'
    ).hexdigest()
    assert key == expected


def test_sqlite_wal_and_cache_hits(tmp_path: Path) -> None:
    db_path = tmp_path / "synapse.db"
    store = SQLiteWALStore(db_path)
    try:
        conn = sqlite3.connect(db_path)
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        conn.close()
        assert mode.lower() == "wal"

        calls = {"a": 0, "b": 0}
        dag = DAG()

        def fn_a(inp: dict[str, Any]) -> NodeResult:
            calls["a"] += 1
            return NodeResult(output={"x": inp.get("seed", 10)}, tokens=50, cost_usd=0.01)

        def fn_b(inp: dict[str, Any]) -> NodeResult:
            calls["b"] += 1
            return NodeResult(output={"y": inp["deps"]["a"]["x"] * 2}, tokens=80, cost_usd=0.02)

        dag.node("a", fn_a)
        dag.node("b", fn_b, deps=("a",))

        exe = DAGExecutor(store)
        r1 = exe.run(dag, initial_inputs={"a": {"seed": 7}})
        assert r1.status == "COMPLETED"
        assert r1.total_tokens == 130
        assert calls == {"a": 1, "b": 1}

        r2 = exe.run(dag, initial_inputs={"a": {"seed": 7}})
        assert r2.status == "COMPLETED"
        assert r2.total_tokens == 0
        assert r2.checkpoints["a"].status == "CACHE_HIT"
        assert r2.checkpoints["b"].status == "CACHE_HIT"
        assert r2.checkpoints["b"].output == {"y": 14}
        assert calls == {"a": 1, "b": 1}
    finally:
        store.close()


def test_time_travel_replay_with_downstream_invalidation(tmp_path: Path) -> None:
    store = SQLiteWALStore(tmp_path / "replay.db")
    try:
        calls = {"ingest": 0, "transform": 0, "side": 0, "merge": 0}
        dag = DAG()

        def ingest(_: dict[str, Any]) -> NodeResult:
            calls["ingest"] += 1
            return NodeResult(output={"raw": [1, 2, 3]}, tokens=10, cost_usd=0.001)

        def transform(inp: dict[str, Any]) -> NodeResult:
            calls["transform"] += 1
            mult = inp.get("mult", 2)
            return NodeResult(
                output={"scaled": [v * mult for v in inp["deps"]["ingest"]["raw"]]},
                tokens=20,
                cost_usd=0.002,
            )

        def side(inp: dict[str, Any]) -> NodeResult:
            calls["side"] += 1
            return NodeResult(output={"count": len(inp["deps"]["ingest"]["raw"])}, tokens=15, cost_usd=0.0015)

        def merge(inp: dict[str, Any]) -> NodeResult:
            calls["merge"] += 1
            return NodeResult(
                output={
                    "scaled": inp["deps"]["transform"]["scaled"],
                    "count": inp["deps"]["side"]["count"],
                },
                tokens=5,
                cost_usd=0.0005,
            )

        dag.node("ingest", ingest)
        dag.node("transform", transform, deps=("ingest",))
        dag.node("side", side, deps=("ingest",))
        dag.node("merge", merge, deps=("transform", "side"))

        exe = DAGExecutor(store)
        r1 = exe.run(dag, initial_inputs={"transform": {"mult": 2}})
        assert r1.checkpoints["merge"].output == {"scaled": [2, 4, 6], "count": 3}
        assert calls == {"ingest": 1, "transform": 1, "side": 1, "merge": 1}

        r2 = exe.replay(
            dag,
            run_id=r1.run_id,
            from_node_id="transform",
            overrides={"mult": 10},
        )
        assert r2.parent_run_id == r1.run_id
        assert r2.status == "COMPLETED"
        assert r2.checkpoints["ingest"].status == "REPLAYED_CACHED"
        assert r2.checkpoints["side"].status == "REPLAYED_CACHED"
        assert r2.checkpoints["transform"].status == "EXECUTED"
        assert r2.checkpoints["merge"].status == "EXECUTED"
        assert r2.checkpoints["merge"].output == {"scaled": [10, 20, 30], "count": 3}
        assert calls == {"ingest": 1, "transform": 2, "side": 1, "merge": 2}
    finally:
        store.close()


def test_schema_validation_blocks_bad_output(tmp_path: Path) -> None:
    store = SQLiteWALStore(tmp_path / "schema.db")
    try:
        dag = DAG()
        dag.node(
            "bad_bool_as_int",
            lambda _: {"count": True, "tags": ["ok"]},
            output_schema={"count": int, "tags": list[str], "note": FieldSpec(str, required=False)},
        )
        exe = DAGExecutor(store)
        res = exe.run(dag)
        assert res.status == "FAILED"
        assert "expected int, got bool" in (res.checkpoints["bad_bool_as_int"].error or "")
        assert store.get_artifact(res.checkpoints["bad_bool_as_int"].cache_key) is None
    finally:
        store.close()


def test_budget_breaker_timeout_and_retries(tmp_path: Path) -> None:
    store = SQLiteWALStore(tmp_path / "breaker.db")
    try:
        exe = DAGExecutor(store)

        # 1. Budget trip preserves earlier committed checkpoints
        dag_budget = DAG()
        dag_budget.node("n1", lambda _: NodeResult(output={"ok": 1}, tokens=60, cost_usd=0.05))
        dag_budget.node("n2", lambda _: NodeResult(output={"ok": 2}, tokens=80, cost_usd=0.05), deps=("n1",))
        dag_budget.node("n3", lambda _: NodeResult(output={"ok": 3}, tokens=10, cost_usd=0.01), deps=("n2",))

        res_budget = exe.run(
            dag_budget,
            breaker=BudgetBreaker(max_tokens=100, max_cost_usd=0.50),
        )
        assert res_budget.status == "TRIPPED_BUDGET"
        assert res_budget.checkpoints["n1"].status == "EXECUTED"
        assert res_budget.checkpoints["n2"].status == "TRIPPED_BUDGET"
        assert "n3" not in res_budget.checkpoints

        # 2. Cross-platform ThreadPoolExecutor timeout
        dag_timeout = DAG()
        dag_timeout.node("fast", lambda _: {"ok": True})

        def slow_fn(_: dict[str, Any]) -> dict[str, Any]:
            time.sleep(0.4)
            return {"done": True}

        dag_timeout.node("slow", slow_fn, deps=("fast",))
        res_to = exe.run(dag_timeout, breaker=BudgetBreaker(node_timeout_s=0.05), use_cache=False)
        assert res_to.status == "TIMED_OUT"
        assert res_to.checkpoints["fast"].status == "EXECUTED"
        assert res_to.checkpoints["slow"].status == "TIMED_OUT"

        # 3. Retries succeed cleanly
        attempts = {"n": 0}

        def flaky(_: dict[str, Any]) -> dict[str, Any]:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("transient error")
            return {"recovered": True}

        dag_retry = DAG().node("flaky", flaky)
        res_retry = exe.run(dag_retry, breaker=BudgetBreaker(max_retries=2), use_cache=False)
        assert res_retry.status == "COMPLETED"
        assert res_retry.checkpoints["flaky"].attempt == 3
    finally:
        store.close()


def test_html_trace_and_cli_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli_demo.db"
    html_path = tmp_path / "trace.html"
    rc = cli_main(["demo", "--db", str(db_path), "--html", str(html_path)])
    assert rc == 0

    out = json.loads(capsys.readouterr().out)
    assert out["initial_run"]["status"] == "COMPLETED"
    assert out["cached_run"]["tokens"] == 0
    assert out["replay_run"]["parent_run_id"] == out["initial_run"]["run_id"]
    assert out["replay_run"]["node_statuses"]["ingest"] == "REPLAYED_CACHED"
    assert out["replay_run"]["node_statuses"]["score_relevance"] == "EXECUTED"

    html_text = html_path.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "score_relevance" in html_text
    assert "REPLAYED_CACHED" in html_text
    assert "<script src=" not in html_text
    assert "<link " not in html_text

    # Also test direct export_trace_html with DAG
    store = SQLiteWALStore(db_path)
    try:
        rendered = export_trace_html(store, out["initial_run"]["run_id"], dag=build_demo_dag())
        assert "format_report" in rendered
    finally:
        store.close()
