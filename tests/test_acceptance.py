"""Black-box acceptance tests for synapse-dag engine, CLI, SQLite WAL & HTML trace."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from synapse_dag import (
    BudgetBreaker,
    DAG,
    DAGExecutor,
    NodeResult,
    SQLiteWALStore,
    export_trace_html,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_demo_inspect_and_export_html_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_demo.db"
    html_path = tmp_path / "demo_trace.html"
    custom_topic = "spec-acceptance-topic"

    demo_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "synapse_dag.cli",
            "demo",
            "--db",
            str(db_path),
            "--html",
            str(html_path),
            "--topic",
            custom_topic,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(demo_proc.stdout)
    r1_id = summary["initial_run"]["run_id"]
    r3_id = summary["replay_run"]["run_id"]
    assert summary["initial_run"]["status"] == "COMPLETED"
    assert summary["cached_run"]["tokens"] == 0
    assert summary["replay_run"]["parent_run_id"] == r1_id
    assert summary["replay_run"]["node_statuses"]["ingest"] == "REPLAYED_CACHED"
    assert summary["replay_run"]["node_statuses"]["chunk"] == "REPLAYED_CACHED"
    assert summary["replay_run"]["node_statuses"]["score_relevance"] == "EXECUTED"

    # Verify SQLite WAL pragma & checkpoint persistence on disk
    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
    finally:
        conn.close()

    # Inspect replay run via CLI subprocess
    insp_proc = subprocess.run(
        [sys.executable, "-m", "synapse_dag.cli", "inspect", "--db", str(db_path), "--run-id", r3_id],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    insp_data = json.loads(insp_proc.stdout)
    assert insp_data["parent_run_id"] == r1_id
    assert custom_topic in insp_data["nodes"]["format_report"]["output"]["report"]

    # Export HTML via CLI subprocess and verify strict self-containment (no external HTTP scripts/links)
    exp_html = tmp_path / "exported_r1.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "synapse_dag.cli",
            "export-html",
            "--db",
            str(db_path),
            "--run-id",
            r1_id,
            "--out",
            str(exp_html),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for html_file in (html_path, exp_html):
        content = html_file.read_text(encoding="utf-8")
        assert "<svg" in content
        assert not re.search(r'<script[^>]+src=["\']https?://', content, re.IGNORECASE)
        assert not re.search(r'<link[^>]+href=["\']https?://', content, re.IGNORECASE)
        assert "const DATA =" in content

    # Unknown run_id returns exit code 2
    missing_proc = subprocess.run(
        [sys.executable, "-m", "synapse_dag.cli", "inspect", "--db", str(db_path), "--run-id", "run-missing"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert missing_proc.returncode == 2


def test_sqlite_wal_cross_session_replay_and_cost_timeout_breakers(tmp_path: Path) -> None:
    db_path = tmp_path / "cross_session.db"

    def build_dag(exec_counts: dict[str, int]) -> DAG:
        dag = DAG()

        def root(_: dict[str, Any]) -> NodeResult:
            exec_counts["root"] += 1
            return NodeResult(output={"base": 5}, tokens=10, cost_usd=0.01)

        def left(inp: dict[str, Any]) -> NodeResult:
            exec_counts["left"] += 1
            factor = int(inp.get("factor", 2))
            return NodeResult(output={"val": inp["deps"]["root"]["base"] * factor}, tokens=20, cost_usd=0.02)

        def right(inp: dict[str, Any]) -> NodeResult:
            exec_counts["right"] += 1
            return NodeResult(output={"val": inp["deps"]["root"]["base"] + 1}, tokens=15, cost_usd=0.015)

        def sink(inp: dict[str, Any]) -> NodeResult:
            exec_counts["sink"] += 1
            return NodeResult(
                output={"sum": inp["deps"]["left"]["val"] + inp["deps"]["right"]["val"]},
                tokens=5,
                cost_usd=0.005,
            )

        dag.node("root", root, output_schema={"base": int})
        dag.node("left", left, deps=("root",), input_schema={"deps": dict}, output_schema={"val": int})
        dag.node("right", right, deps=("root",), output_schema={"val": int})
        dag.node("sink", sink, deps=("left", "right"), output_schema={"sum": int})
        return dag

    counts = {"root": 0, "left": 0, "right": 0, "sink": 0}
    store1 = SQLiteWALStore(db_path)
    try:
        r1 = DAGExecutor(store1).run(build_dag(counts), initial_inputs={"left": {"factor": 2}})
        assert r1.status == "COMPLETED"
        assert r1.checkpoints["sink"].output == {"sum": 16}
    finally:
        store1.close()

    # Reopen a fresh SQLiteWALStore and replay from `left` with override
    store2 = SQLiteWALStore(db_path)
    try:
        r2 = DAGExecutor(store2).replay(
            build_dag(counts),
            run_id=r1.run_id,
            from_node_id="left",
            overrides={"factor": 4},
        )
        assert r2.status == "COMPLETED"
        assert r2.parent_run_id == r1.run_id
        assert r2.checkpoints["root"].status == "REPLAYED_CACHED"
        assert r2.checkpoints["right"].status == "REPLAYED_CACHED"
        assert r2.checkpoints["left"].status == "EXECUTED"
        assert r2.checkpoints["sink"].output == {"sum": 26}
        assert counts == {"root": 1, "left": 2, "right": 1, "sink": 2}
    finally:
        store2.close()

    # BudgetBreaker USD cost limit & ThreadPoolExecutor timeout preservation
    store3 = SQLiteWALStore(tmp_path / "breakers.db")
    try:
        exe = DAGExecutor(store3)

        cost_dag = DAG()
        cost_dag.node("step1", lambda _: NodeResult(output={"ok": 1}, tokens=5, cost_usd=0.04))
        cost_dag.node("step2", lambda _: NodeResult(output={"ok": 2}, tokens=5, cost_usd=0.04), deps=("step1",))
        cost_res = exe.run(cost_dag, breaker=BudgetBreaker(max_cost_usd=0.05), use_cache=False)
        assert cost_res.status == "TRIPPED_BUDGET"
        assert cost_res.checkpoints["step1"].status == "EXECUTED"
        assert cost_res.checkpoints["step2"].status == "TRIPPED_BUDGET"

        to_dag = DAG()
        to_dag.node("prep", lambda _: {"ready": True})
        to_dag.node("hang", lambda _: (time.sleep(0.35), {"done": True})[1], deps=("prep",))
        to_res = exe.run(to_dag, breaker=BudgetBreaker(node_timeout_s=0.05), use_cache=False)
        assert to_res.status == "TIMED_OUT"
        assert to_res.checkpoints["prep"].status == "EXECUTED"
        assert to_res.checkpoints["hang"].status == "TIMED_OUT"

        rendered = export_trace_html(store3, to_res.run_id, dag=to_dag)
        assert "TIMED_OUT" in rendered
        assert "<script src=" not in rendered
    finally:
        store3.close()
