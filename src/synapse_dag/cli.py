"""CLI & built-in demo pipeline for synapse-dag."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .breaker import BudgetBreaker
from .executor import DAGExecutor, NodeResult
from .graph import DAG
from .store import SQLiteWALStore
from .trace_html import export_trace_html


def build_demo_dag() -> DAG:
    """Create a deterministic 5-node AI/data pipeline for demonstrations."""
    dag = DAG()

    def ingest(inputs: dict[str, Any]) -> NodeResult:
        topic = str(inputs.get("topic", "local-llm-quantization"))
        docs = [
            f"{topic}: GQA reduces KV-cache memory linearly with num_kv_heads.",
            f"{topic}: Q4_K_M quantization keeps 4.85 bits per weight on average.",
            f"{topic}: SQLite WAL checkpointing enables deterministic replay.",
        ]
        return NodeResult(output={"topic": topic, "documents": docs}, tokens=24, cost_usd=0.0002)

    def chunk(inputs: dict[str, Any]) -> NodeResult:
        docs: list[str] = inputs["deps"]["ingest"]["documents"]
        chunks = [f"[{i}] {d}" for i, d in enumerate(docs)]
        return NodeResult(output={"chunks": chunks, "count": len(chunks)}, tokens=18, cost_usd=0.0001)

    def score_relevance(inputs: dict[str, Any]) -> NodeResult:
        chunks: list[str] = inputs["deps"]["chunk"]["chunks"]
        threshold = float(inputs.get("threshold", 0.5))
        scored = [
            {"chunk": c, "score": round(0.95 - idx * 0.18, 2)}
            for idx, c in enumerate(chunks)
            if (0.95 - idx * 0.18) >= threshold
        ]
        return NodeResult(output={"selected": scored, "threshold": threshold}, tokens=40, cost_usd=0.0004)

    def summarize(inputs: dict[str, Any]) -> NodeResult:
        selected = inputs["deps"]["score_relevance"]["selected"]
        summary = " | ".join(item["chunk"] for item in selected)
        return NodeResult(
            output={"summary": summary, "num_cited": len(selected)},
            tokens=110,
            cost_usd=0.0011,
        )

    def format_report(inputs: dict[str, Any]) -> dict[str, Any]:
        topic = inputs["deps"]["ingest"]["topic"]
        summary = inputs["deps"]["summarize"]["summary"]
        cited = inputs["deps"]["summarize"]["num_cited"]
        return {"report": f"Topic={topic} ({cited} cited): {summary}"}

    dag.node("ingest", ingest, output_schema={"topic": str, "documents": list[str]})
    dag.node("chunk", chunk, deps=("ingest",), output_schema={"chunks": list[str], "count": int})
    dag.node("score_relevance", score_relevance, deps=("chunk",), output_schema={"selected": list, "threshold": float})
    dag.node("summarize", summarize, deps=("score_relevance",), output_schema={"summary": str, "num_cited": int})
    dag.node("format_report", format_report, deps=("ingest", "summarize"), output_schema={"report": str})
    return dag


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synapse-dag", description="Deterministic content-addressed DAG workflow engine.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the built-in AI pipeline demo (fresh run, cache hit, replay, HTML trace).")
    demo.add_argument("--db", default=".synapse_demo.db")
    demo.add_argument("--html", default="synapse_trace.html")
    demo.add_argument("--topic", default="local-llm-quantization")

    insp = sub.add_parser("inspect", help="Inspect a stored run from SQLite WAL DB.")
    insp.add_argument("--db", required=True)
    insp.add_argument("--run-id", required=True)

    exp = sub.add_parser("export-html", help="Export a self-contained HTML trace for a run.")
    exp.add_argument("--db", required=True)
    exp.add_argument("--run-id", required=True)
    exp.add_argument("--out", default="synapse_trace.html")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        dag = build_demo_dag()
        store = SQLiteWALStore(args.db)
        try:
            exe = DAGExecutor(store)
            r1 = exe.run(
                dag,
                initial_inputs={"ingest": {"topic": args.topic}},
                breaker=BudgetBreaker(max_tokens=1000, max_cost_usd=1.0, node_timeout_s=5.0),
            )
            r2 = exe.run(dag, initial_inputs={"ingest": {"topic": args.topic}})
            r3 = exe.replay(
                dag,
                run_id=r1.run_id,
                from_node_id="score_relevance",
                overrides={"threshold": 0.8},
                initial_inputs={"ingest": {"topic": args.topic}},
            )
            export_trace_html(store, r3.run_id, dag=dag, output_path=args.html)
            print(
                json.dumps(
                    {
                        "initial_run": {"run_id": r1.run_id, "status": r1.status, "tokens": r1.total_tokens},
                        "cached_run": {"run_id": r2.run_id, "status": r2.status, "tokens": r2.total_tokens},
                        "replay_run": {
                            "run_id": r3.run_id,
                            "parent_run_id": r3.parent_run_id,
                            "status": r3.status,
                            "tokens": r3.total_tokens,
                            "node_statuses": {k: v.status for k, v in r3.checkpoints.items()},
                        },
                        "html_trace": str(Path(args.html).resolve()),
                    },
                    indent=2,
                )
            )
        finally:
            store.close()
        return 0

    if args.command == "inspect":
        store = SQLiteWALStore(args.db)
        try:
            run = store.get_run(args.run_id)
            if run is None:
                print(f"Run {args.run_id!r} not found.")
                return 2
            cps = store.get_checkpoints(args.run_id)
            print(
                json.dumps(
                    {
                        "run_id": run.run_id,
                        "parent_run_id": run.parent_run_id,
                        "status": run.status,
                        "total_tokens": run.total_tokens,
                        "total_cost_usd": run.total_cost_usd,
                        "nodes": {k: {"status": v.status, "cache_key": v.cache_key, "output": v.output} for k, v in cps.items()},
                    },
                    indent=2,
                )
            )
        finally:
            store.close()
        return 0

    store = SQLiteWALStore(args.db)
    try:
        export_trace_html(store, args.run_id, output_path=args.out)
        print(f"Wrote HTML trace to {args.out}")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
