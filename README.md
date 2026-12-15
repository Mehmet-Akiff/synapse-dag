# Synapse DAG

[![CI](https://github.com/Mehmet-Akiff/synapse-dag/actions/workflows/ci.yml/badge.svg)](https://github.com/Mehmet-Akiff/synapse-dag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

**Deterministic, Resumable, Content-Addressed DAG Workflow Engine for AI & Data Pipelines** in pure Python 3.12 stdlib — featuring SQLite WAL checkpointing, time-travel replay with downstream invalidation, typed schema enforcement, cross-platform circuit breakers, and a self-contained HTML execution-graph trace exporter.

## Architecture

```mermaid
flowchart TB
    DAG[DAG Definition + Kahn Topo Sort + DFS Cycle Extraction] --> EXE[Coordinator DAGExecutor]
    EXE --> SCH[Typed Schema Validator]
    EXE --> KEY[SHA-256 Canonical JSON Cache Key]
    EXE --> BRK[Cross-Platform BudgetBreaker: ThreadPoolExecutor Timeout + Token/USD Caps]
    KEY --> WAL[(SQLite WAL Store: runs, checkpoints, artifacts)]
    EXE --> WAL
    WAL --> RPL[Time-Travel Replay + Downstream Invalidation]
    WAL --> HTML[Standalone Interactive SVG + JSON Trace Exporter]
```

## Core Design

1. **Deterministic DAG Validation (`graph.py`)**: Uses Kahn's algorithm with lexicographic heap tie-breaking for reproducible execution order and topological layer extraction, plus DFS cycle tracing raising `CycleDetectedError(cycle)` and `MissingDependencyError`.
2. **Content-Addressed Caching (`cache.py`)**: Every node execution derives a deterministic key:
   $$\text{cache\_key} = \text{SHA256}\!\left(\text{canonical\_json}\!\left(\{\text{node\_id}, \text{code\_hash}, \text{inputs\_hash}, \text{schema\_version}\}\right)\right)$$
3. **SQLite WAL Store (`store.py`)**: Uses `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` with strictly coordinator-thread serialized writes across `runs`, `checkpoints`, and `artifacts` tables.
4. **Time-Travel Replay (`executor.py`)**: `replay(dag, run_id=..., from_node_id=..., overrides=...)` links a new child run via `parent_run_id`, restores unaffected ancestors (`REPLAYED_CACHED`), re-executes the overridden node, and selectively invalidates only downstream nodes whose `inputs_hash` actually changed.
5. **Cross-Platform Circuit Breakers (`breaker.py`)**: Enforces `max_tokens`, `max_cost_usd`, `max_retries`, and `node_timeout_s` via `concurrent.futures.ThreadPoolExecutor` + `future.result(timeout=...)` (works identically on Windows, Linux, and macOS), preserving all previously committed checkpoints upon `TRIPPED_BUDGET` or `TIMED_OUT`.
6. **Self-Contained HTML Trace (`trace_html.py`)**: Renders a zero-CDN interactive dark-theme layered SVG DAG with status badges (`EXECUTED`, `CACHE_HIT`, `REPLAYED_CACHED`, `FAILED`, `TIMED_OUT`, `TRIPPED_BUDGET`) and click-to-inspect JSON artifact details.

## Quickstart

```bash
python -m pip install --no-build-isolation -e ".[dev]"

# Run the built-in 5-node demo (fresh run -> cache hit -> time-travel replay -> HTML trace)
synapse-dag demo --db .synapse_demo.db --html synapse_trace.html
```

### Python API Example

```python
from synapse_dag import BudgetBreaker, DAG, DAGExecutor, NodeResult, SQLiteWALStore, export_trace_html

dag = (
    DAG()
    .node("ingest", lambda inp: NodeResult({"text": inp["doc"]}, tokens=20, cost_usd=0.0002))
    .node("analyze", lambda inp: NodeResult({"len": len(inp["deps"]["ingest"]["text"])}, tokens=45, cost_usd=0.0005), deps=("ingest",))
)

store = SQLiteWALStore("pipeline.db")
exe = DAGExecutor(store)
run1 = exe.run(dag, initial_inputs={"ingest": {"doc": "hello world"}}, breaker=BudgetBreaker(max_tokens=500, node_timeout_s=5.0))
run2 = exe.replay(dag, run_id=run1.run_id, from_node_id="ingest", overrides={"doc": "updated prompt"})
export_trace_html(store, run2.run_id, dag=dag, output_path="trace.html")
store.close()
```

## Testing

```bash
python -m pytest -v
```

## License

MIT License — Copyright (c) 2026 Mehmet Akif Ürey.
