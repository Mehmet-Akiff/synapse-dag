"""SQLite WAL checkpoint and content-addressed artifact store."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from .cache import canonical_json


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    run_id: str
    node_id: str
    cache_key: str
    inputs_hash: str
    code_hash: str
    schema_version: str
    status: str
    output: Any
    duration_ms: float
    tokens: int
    cost_usd: float
    attempt: int
    error: str | None
    created_at: str


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    parent_run_id: str | None
    status: str
    created_at: str
    finished_at: str | None
    total_tokens: int
    total_cost_usd: float
    metadata: dict[str, Any]


class SQLiteWALStore:
    """Coordinator-thread SQLite WAL persistence for runs, checkpoints, and artifacts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=True enforces all SQLite writes stay on the coordinator thread.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=True)
        self._conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def _init_pragmas_and_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                parent_run_id TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                total_cost_usd REAL NOT NULL DEFAULT 0.0,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                inputs_hash TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                status TEXT NOT NULL,
                output_json TEXT,
                duration_ms REAL NOT NULL DEFAULT 0.0,
                tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                attempt INTEGER NOT NULL DEFAULT 1,
                error TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, node_id),
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS artifacts (
                cache_key TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                inputs_hash TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                output_json TEXT NOT NULL,
                tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def create_run(
        self,
        run_id: str,
        *,
        parent_run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (run_id, parent_run_id, status, created_at, metadata_json)
            VALUES (?, ?, 'RUNNING', ?, ?)
            """,
            (run_id, parent_run_id, _utc_now_iso(), canonical_json(metadata or {})),
        )
        self._conn.commit()

    def finalize_run(
        self,
        run_id: str,
        *,
        status: str,
        total_tokens: int,
        total_cost_usd: float,
    ) -> None:
        self._conn.execute(
            """
            UPDATE runs
            SET status = ?, finished_at = ?, total_tokens = ?, total_cost_usd = ?
            WHERE run_id = ?
            """,
            (status, _utc_now_iso(), total_tokens, total_cost_usd, run_id),
        )
        self._conn.commit()

    def save_checkpoint(
        self,
        *,
        run_id: str,
        node_id: str,
        cache_key: str,
        inputs_hash: str,
        code_hash: str,
        schema_version: str,
        status: str,
        output: Any,
        duration_ms: float,
        tokens: int,
        cost_usd: float,
        attempt: int = 1,
        error: str | None = None,
        store_artifact: bool = False,
    ) -> None:
        now = _utc_now_iso()
        output_json = canonical_json(output) if error is None else None
        self._conn.execute(
            """
            INSERT INTO checkpoints (
                run_id, node_id, cache_key, inputs_hash, code_hash, schema_version,
                status, output_json, duration_ms, tokens, cost_usd, attempt, error, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, node_id) DO UPDATE SET
                cache_key=excluded.cache_key,
                inputs_hash=excluded.inputs_hash,
                code_hash=excluded.code_hash,
                schema_version=excluded.schema_version,
                status=excluded.status,
                output_json=excluded.output_json,
                duration_ms=excluded.duration_ms,
                tokens=excluded.tokens,
                cost_usd=excluded.cost_usd,
                attempt=excluded.attempt,
                error=excluded.error,
                created_at=excluded.created_at
            """,
            (
                run_id,
                node_id,
                cache_key,
                inputs_hash,
                code_hash,
                schema_version,
                status,
                output_json,
                duration_ms,
                tokens,
                cost_usd,
                attempt,
                error,
                now,
            ),
        )
        if store_artifact and error is None and output_json is not None:
            self._conn.execute(
                """
                INSERT INTO artifacts (
                    cache_key, node_id, inputs_hash, code_hash, schema_version,
                    output_json, tokens, cost_usd, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO NOTHING
                """,
                (
                    cache_key,
                    node_id,
                    inputs_hash,
                    code_hash,
                    schema_version,
                    output_json,
                    tokens,
                    cost_usd,
                    now,
                ),
            )
        self._conn.commit()

    def get_artifact(self, cache_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT cache_key, node_id, output_json, tokens, cost_usd, created_at FROM artifacts WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "node_id": row["node_id"],
            "output": json.loads(row["output_json"]),
            "tokens": int(row["tokens"]),
            "cost_usd": float(row["cost_usd"]),
            "created_at": row["created_at"],
        }

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return RunRecord(
            run_id=row["run_id"],
            parent_run_id=row["parent_run_id"],
            status=row["status"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            total_tokens=int(row["total_tokens"]),
            total_cost_usd=float(row["total_cost_usd"]),
            metadata=json.loads(row["metadata_json"]),
        )

    def get_checkpoints(self, run_id: str) -> dict[str, CheckpointRecord]:
        rows = self._conn.execute(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
        result: dict[str, CheckpointRecord] = {}
        for row in rows:
            out = json.loads(row["output_json"]) if row["output_json"] is not None else None
            result[row["node_id"]] = CheckpointRecord(
                run_id=row["run_id"],
                node_id=row["node_id"],
                cache_key=row["cache_key"],
                inputs_hash=row["inputs_hash"],
                code_hash=row["code_hash"],
                schema_version=row["schema_version"],
                status=row["status"],
                output=out,
                duration_ms=float(row["duration_ms"]),
                tokens=int(row["tokens"]),
                cost_usd=float(row["cost_usd"]),
                attempt=int(row["attempt"]),
                error=row["error"],
                created_at=row["created_at"],
            )
        return result

    def list_runs(self) -> list[RunRecord]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [
            RunRecord(
                run_id=row["run_id"],
                parent_run_id=row["parent_run_id"],
                status=row["status"],
                created_at=row["created_at"],
                finished_at=row["finished_at"],
                total_tokens=int(row["total_tokens"]),
                total_cost_usd=float(row["total_cost_usd"]),
                metadata=json.loads(row["metadata_json"]),
            )
            for row in rows
        ]
