"""Cross-platform timeout and budget circuit breaker for synapse-dag."""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from typing import Any, Callable


class BudgetTrippedError(RuntimeError):
    """Raised when accumulated token or USD cost exceeds configured limits."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class NodeTimeoutError(TimeoutError):
    """Raised when a node exceeds its cross-platform execution timeout."""

    def __init__(self, node_id: str, timeout_s: float) -> None:
        self.node_id = node_id
        self.timeout_s = timeout_s
        super().__init__(f"Node {node_id!r} exceeded timeout of {timeout_s:.3f}s")


@dataclass(frozen=True, slots=True)
class BudgetBreaker:
    """Enforces token, USD cost, retry, and cross-platform wall-clock timeouts."""

    max_tokens: int | None = None
    max_cost_usd: float | None = None
    node_timeout_s: float | None = None
    max_retries: int = 0

    def check_budget(self, total_tokens: int, total_cost_usd: float) -> None:
        if self.max_tokens is not None and total_tokens > self.max_tokens:
            raise BudgetTrippedError(
                f"Token budget exceeded: {total_tokens} > max_tokens={self.max_tokens}"
            )
        if self.max_cost_usd is not None and total_cost_usd > self.max_cost_usd:
            raise BudgetTrippedError(
                f"Cost budget exceeded: ${total_cost_usd:.6f} > max_cost_usd=${self.max_cost_usd:.6f}"
            )

    def can_start_next(self, total_tokens: int, total_cost_usd: float) -> None:
        if self.max_tokens is not None and total_tokens >= self.max_tokens and total_tokens > 0:
            raise BudgetTrippedError(
                f"Token budget reached before next node: {total_tokens} >= max_tokens={self.max_tokens}"
            )
        if self.max_cost_usd is not None and total_cost_usd >= self.max_cost_usd and total_cost_usd > 0:
            raise BudgetTrippedError(
                f"Cost budget reached before next node: ${total_cost_usd:.6f} >= max_cost_usd=${self.max_cost_usd:.6f}"
            )

    def execute_with_policy(
        self,
        node_id: str,
        fn: Callable[[dict[str, Any]], Any],
        inputs: dict[str, Any],
    ) -> tuple[Any, int]:
        """Run ``fn(inputs)`` with retries and cross-platform ThreadPoolExecutor timeout.

        Returns ``(raw_result, attempts_used)``.
        """
        last_exc: Exception | None = None
        attempts = max(1, self.max_retries + 1)

        for attempt in range(1, attempts + 1):
            if self.node_timeout_s is None:
                try:
                    return fn(inputs), attempt
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt >= attempts:
                        raise
            else:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = pool.submit(fn, inputs)
                try:
                    res = future.result(timeout=self.node_timeout_s)
                    pool.shutdown(wait=True)
                    return res, attempt
                except concurrent.futures.TimeoutError as exc:
                    future.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise NodeTimeoutError(node_id, self.node_timeout_s) from exc
                except Exception as exc:  # noqa: BLE001
                    pool.shutdown(wait=True)
                    last_exc = exc
                    if attempt >= attempts:
                        raise

        assert last_exc is not None
        raise last_exc
