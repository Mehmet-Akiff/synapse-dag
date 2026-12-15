"""DAG definition, Kahn topological sort, and DFS cycle extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Callable, Iterable

from .cache import compute_code_hash


class MissingDependencyError(ValueError):
    """Raised when a node declares a dependency that is not present in the DAG."""

    def __init__(self, node_id: str, missing_dep: str) -> None:
        self.node_id = node_id
        self.missing_dep = missing_dep
        super().__init__(f"Node {node_id!r} depends on missing node {missing_dep!r}.")


class CycleDetectedError(ValueError):
    """Raised when the DAG contains a directed cycle."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__(f"Cycle detected in DAG: {' -> '.join(cycle)}")


@dataclass(slots=True)
class NodeSpec:
    """A single computation node in a Synapse DAG."""

    node_id: str
    fn: Callable[[dict[str, Any]], Any]
    deps: tuple[str, ...] = ()
    input_schema: Any = None
    output_schema: Any = None
    schema_version: str = "1.0"
    code_hash: str | None = None

    def resolved_code_hash(self) -> str:
        return self.code_hash if self.code_hash is not None else compute_code_hash(self.fn)


class DAG:
    """Directed Acyclic Graph container with deterministic Kahn + DFS validation."""

    def __init__(self, nodes: Iterable[NodeSpec] = ()) -> None:
        self._nodes: dict[str, NodeSpec] = {}
        for node in nodes:
            self.add_node(node)

    def add_node(self, node: NodeSpec) -> "DAG":
        if not node.node_id:
            raise ValueError("node_id cannot be empty.")
        if node.node_id in self._nodes:
            raise ValueError(f"Duplicate node_id {node.node_id!r}.")
        self._nodes[node.node_id] = node
        return self

    def node(
        self,
        node_id: str,
        fn: Callable[[dict[str, Any]], Any],
        *,
        deps: Iterable[str] = (),
        input_schema: Any = None,
        output_schema: Any = None,
        schema_version: str = "1.0",
        code_hash: str | None = None,
    ) -> "DAG":
        return self.add_node(
            NodeSpec(
                node_id=node_id,
                fn=fn,
                deps=tuple(deps),
                input_schema=input_schema,
                output_schema=output_schema,
                schema_version=schema_version,
                code_hash=code_hash,
            )
        )

    @property
    def nodes(self) -> dict[str, NodeSpec]:
        return dict(self._nodes)

    def _validate_deps_exist(self) -> None:
        for nid, spec in self._nodes.items():
            for dep in spec.deps:
                if dep not in self._nodes:
                    raise MissingDependencyError(nid, dep)

    def _extract_cycle_dfs(self) -> list[str]:
        # 0 = unvisited, 1 = visiting, 2 = visited
        state: dict[str, int] = {nid: 0 for nid in sorted(self._nodes)}
        stack: list[str] = []
        adj: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, spec in self._nodes.items():
            for dep in spec.deps:
                adj[dep].append(nid)
        for nid in adj:
            adj[nid].sort()

        def dfs(u: str) -> list[str] | None:
            state[u] = 1
            stack.append(u)
            for v in adj[u]:
                if state[v] == 1:
                    idx = stack.index(v)
                    return stack[idx:] + [v]
                if state[v] == 0:
                    found = dfs(v)
                    if found is not None:
                        return found
            stack.pop()
            state[u] = 2
            return None

        for nid in sorted(self._nodes):
            if state[nid] == 0:
                found = dfs(nid)
                if found is not None:
                    return found
        return []

    def topological_order(self) -> list[str]:
        """Validate DAG via Kahn's algorithm and return deterministic topological order."""
        self._validate_deps_exist()

        in_degree: dict[str, int] = {nid: len(set(spec.deps)) for nid, spec in self._nodes.items()}
        dependents: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, spec in self._nodes.items():
            for dep in set(spec.deps):
                dependents[dep].append(nid)

        heap: list[str] = [nid for nid, deg in in_degree.items() if deg == 0]
        heapq.heapify(heap)

        order: list[str] = []
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in sorted(dependents[u]):
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    heapq.heappush(heap, v)

        if len(order) != len(self._nodes):
            cycle = self._extract_cycle_dfs()
            raise CycleDetectedError(cycle)

        return order

    def topological_layers(self) -> list[list[str]]:
        """Group nodes into deterministic topological execution/visualization layers."""
        order = self.topological_order()
        depth: dict[str, int] = {}
        for nid in order:
            deps = self._nodes[nid].deps
            depth[nid] = 0 if not deps else 1 + max(depth[d] for d in deps)

        max_depth = max(depth.values(), default=-1)
        layers: list[list[str]] = [[] for _ in range(max_depth + 1)]
        for nid in order:
            layers[depth[nid]].append(nid)
        for layer in layers:
            layer.sort()
        return layers

    def get_ancestors(self, node_id: str) -> set[str]:
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node {node_id!r}")
        ancestors: set[str] = set()
        stack = list(self._nodes[node_id].deps)
        while stack:
            cur = stack.pop()
            if cur not in ancestors:
                ancestors.add(cur)
                stack.extend(self._nodes[cur].deps)
        return ancestors

    def get_descendants(self, node_id: str) -> set[str]:
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node {node_id!r}")
        dependents: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, spec in self._nodes.items():
            for dep in spec.deps:
                dependents[dep].append(nid)
        descendants: set[str] = set()
        stack = list(dependents[node_id])
        while stack:
            cur = stack.pop()
            if cur not in descendants:
                descendants.add(cur)
                stack.extend(dependents[cur])
        return descendants
