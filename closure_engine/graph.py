"""Graph model, deterministic partitioning and scenario generators.

Ownership rules used by the engine:

* A base edge ``(u, v)`` belongs to the partition that owns its *source* ``u``.
  Join lookups for a derived pair ``(x, y)`` therefore read the edge list of
  ``y`` from ``owner(y)``.
* A derived closure pair ``(x, y)`` belongs to the partition that owns its
  *destination* ``y``.  Expansion of ``(x, y)`` joins ``E(y, *)`` and delivers
  every ``(x, z)`` to ``owner(z)``.

That dual ownership is what makes cross-partition delivery real: a pair that
hops between partitions must wait for the next global round, while a hop whose
destination stays on the same partition may take the local fast path.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

Pair = tuple[str, str]


def stable_hash(text: str) -> int:
    """Process-independent hash (Python's ``hash`` is salted per interpreter)."""
    return int.from_bytes(hashlib.blake2s(text.encode("utf-8"), digest_size=8).digest(), "big")


class Partitioner:
    """Deterministic node -> partition mapping, compatible across processes."""

    def __init__(self, n_partitions: int, overrides: dict[str, int] | None = None) -> None:
        if n_partitions < 1:
            raise ValueError("n_partitions must be >= 1")
        self.n_partitions = n_partitions
        self._overrides = dict(overrides or {})
        for node, part in self._overrides.items():
            if not 0 <= part < n_partitions:
                raise ValueError(f"override for {node!r} outside [0, {n_partitions})")

    def owner(self, node: str) -> int:
        if node in self._overrides:
            return self._overrides[node]
        return stable_hash(node) % self.n_partitions

    def as_dict(self) -> dict[str, object]:
        return {"n_partitions": self.n_partitions, "overrides": dict(self._overrides)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Partitioner":
        return cls(int(data["n_partitions"]), dict(data.get("overrides") or {}))


@dataclass
class Graph:
    nodes: list[str]
    edges: list[Pair]
    partitioner: Partitioner
    name: str = "graph"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = [str(n) for n in self.nodes]
        self.edges = [(str(a), str(b)) for a, b in self.edges]
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("duplicate base edges are not allowed")
        unknown = {n for edge in self.edges for n in edge} - set(self.nodes)
        if unknown:
            raise ValueError(f"edges reference nodes not declared: {sorted(unknown)[:5]}")
        self.nodes = sorted(set(self.nodes))

    def node_set(self) -> set[str]:
        return set(self.nodes)

    def adjacency(self) -> dict[str, list[str]]:
        adj: dict[str, list[str]] = {n: [] for n in self.nodes}
        for u, v in self.edges:
            adj[u].append(v)
        return adj

    def owner_of(self, node: str) -> int:
        return self.partitioner.owner(node)

    def edge_owner(self, edge: Pair) -> int:
        return self.owner_of(edge[0])

    def pair_owner(self, pair: Pair) -> int:
        return self.owner_of(pair[1])

    def partitions(self) -> list[int]:
        return list(range(self.partitioner.n_partitions))

    def partition_nodes(self, partition: int) -> list[str]:
        return [n for n in self.nodes if self.owner_of(n) == partition]

    def partition_edges(self, partition: int) -> list[Pair]:
        return [e for e in self.edges if self.edge_owner(e) == partition]

    def partition_index(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {p: [] for p in self.partitions()}
        for n in self.nodes:
            out[self.owner_of(n)].append(n)
        return out

    def stats(self) -> dict[str, object]:
        index = self.partition_index()
        cross = sum(1 for u, v in self.edges if self.owner_of(u) != self.owner_of(v))
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "partitions": self.partitioner.n_partitions,
            "cross_partition_edges": cross,
            "cross_edge_ratio": round(cross / len(self.edges), 4) if self.edges else 0.0,
            "per_partition_nodes": {str(p): len(ns) for p, ns in index.items()},
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "nodes": self.nodes,
            "edges": [list(e) for e in self.edges],
            "partitioner": self.partitioner.as_dict(),
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Graph":
        return cls(
            nodes=list(data["nodes"]),
            edges=[tuple(e) for e in data["edges"]],
            partitioner=Partitioner.from_dict(dict(data["partitioner"])),
            name=str(data.get("name") or "graph"),
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Graph":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------
# Scenario generators
# ---------------------------------------------------------------------------


def _nodes(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


def scenario_chain(n: int = 40) -> tuple[list[str], list[Pair], dict[str, object]]:
    nodes = _nodes("c", n)
    edges = [(nodes[i], nodes[i + 1]) for i in range(n - 1)]
    return nodes, edges, {"scenario": "chain"}


def scenario_cycles(n_parts: int = 5, cycle_size: int = 5) -> tuple[list[str], list[Pair], dict[str, object]]:
    """Several disjoint cycles plus a few chords; closure contains self pairs."""
    nodes: list[str] = []
    edges: list[Pair] = []
    for c in range(n_parts):
        ring = _nodes(f"k{c}_", cycle_size)
        nodes.extend(ring)
        edges.extend((ring[i], ring[(i + 1) % cycle_size]) for i in range(cycle_size))
        if cycle_size >= 4:
            edges.append((ring[0], ring[cycle_size // 2]))
    return nodes, edges, {"scenario": "cycles", "self_pairs_expected": True}


def scenario_cross_hotspot(hot_fan_in: int = 60, spokes: int = 6, depth: int = 4) -> tuple[list[str], list[Pair], dict[str, object]]:
    """Many partitions converge on one hot destination, then fan back out.

    ``hot`` receives an edge from the end of every spoke chain, so every node
    on every spoke reaches it, and its closure cell acquires a huge front.
    The destination of every ``(node, hot)`` pair is the same node, so that
    whole front is owned by one partition: the long tail of the round.  ``hot``
    then feeds a serial chain, so convergence is followed by local-fast-path
    propagation.
    """
    nodes = ["hot"]
    edges: list[Pair] = []
    for s in range(spokes):
        chain = _nodes(f"h{s}_", depth)
        nodes.extend(chain)
        for i in range(depth - 1):
            edges.append((chain[i], chain[i + 1]))
        edges.append((chain[-1], "hot"))
        edges.extend((f"in{s}_{j}", chain[0]) for j in range(hot_fan_in // spokes))
        nodes.extend(f"in{s}_{j}" for j in range(hot_fan_in // spokes))
    tail = _nodes("tail", 30)
    nodes.extend(tail)
    edges.append(("hot", tail[0]))
    edges.extend((tail[i], tail[i + 1]) for i in range(len(tail) - 1))
    return nodes, edges, {"scenario": "cross_hotspot", "hot": "hot", "spokes": spokes}


def scenario_mixed(seed: int = 7, clusters: int = 4, cluster_size: int = 12, bridges: int = 20) -> tuple[list[str], list[Pair], dict[str, object]]:
    """Dense clusters, cycles inside them and random bridges across clusters."""
    rng = random.Random(seed)
    nodes: list[str] = []
    edges: set[Pair] = set()
    for c in range(clusters):
        ring = _nodes(f"m{c}_", cluster_size)
        nodes.extend(ring)
        for i in range(cluster_size):
            edges.add((ring[i], ring[(i + 1) % cluster_size]))  # cycle
            for _ in range(2):
                j = rng.randrange(cluster_size)
                if j != i:
                    edges.add((ring[i], ring[j]))
    for _ in range(bridges):
        a = rng.choice(nodes)
        b = rng.choice(nodes)
        if a != b:
            edges.add((a, b))
    return nodes, sorted(edges), {"scenario": "mixed", "seed": seed}


def scenario_layered(width: int = 6, layers: int = 5) -> tuple[list[str], list[Pair], dict[str, object]]:
    """Bipartite layers: edges only from layer ``i`` down to ``i-1``, no cycles."""
    nodes: list[str] = []
    edges: set[Pair] = set()
    layer_nodes: list[list[str]] = []
    for layer in range(layers):
        row = _nodes(f"L{layer}_", width)
        layer_nodes.append(row)
        nodes.extend(row)
        if layer == 0:
            continue
        for src in row:
            for dst in layer_nodes[layer - 1]:
                edges.add((src, dst))
    return nodes, sorted(edges), {"scenario": "layered"}


def build_scenario(name: str, n_partitions: int = 8, *, overrides: dict[str, int] | None = None, **kwargs: object) -> Graph:
    """Build a named scenario with a deterministic partitioner."""
    builders = {
        "chain": scenario_chain,
        "cycles": scenario_cycles,
        "cross_hotspot": scenario_cross_hotspot,
        "mixed": scenario_mixed,
        "layered": scenario_layered,
    }
    if name not in builders:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(builders)}")
    nodes, edges, meta = builders[name](**kwargs)  # type: ignore[arg-type]
    return Graph(nodes=nodes, edges=edges, partitioner=Partitioner(n_partitions, overrides), name=name, metadata=meta)


def from_edge_list(edges: Iterable[Pair], n_partitions: int = 8, nodes: Iterable[str] | None = None, name: str = "custom", overrides: dict[str, int] | None = None) -> Graph:
    edge_list = [(str(a), str(b)) for a, b in edges]
    if nodes is None:
        node_set = {n for e in edge_list for n in e}
    else:
        node_set = {str(n) for n in nodes} | {n for e in edge_list for n in e}
    return Graph(nodes=sorted(node_set), edges=edge_list, partitioner=Partitioner(n_partitions, overrides), name=name)
