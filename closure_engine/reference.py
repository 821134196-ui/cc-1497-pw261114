"""Single-process fixed points used as oracles and as the local fast path.

``reference_closure`` is the naive O(n^3) fixpoint -- deliberately the least
clever implementation so it can be trusted to be *right* rather than fast.
``worklist_closure`` is the semi-naive single-process fixpoint; it shares no
code with the distributed engine on purpose, so a disagreement between the two
implementations cannot be a shared bug.
"""

from __future__ import annotations

from collections import deque

from .graph import Graph, Pair


def reference_closure(graph: Graph) -> set[Pair]:
    """Naive transitive closure over the graph's node universe."""
    C: set[Pair] = set(graph.edges)
    changed = True
    while changed:
        changed = False
        # For every (x, y) in C and (y, z) in E, derive (x, z); E is C restricted
        # to base edges, but since we union in place it suffices to iterate over
        # adjacency of y within C-derived-but-source-y edges.
        adjacency: dict[str, list[str]] = {}
        for a, b in graph.edges:
            adjacency.setdefault(a, []).append(b)
        for x, y in list(C):
            for z in adjacency.get(y, ()):
                if (x, z) not in C:
                    C.add((x, z))
                    changed = True
    return C


def worklist_closure(graph: Graph) -> set[Pair]:
    """Semi-naive single-process closure with a deque worklist."""
    adjacency: dict[str, list[str]] = {}
    for a, b in graph.edges:
        adjacency.setdefault(a, []).append(b)
    C: set[Pair] = set(graph.edges)
    work: deque[Pair] = deque(graph.edges)
    while work:
        x, y = work.popleft()
        for z in adjacency.get(y, ()):
            if (x, z) not in C:
                C.add((x, z))
                work.append((x, z))
    return C


def local_closure(starts: set[Pair], local_adjacency: dict[str, list[str]]) -> set[Pair]:
    """Merge-free local expansion of ``starts`` using only local adjacency.

    Returns every pair that can be derived without leaving the partition.
    The direct ``(a, b)`` edges are merged into the result because they are
    facts of the partition; the starts are included as well.
    """
    C: set[Pair] = set(starts)
    work: deque[Pair] = deque(starts)
    while work:
        x, y = work.popleft()
        for z in local_adjacency.get(y, ()):
            if (x, z) not in C:
                C.add((x, z))
                work.append((x, z))
    return C


def closure_from_edges(edges: list[Pair]) -> set[Pair]:
    """Convenience: closure of an edge list with no node universe."""
    adjacency: dict[str, list[str]] = {}
    for a, b in edges:
        adjacency.setdefault(a, []).append(b)
    C: set[Pair] = set(edges)
    work: deque[Pair] = deque(edges)
    while work:
        x, y = work.popleft()
        for z in adjacency.get(y, ()):
            if (x, z) not in C:
                C.add((x, z))
                work.append((x, z))
    return C


def closure_rounds(graph: Graph) -> list[list[Pair]]:
    """Fronts of a synchronous BFS: ``fronts[k] = pairs derived exactly at k``."""
    C: set[Pair] = set(graph.edges)
    adjacency: dict[str, list[str]] = {}
    for a, b in graph.edges:
        adjacency.setdefault(a, []).append(b)
    fronts: list[list[Pair]] = [list(graph.edges)]
    while fronts[-1]:
        nxt: list[Pair] = []
        for x, y in fronts[-1]:
            for z in adjacency.get(y, ()):
                if (x, z) not in C:
                    C.add((x, z))
                    nxt.append((x, z))
        fronts.append(nxt)
    return [f for f in fronts if f]
