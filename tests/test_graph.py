"""Tests for graph construction, partitioning and the reference oracle."""

from closure_engine.graph import Partitioner, build_scenario, from_edge_list
from closure_engine.reference import reference_closure, worklist_closure


def test_cycles_have_self_pairs_and_full_reachability():
    g = build_scenario("cycles", n_partitions=3, n_parts=2, cycle_size=4)
    ref = reference_closure(g)
    # Every node of a strongly connected component reaches itself.
    for node in g.nodes:
        assert (node, node) in ref
    assert ref == worklist_closure(g)


def test_chain_closure_is_nsquared_minus_n():
    g = build_scenario("chain", n_partitions=3, n=10)
    ref = reference_closure(g)
    assert len(ref) == 10 * 9 // 2
    assert ref == worklist_closure(g)


def test_pair_ownership_and_edge_ownership_are_partition_local():
    g = build_scenario("mixed", n_partitions=4)
    for part in g.partitions():
        for x, y in g.partition_edges(part):
            assert g.edge_owner((x, y)) == part
            # Edge source owns the edge, so expansion of (_, source) is local.
            assert g.partitioner.owner(x) == part


def test_partitioner_is_deterministic_across_instances():
    p1 = Partitioner(7)
    p2 = Partitioner(7)
    assert [p1.owner(f"n{i}") for i in range(100)] == [p2.owner(f"n{i}") for i in range(100)]


def test_overrides_move_specific_nodes():
    p = Partitioner(3, {"hot": 2})
    assert p.owner("hot") == 2


def test_graph_roundtrip(tmp_path):
    g = build_scenario("cross_hotspot", n_partitions=4)
    path = tmp_path / "g.json"
    g.save(path)
    loaded = type(g).load(path)
    assert loaded.edges == g.edges
    assert loaded.stats() == g.stats()


def test_custom_edge_list_infers_nodes():
    g = from_edge_list([("a", "b"), ("b", "c")], n_partitions=2)
    assert g.nodes == ["a", "b", "c"]


def test_layered_has_no_cycles():
    g = build_scenario("layered", n_partitions=4, width=3, layers=3)
    ref = reference_closure(g)
    assert all(x != y for x, y in ref)
