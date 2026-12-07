"""Distributed relation-closure engine with round barriers and pointwise delivery.

The engine computes the transitive closure of a binary relation (a directed
graph) while the relation is physically partitioned.  Every derived pair is
delivered *pointwise*: the worker that discovers a pair durably records it and
the coordinator schedules its expansion on the partition that owns the pair.

See ``README.md`` for the execution model and the recovery contract.
"""

__version__ = "0.1.0"
