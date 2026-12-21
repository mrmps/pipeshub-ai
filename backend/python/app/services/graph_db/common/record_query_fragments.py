"""The record query's store fragments: one builder per query dialect behind one
protocol. See ``docs/record-query.md``.

A provider asks its dialect's builder for the text of a rule instead of spelling
the rule inline, so the rule reads the same on every store and a store
difference stays a per-dialect constant here, never a store-name branch in
shared code. A builder only builds text; the provider binds parameters and runs
the query.

Two kinds of fragment, by what the query that uses them returns:

- a **key fragment** narrows a scan (candidates, a walk, a prune). The scan runs
  over records the asker may not read, so a query built from key fragments
  returns record ids and sort keys only, never a property of a record;
- a **fact fragment** reads record facts (field values, names, people, links).
  It takes ``admitted: AdmittedIds``, required: the access check's proof for
  exactly the ids it reads, so no fact is read for a record the check has not
  admitted.

Access is decided once, by the access check (``entity_permissions.admit``); no
fragment here re-states who may read what.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from app.config.constants.arangodb import CollectionNames
from app.services.graph_db.common.record_visibility import (
    aql_live_record,
    cypher_live_record,
    sql_live_record,
)

if TYPE_CHECKING:
    from app.modules.retrieval.entity_permissions import AdmittedIds


class Dialect(str, Enum):
    CYPHER = "cypher"
    AQL = "aql"
    SQL = "sql"


class FragmentKind(str, Enum):
    KEYS = "keys"
    FACTS = "facts"


@dataclass(frozen=True)
class FactScope:
    """The clause that binds ``alias`` to each admitted record, and the
    parameters it needs (only the admitted ids)."""

    text: str
    params: dict[str, Any]


@runtime_checkable
class RecordQueryFragments(Protocol):
    """The fragments every dialect builds. ``KINDS`` names each method's kind; a
    fact fragment takes ``admitted`` keyword only, never defaulted."""

    dialect: Dialect
    KINDS: dict[str, FragmentKind]

    def live_record(self, alias: str) -> str:
        """Key fragment: ``alias`` is a record that is not in the trash."""
        ...

    def admitted_records(self, alias: str, param: str, *, admitted: AdmittedIds) -> FactScope:
        """Fact fragment: ``alias`` is each admitted record, from the ids bound as ``param``."""
        ...

    def same_family(self, child: str, parent: str, param: str) -> str:
        """Key fragment: ``child`` and ``parent`` are of one record-type family; ``param`` holds the families
        (``record_types.family_type_sets``), each a list of record types."""
        ...

    def role_missing(self, alias: str, param: str, org_param: str) -> str:
        """Key fragment: ``alias`` has no person-role edge of a type in ``param`` to a person of the org in
        ``org_param``. A prune of known misses for "nobody holds the role": the evaluator decides every record kept."""
        ...


@runtime_checkable
class HierarchyFragments(Protocol):
    """The walk and parent fragments of a dialect whose provider serves the hierarchy."""

    def walk_link_hop(self, root: str, member: str, edge: str, direction: str) -> str:
        """Key fragment: the pattern from ``root`` to ``member`` over one record link ``edge``, in ``direction``
        ("out": root to member, "in": member to root, "any")."""
        ...

    def parent_ids(self, alias: str, param: str, *, admitted: AdmittedIds) -> str:
        """Fact fragment: the ids of the PARENT_CHILD parents of each admitted record ``alias`` that are of its own
        family (``param`` holds the families), at most ``PARENTS_PER_ROW``. Ids only, so the engine admits each
        before it reads anything of it."""
        ...


# Parents read per row: a record of a tree has one; more says the source wrote a diamond.
PARENTS_PER_ROW = 5
_DIRECTIONS = ("out", "in", "any")

_KINDS: dict[str, FragmentKind] = {
    "live_record": FragmentKind.KEYS, "admitted_records": FragmentKind.FACTS, "same_family": FragmentKind.KEYS,
    "role_missing": FragmentKind.KEYS,
}
_HIERARCHY_KINDS: dict[str, FragmentKind] = {
    **_KINDS, "walk_link_hop": FragmentKind.KEYS, "parent_ids": FragmentKind.FACTS,
}


def _direction(direction: str) -> str:
    # The direction is spelled into the query text, so only a member of the closed set reaches it.
    for known in _DIRECTIONS:
        if known == direction:
            return known
    raise ValueError(f"not a link direction: {direction!r}")


def _ids(admitted: AdmittedIds) -> list[str]:
    # Imported here: the access module imports this package's helpers. Whoever holds a proof has it loaded.
    from app.modules.retrieval.entity_permissions import AdmittedIds

    if not isinstance(admitted, AdmittedIds):
        raise TypeError("a fact fragment needs the access check's AdmittedIds")
    return list(admitted.ids)


class CypherFragments:
    dialect = Dialect.CYPHER
    KINDS = _HIERARCHY_KINDS

    def live_record(self, alias: str) -> str:
        return cypher_live_record(alias)

    def admitted_records(self, alias: str, param: str, *, admitted: AdmittedIds) -> FactScope:
        ids = _ids(admitted)
        return FactScope(f"UNWIND ${param} AS {alias}_id WITH DISTINCT {alias}_id "
                         f"MATCH ({alias}:Record {{id: {alias}_id}})", {param: ids})

    def same_family(self, child: str, parent: str, param: str) -> str:
        return f"any(fam IN ${param} WHERE {child}.recordType IN fam AND {parent}.recordType IN fam)"

    def role_missing(self, alias: str, param: str, org_param: str) -> str:
        return (f"NOT EXISTS {{ MATCH ({alias})-[rm:ENTITYRELATIONS]-(rp:User|Person) "
                f"WHERE rm.edgeType IN ${param} AND rp.orgId = ${org_param} }}")

    def walk_link_hop(self, root: str, member: str, edge: str, direction: str) -> str:
        left, right = {"out": ("-", "->"), "in": ("<-", "-"), "any": ("-", "-")}[_direction(direction)]
        return f"({root}){left}[{edge}:RECORD_LINK]{right}({member}:Record)"

    def parent_ids(self, alias: str, param: str, *, admitted: AdmittedIds) -> str:
        _ids(admitted)
        return (f"[(par:Record)-[pr:NODE_RELATION]->({alias}) WHERE pr.relationshipType = 'PARENT_CHILD' "
                f"AND par.orgId = {alias}.orgId AND {cypher_live_record('par')} "
                f"AND {self.same_family(alias, 'par', param)} | par.id][..{PARENTS_PER_ROW}]")


class AqlFragments:
    dialect = Dialect.AQL
    KINDS = _HIERARCHY_KINDS

    def live_record(self, alias: str) -> str:
        return aql_live_record(alias)

    def admitted_records(self, alias: str, param: str, *, admitted: AdmittedIds) -> FactScope:
        ids = _ids(admitted)
        return FactScope(f"FOR {alias}_id IN @{param} "
                         f"LET {alias} = DOCUMENT({CollectionNames.RECORDS.value}, {alias}_id) "
                         f"FILTER {alias} != null", {param: ids})

    def same_family(self, child: str, parent: str, param: str) -> str:
        return (f"LENGTH(FOR fam IN @{param} FILTER {child}.recordType IN fam AND {parent}.recordType IN fam "
                "LIMIT 1 RETURN 1) > 0")

    def role_missing(self, alias: str, param: str, org_param: str) -> str:
        return (f"LENGTH(FOR rp, rm IN 1..1 ANY {alias} {CollectionNames.ENTITY_RELATIONS.value} "
                f'FILTER (IS_SAME_COLLECTION("{CollectionNames.USERS.value}", rp) '
                f'OR IS_SAME_COLLECTION("{CollectionNames.PEOPLE.value}", rp)) '
                f"AND rm.edgeType IN @{param} AND rp.orgId == @{org_param} LIMIT 1 RETURN 1) == 0")

    def walk_link_hop(self, root: str, member: str, edge: str, direction: str) -> str:
        keyword = {"out": "OUTBOUND", "in": "INBOUND", "any": "ANY"}[_direction(direction)]
        return f"FOR {member}, {edge} IN 1..1 {keyword} {root} {CollectionNames.RECORD_LINKS.value}"

    def parent_ids(self, alias: str, param: str, *, admitted: AdmittedIds) -> str:
        _ids(admitted)
        return (f"(FOR par, pr IN 1..1 INBOUND {alias} {CollectionNames.NODE_RELATIONS.value} "
                f'FILTER pr.relationshipType == "PARENT_CHILD" '
                f'AND IS_SAME_COLLECTION("{CollectionNames.RECORDS.value}", par) AND par.orgId == {alias}.orgId '
                f"AND {aql_live_record('par')} AND {self.same_family(alias, 'par', param)} "
                f"LIMIT {PARENTS_PER_ROW} RETURN par._key)")


class SqlFragments:
    """Over ``graph.nodes`` rows; ``param`` is the caller's placeholder (``$2``)."""

    dialect = Dialect.SQL
    KINDS = _KINDS

    def live_record(self, alias: str) -> str:
        return sql_live_record(alias)

    def admitted_records(self, alias: str, param: str, *, admitted: AdmittedIds) -> FactScope:
        ids = _ids(admitted)
        return FactScope(f"{alias}.coll = '{CollectionNames.RECORDS.value}' AND {alias}.id = ANY({param}::text[])",
                         {param: ids})

    def role_missing(self, alias: str, param: str, org_param: str) -> str:
        """``param`` is a text[] of edge types; a person edge is an entity-relations row with the record on one side
        and a user or person node on the other."""
        people = f"('{CollectionNames.USERS.value}', '{CollectionNames.PEOPLE.value}')"
        return (f"NOT EXISTS (SELECT 1 FROM graph.edges rm JOIN graph.nodes rp ON rp.org_id = rm.org_id "
                f"AND ((rm.from_coll = '{CollectionNames.RECORDS.value}' AND rm.from_id = {alias}.id "
                f"AND rp.coll = rm.to_coll AND rp.id = rm.to_id) "
                f"OR (rm.to_coll = '{CollectionNames.RECORDS.value}' AND rm.to_id = {alias}.id "
                f"AND rp.coll = rm.from_coll AND rp.id = rm.from_id)) "
                f"WHERE rm.org_id = {alias}.org_id AND rm.coll = '{CollectionNames.ENTITY_RELATIONS.value}' "
                f"AND rp.coll IN {people} AND rm.doc->>'edgeType' = ANY({param}::text[]) "
                f"AND rp.doc->>'orgId' = {org_param})")

    def same_family(self, child: str, parent: str, param: str) -> str:
        """``param`` is a jsonb array of arrays of record types."""
        return (f"EXISTS (SELECT 1 FROM jsonb_array_elements({param}::jsonb) AS fam(types) "
                f"WHERE fam.types ? ({child}.doc->>'recordType') AND fam.types ? ({parent}.doc->>'recordType'))")


FRAGMENTS: dict[Dialect, RecordQueryFragments] = {
    b.dialect: b for b in (CypherFragments(), AqlFragments(), SqlFragments())
}


def fragments_for(dialect: Dialect) -> RecordQueryFragments:
    """The builder for ``dialect``."""
    return FRAGMENTS[Dialect(dialect)]


def hierarchy_fragments_for(dialect: Dialect) -> HierarchyFragments:
    """The walk and parent builder for ``dialect``; a TypeError for a dialect whose provider does not serve them."""
    builder = FRAGMENTS[Dialect(dialect)]
    if not isinstance(builder, HierarchyFragments):
        raise TypeError(f"{dialect} builds no hierarchy fragments")
    return builder


__all__ = [
    "FRAGMENTS",
    "PARENTS_PER_ROW",
    "AqlFragments",
    "CypherFragments",
    "Dialect",
    "FactScope",
    "FragmentKind",
    "HierarchyFragments",
    "RecordQueryFragments",
    "SqlFragments",
    "fragments_for",
    "hierarchy_fragments_for",
]
