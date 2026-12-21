"""A connector's own `scopes` is read from its stamps only from a pass that started after the mode route switched it: the switch writes the mode, a
new unsafe mark and the marker in one write; a `scopes` without the marker is read legacy and named; nothing but the route writes the marker."""

from __future__ import annotations

import pathlib
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.connectors.api import router as r
from app.core import org_context
from app.services.permissions import currency
from app.services.permissions.access_status import filter_state
from app.services.permissions.currency import (
    CUTOVER_KEY,
    MODE_KEY,
    StampCurrency,
    app_is_current,
    effective_mode,
    switched_in,
)
from app.services.permissions.mode import ENV_ACL_FILTER_MODE, AclFilterMode
from app.services.permissions.scope_fields import (
    SCOPE_FIELDS_VERSION,
    current_scope_generation,
)
from app.services.permissions.structure_generation import UNSAFE_KEY
from app.services.vector_db.scope_backfill import BACKFILL_KEYS, DONE

K = BACKFILL_KEYS
APP_ROOT = pathlib.Path(__file__).resolve().parents[4] / "app"


@pytest.fixture(autouse=True)
def _deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ACL_FILTER_MODE, "shadow")
    monkeypatch.setenv("VECTOR_DB_TYPE", "pgvector")


def passed(**over: Any) -> dict[str, Any]:  # noqa: ANN401
    """An app document whose last pass finished and is current (it read no unsafe mark)."""
    return {"_key": "c1", "status": "IDLE", K["state"]: DONE, K["version"]: SCOPE_FIELDS_VERSION, K["generation"]: current_scope_generation(),
            K["structure_generation"]: 0, **over}


@pytest.mark.parametrize("stored", [{}, {CUTOVER_KEY: None}, {CUTOVER_KEY: 0}, {CUTOVER_KEY: True}, {CUTOVER_KEY: "7"}, {CUTOVER_KEY: -3}],
                         ids=["older_route_or_before_upgrade", "cleared", "zero", "bool", "text", "negative"])
@pytest.mark.parametrize("default", [AclFilterMode.SHADOW, AclFilterMode.SCOPES])
async def test_scopes_without_the_switch_marker_is_read_legacy_and_names_its_blocker(stored: dict, default: AclFilterMode,
                                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    app = passed(**{MODE_KEY: "scopes", **stored})
    assert app_is_current(app) and not switched_in(app)
    assert effective_mode(app, default) is AclFilterMode.LEGACY
    assert filter_state(app, default, store_serves=True) == {"mode": "scopes", "effective": "legacy", "blockers": ["switch_again"]}
    g = MagicMock()
    g.get_nodes_by_field_in = AsyncMock(return_value=[app])
    g.get_org_apps = AsyncMock(return_value=[app])
    assert await StampCurrency(g).read(["c1"], default=default) == (frozenset(), frozenset())
    assert await currency.switched_connectors(g, "o1") == frozenset()


def test_only_the_mode_route_writes_the_marker() -> None:
    """No sweep, start-up or repair path may write it: each of them can run during the rollout the marker exists to come after."""
    names = re.compile(r"\bCUTOVER_KEY\b|aclFilterScopesMark|\bswitch_fields\b")
    users = sorted(str(p.relative_to(APP_ROOT)) for p in APP_ROOT.rglob("*.py") if names.search(p.read_text(encoding="utf-8")))
    assert users == ["connectors/api/router.py", "schema/arango/documents.py", "services/permissions/currency.py"], users
    router = (APP_ROOT / "connectors/api/router.py").read_text(encoding="utf-8")
    assert len(re.findall(r"\bswitch_fields\(", router)) == 1 and "CUTOVER_KEY" not in router


class Apps:
    """One app document; each write lands whole."""

    def __init__(self, doc: dict[str, Any]) -> None:
        self.doc = doc
        self.writes: list[dict[str, Any]] = []

    def graph(self) -> MagicMock:
        g = MagicMock()
        g.get_document = AsyncMock(side_effect=lambda key, coll, **k: dict(self.doc))

        async def update(key: str, coll: str, fields: dict, **k: object) -> bool:
            self.writes.append(dict(fields))
            self.doc.update(fields)
            return True

        g.update_node = AsyncMock(side_effect=update)
        return g

    def pass_ran(self) -> None:
        """A pass that started now finished: it recorded the unsafe mark it read."""
        self.doc[K["unsafe"]] = self.doc.get(UNSAFE_KEY)


async def _switch(g: MagicMock, mode: str) -> dict:
    req = MagicMock()
    req.state.user = {"userId": "u1", "orgId": "o1", "role": "admin"}
    req.app.state.connector_registry.get_connector_instance = AsyncMock(return_value={"id": "c1"})
    with org_context.for_org("o1", job="test"):
        return await r.set_permission_filter("c1", r.PermissionFilterRequest(mode=mode), req, g)


@pytest.mark.parametrize("away", ["legacy", "inherit"])
async def test_every_switch_into_scopes_pays_one_pass_and_only_a_pass_that_started_after_it_counts(away: str) -> None:
    apps = Apps(passed())
    g = apps.graph()
    assert app_is_current(apps.doc)
    marks = []
    for _ in range(3):
        assert (await _switch(g, "scopes"))["effective"] == "legacy"
        assert len(apps.writes[-1]) == 3 and apps.writes[-1][CUTOVER_KEY] == apps.writes[-1][UNSAFE_KEY]      # one write holds all three
        marks.append(apps.doc[CUTOVER_KEY])
        assert not app_is_current(apps.doc)                       # the pass from before the switch is not trusted
        apps.pass_ran()
        assert app_is_current(apps.doc) and effective_mode(apps.doc, AclFilterMode.SHADOW) is AclFilterMode.SCOPES
        assert filter_state(apps.doc, AclFilterMode.SHADOW, store_serves=True)["effective"] == "scopes"
        await _switch(g, away)
        assert apps.doc.get(CUTOVER_KEY) is None                  # a `scopes` written later without the route is not trusted
        apps.doc[MODE_KEY] = "scopes"                             # (as an older release's route would write it)
        assert effective_mode(apps.doc, AclFilterMode.SHADOW) is AclFilterMode.LEGACY
    assert len(set(marks)) == 3
