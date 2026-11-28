"""V0.3 S7: aggregate must push $limit N+1 and only consume N+1 docs."""

from __future__ import annotations

from typing import Any, Iterator, List
from unittest.mock import MagicMock

from holmes.plugins.toolsets.mongodb.mongodb import MongoDBToolset


class _CountingCursor:
    def __init__(self, docs: List[Any]):
        self._docs = docs
        self.closed = False
        self.yielded = 0

    def __iter__(self) -> Iterator[Any]:
        for doc in self._docs:
            self.yielded += 1
            yield doc

    def close(self) -> None:
        self.closed = True


def _toolset_with_mock(max_rows: int = 3, timeout_seconds: int = 15) -> tuple[MongoDBToolset, MagicMock, list]:
    ts = MongoDBToolset(name="mongodb", enabled=True)
    # Bypass prerequisites: inject a minimal config + client stub.
    from holmes.plugins.toolsets.mongodb.mongodb import MongoDBConfig

    ts.config = MongoDBConfig(
        connection_url="mongodb://localhost:27017/test",
        default_database="test",
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
        read_only=True,
    )
    captured: list = []
    coll = MagicMock()

    def _aggregate(pipeline, **kwargs):
        captured.append({"pipeline": pipeline, "kwargs": kwargs})
        # Simulate a large result set; cursor still yields many unless caller stops.
        return _CountingCursor([{"_id": i} for i in range(50)])

    coll.aggregate.side_effect = _aggregate
    db = MagicMock()
    db.__getitem__.return_value = coll
    client = MagicMock()
    client.__getitem__.return_value = db
    ts._client = client
    return ts, coll, captured


def test_aggregate_appends_limit_n_plus_one_and_sets_truncated():
    ts, coll, captured = _toolset_with_mock(max_rows=3)
    out = ts.execute_aggregate(
        collection="series",
        pipeline=[{"$match": {"status": "ok"}}, {"$group": {"_id": "$type", "n": {"$sum": 1}}}],
    )
    assert len(captured) == 1
    pipeline = captured[0]["pipeline"]
    assert pipeline[-1] == {"$limit": 4}
    assert captured[0]["kwargs"]["maxTimeMS"] == 15_000
    assert out["truncated"] is True
    assert out["count"] == 3
    assert len(out["documents"]) == 3


def test_aggregate_not_truncated_when_under_limit():
    ts, coll, captured = _toolset_with_mock(max_rows=10)

    # Override aggregate to return fewer than N docs
    cursor = _CountingCursor([{"_id": 1}, {"_id": 2}])
    coll.aggregate.side_effect = None
    coll.aggregate.return_value = cursor

    out = ts.execute_aggregate(collection="series", pipeline=[{"$match": {}}])
    assert out["truncated"] is False
    assert out["count"] == 2
    assert cursor.closed is True


def test_aggregate_preserves_existing_limit_stage_then_caps():
    ts, _, captured = _toolset_with_mock(max_rows=5)
    ts.execute_aggregate(
        collection="series",
        pipeline=[{"$match": {}}, {"$limit": 100}],
    )
    pipeline = captured[0]["pipeline"]
    assert {"$limit": 100} in pipeline
    assert pipeline[-1] == {"$limit": 6}
