"""Unit tests for CouchbaseChatMessageHistory error handling."""

from datetime import timedelta
from types import SimpleNamespace
from typing import Iterable, Optional, cast
from unittest.mock import MagicMock

import pytest
from couchbase.cluster import Cluster
from couchbase.exceptions import AmbiguousTimeoutException
from langchain_core.messages import AIMessage, HumanMessage, message_to_dict

from langchain_couchbase.chat_message_histories import CouchbaseChatMessageHistory

BUCKET = "bucket"
SCOPE = "scope"
COLLECTION = "collection"


def _make_history(ttl: Optional[timedelta] = None) -> CouchbaseChatMessageHistory:
    cluster = MagicMock(spec=Cluster)
    collection_spec = SimpleNamespace(name=COLLECTION)
    scope_spec = SimpleNamespace(name=SCOPE, collections=[collection_spec])
    bucket = cluster.bucket.return_value
    bucket.collections.return_value.get_all_scopes.return_value = [scope_spec]
    return CouchbaseChatMessageHistory(
        cluster=cluster,
        bucket_name=BUCKET,
        scope_name=SCOPE,
        collection_name=COLLECTION,
        session_id="session",
        create_index=False,
        ttl=ttl,
    )


def _mock(handle: object) -> MagicMock:
    """Return an SDK handle of a mocked history as the MagicMock it is.

    The history's handles are typed as the SDK classes, which mypy checks
    since the SDK ships type information (4.7+).
    """
    return cast(MagicMock, handle)


def _multi_result(failed_keys: Iterable[str] = ()) -> SimpleNamespace:
    """Stand in for the MultiMutationResult that insert_multi returns.

    The SDK default for multi operations is return_exceptions=True, so failed
    keys are returned in the result instead of being raised. The history reads
    only ``all_ok`` and ``exceptions``, so that is all this provides. It is not
    built through MultiMutationResult itself: that constructor takes the SDK's
    internal raw result, whose failure entries are core exceptions before
    SDK 4.6 and Python exceptions from 4.6 on.
    """
    exceptions = {key: AmbiguousTimeoutException("timed out") for key in failed_keys}
    return SimpleNamespace(all_ok=not exceptions, exceptions=exceptions)


@pytest.mark.parametrize("ttl", [None, timedelta(minutes=5)])
def test_add_messages_raises_on_failed_write(ttl: Optional[timedelta]) -> None:
    history = _make_history(ttl=ttl)
    collection = _mock(history._collection)
    collection.insert_multi.side_effect = lambda batch, **kwargs: _multi_result(
        batch.keys()
    )

    with pytest.raises(ValueError, match="Failed to add messages") as exc_info:
        history.add_messages([HumanMessage(content="hi"), AIMessage(content="hey")])

    assert isinstance(exc_info.value.__cause__, AmbiguousTimeoutException)
    collection.insert_multi.assert_called_once()


def test_add_messages_succeeds_when_all_ok() -> None:
    history = _make_history()
    _mock(history._collection).insert_multi.side_effect = lambda batch, **kwargs: (
        _multi_result()
    )

    history.add_messages([HumanMessage(content="hi")])

    _mock(history._collection).insert_multi.assert_called_once()


def test_add_messages_raises_when_sdk_raises() -> None:
    history = _make_history()
    _mock(history._collection).insert_multi.side_effect = AmbiguousTimeoutException(
        "boom"
    )

    with pytest.raises(AmbiguousTimeoutException):
        history.add_messages([HumanMessage(content="hi")])


def test_add_messages_stops_after_failed_batch() -> None:
    history = _make_history()
    _mock(history._collection).insert_multi.side_effect = lambda batch, **kwargs: (
        _multi_result(batch.keys())
    )

    with pytest.raises(ValueError):
        history.add_messages([HumanMessage(content=str(i)) for i in range(150)])

    _mock(history._collection).insert_multi.assert_called_once()


def test_add_message_raises_on_failed_write() -> None:
    history = _make_history()
    _mock(history._collection).insert.side_effect = AmbiguousTimeoutException("boom")

    with pytest.raises(AmbiguousTimeoutException):
        history.add_message(HumanMessage(content="hi"))


def test_add_message_succeeds() -> None:
    history = _make_history()

    history.add_message(HumanMessage(content="hi"))

    _mock(history._collection).insert.assert_called_once()


def test_messages_raises_on_failed_read() -> None:
    history = _make_history()
    _mock(history._scope).query.side_effect = AmbiguousTimeoutException("boom")

    with pytest.raises(AmbiguousTimeoutException):
        history.messages


def test_messages_raises_when_iterating_result_fails() -> None:
    history = _make_history()
    query_result = MagicMock()
    query_result.__iter__.side_effect = AmbiguousTimeoutException("boom")
    _mock(history._scope).query.return_value = query_result

    with pytest.raises(AmbiguousTimeoutException):
        history.messages


def test_messages_returns_rows() -> None:
    history = _make_history()
    stored = HumanMessage(content="hi")
    _mock(history._scope).query.return_value = iter(
        [{"message": message_to_dict(stored)}]
    )

    assert history.messages == [stored]


def test_messages_returns_empty_for_new_conversation() -> None:
    history = _make_history()
    _mock(history._scope).query.return_value = iter([])

    assert history.messages == []


def test_clear_raises_on_failed_delete() -> None:
    history = _make_history()
    _mock(
        history._scope
    ).query.return_value.execute.side_effect = AmbiguousTimeoutException("boom")

    with pytest.raises(AmbiguousTimeoutException):
        history.clear()


def test_clear_succeeds() -> None:
    history = _make_history()

    history.clear()

    _mock(history._scope).query.return_value.execute.assert_called_once()
