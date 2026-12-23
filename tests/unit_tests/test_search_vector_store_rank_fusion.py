"""Unit tests for rank fusion in the Search vector store."""

import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
from couchbase.cluster import Cluster
from langchain_core.embeddings import Embeddings

from langchain_couchbase.vectorstores import CouchbaseSearchVectorStore, RankFusion

BUCKET = "bucket"
SCOPE = "scope"
COLLECTION = "collection"
INDEX = "index"
TEXT_QUERY = {"match": "salad", "field": "text"}


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0]


def _store() -> Tuple[CouchbaseSearchVectorStore, MagicMock]:
    cluster = MagicMock(spec=Cluster)
    bucket = cluster.bucket.return_value
    bucket.collections.return_value.get_all_scopes.return_value = [
        SimpleNamespace(name=SCOPE, collections=[SimpleNamespace(name=COLLECTION)])
    ]
    scope = bucket.scope.return_value
    scope.search_indexes.return_value.get_all_indexes.return_value = [
        SimpleNamespace(name=INDEX)
    ]
    row = SimpleNamespace(id="1", fields={"text": "salad"}, score=0.0323)
    scope.search.return_value.rows.side_effect = lambda: iter([row])
    store = CouchbaseSearchVectorStore(
        cluster=cluster,
        bucket_name=BUCKET,
        scope_name=SCOPE,
        collection_name=COLLECTION,
        embedding=FixedEmbeddings(),
        index_name=INDEX,
    )
    return store, scope


def _sent(scope: MagicMock) -> Tuple[int, Dict[str, Any], int]:
    """Return the vector candidate count, raw options and limit of the last search."""
    _, request, options = scope.search.call_args.args
    (vector_query,) = request.vector_search.queries
    return vector_query.num_candidates, options["raw"], options["limit"]


def test_without_rank_fusion_request_is_unchanged() -> None:
    store, scope = _store()
    search_options = {"query": dict(TEXT_QUERY)}
    store.similarity_search("salad", k=3, search_options=search_options, fetch_k=10)
    assert _sent(scope) == (3, {"query": TEXT_QUERY}, 3)


@pytest.mark.parametrize("rank_fusion", [RankFusion.RRF, "rrf"])
def test_rrf_sets_score_and_window(rank_fusion: Any) -> None:
    store, scope = _store()
    results = store.similarity_search_with_score(
        "salad",
        k=3,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion=rank_fusion,
    )
    assert _sent(scope) == (
        3,
        {"query": TEXT_QUERY, "score": "rrf", "params": {"score_window_size": 3}},
        3,
    )
    assert results[0][0].page_content == "salad"
    assert results[0][1] == 0.0323


def test_rrf_rank_constant_and_fetch_k() -> None:
    store, scope = _store()
    store.similarity_search_by_vector(
        [1.0, 0.0],
        k=3,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rrf",
        rank_constant=20,
        fetch_k=50,
    )
    num_candidates, raw, limit = _sent(scope)
    assert num_candidates == 50
    assert limit == 3
    assert raw["params"] == {"score_window_size": 50, "score_rank_constant": 20}


def test_rsf_sets_score() -> None:
    store, scope = _store()
    store.similarity_search(
        "salad",
        k=3,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion=RankFusion.RSF,
        fetch_k=10,
    )
    num_candidates, raw, _ = _sent(scope)
    assert num_candidates == 10
    assert raw["score"] == "rsf"
    assert raw["params"] == {"score_window_size": 10}


def test_fetch_k_below_k_uses_k() -> None:
    store, scope = _store()
    store.similarity_search(
        "salad",
        k=5,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rrf",
        fetch_k=2,
    )
    num_candidates, raw, _ = _sent(scope)
    assert num_candidates == 5
    assert raw["params"]["score_window_size"] == 5


def test_search_options_are_not_modified() -> None:
    store, _ = _store()
    search_options = {"query": dict(TEXT_QUERY)}
    store.similarity_search(
        "salad", k=3, search_options=search_options, rank_fusion="rrf"
    )
    assert search_options == {"query": TEXT_QUERY}


@pytest.mark.parametrize("search_options", [None, {}, {"query": {}}, {"size": 3}])
def test_missing_text_query_warns_and_runs_vector_search(
    search_options: Any,
) -> None:
    store, scope = _store()
    with pytest.warns(UserWarning, match="needs a text query"):
        store.similarity_search(
            "salad",
            k=3,
            search_options=search_options,
            rank_fusion="rrf",
            fetch_k=20,
        )
    num_candidates, raw, _ = _sent(scope)
    assert num_candidates == 3
    assert "score" not in raw and "params" not in raw


def test_no_warning_without_rank_fusion() -> None:
    store, _ = _store()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store.similarity_search("salad", k=3)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"rank_fusion": "linear"}, "Unknown rank_fusion"),
        ({"rank_fusion": "rsf", "rank_constant": 60}, "requires rank_fusion='rrf'"),
        ({"rank_constant": 60}, "requires rank_fusion='rrf'"),
        ({"rank_fusion": "rrf", "rank_constant": 0}, "positive integer"),
        ({"rank_fusion": "rrf", "rank_constant": True}, "positive integer"),
        ({"rank_fusion": "rrf", "fetch_k": 0}, "positive integer"),
        ({"rank_fusion": "rrf", "fetch_k": 2.5}, "positive integer"),
    ],
)
def test_invalid_arguments_raise(kwargs: Dict[str, Any], message: str) -> None:
    store, scope = _store()
    with pytest.raises(ValueError, match=message):
        store.similarity_search(
            "salad", k=3, search_options={"query": dict(TEXT_QUERY)}, **kwargs
        )
    scope.search.assert_not_called()


@pytest.mark.parametrize("key", ["score", "params"])
def test_conflicting_search_options_raise(key: str) -> None:
    store, scope = _store()
    with pytest.raises(ValueError, match=f"'{key}'"):
        store.similarity_search(
            "salad",
            k=3,
            search_options={"query": dict(TEXT_QUERY), key: "x"},
            rank_fusion="rrf",
        )
    scope.search.assert_not_called()


def test_score_in_search_options_without_rank_fusion_is_sent() -> None:
    store, scope = _store()
    search_options = {"query": dict(TEXT_QUERY), "score": "none"}
    store.similarity_search("salad", k=3, search_options=search_options)
    assert _sent(scope)[1] == search_options


async def test_async_search_passes_rank_fusion() -> None:
    store, scope = _store()
    await store.asimilarity_search(
        "salad",
        k=3,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rsf",
    )
    assert _sent(scope)[1]["score"] == "rsf"
