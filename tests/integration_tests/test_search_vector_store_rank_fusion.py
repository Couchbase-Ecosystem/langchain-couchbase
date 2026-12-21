"""Integration tests for rank fusion in the Search vector store.

Rank fusion needs Couchbase Server 8.5 or later; the tests skip on older servers.
"""

import time
from typing import Any, List

import pytest
from langchain_core.embeddings import Embeddings

from langchain_couchbase import CouchbaseSearchVectorStore
from langchain_couchbase._server_version import get_server_version
from langchain_couchbase.vectorstores import RankFusion
from tests.integration_tests.test_search_vector_store import (
    BUCKET_NAME,
    COLLECTION_NAME,
    INDEX_NAME,
    SCOPE_NAME,
    SLEEP_DURATION,
    delete_documents,
    ensure_vector_search_index,
    get_cluster,
    set_all_env_vars,
)

DIMENSIONS = 10  # matches the test Search index
# Distance from the query vector sets the vector ranks:
# soup 1st, cheese 2nd, salad 3rd, bread 4th.
DISTANCES = {"soup": 0.1, "cheese": 0.2, "salad": 0.3, "bread": 0.4}
# The test index uses the keyword analyzer on `text`, so this matches only "salad".
TEXT_QUERY = {"match": "salad", "field": "text"}


class RankedEmbeddings(Embeddings):
    """Places each document at a fixed distance from the query vector."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[DISTANCES[text]] + [0.0] * (DIMENSIONS - 1) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.0] * DIMENSIONS


def _rrf(*ranks: int, rank_constant: int = 60) -> float:
    return sum(1 / (rank_constant + rank) for rank in ranks)


@pytest.fixture(scope="module")
def vector_store() -> Any:
    if not set_all_env_vars():
        pytest.skip("Missing Couchbase environment variables")
    cluster = get_cluster()
    version = get_server_version(cluster.bucket(BUCKET_NAME).scope(SCOPE_NAME))
    if version is None or version < (8, 5):
        pytest.skip("Rank fusion requires Couchbase Server 8.5 or later")
    ensure_vector_search_index(cluster)
    delete_documents(cluster, BUCKET_NAME, SCOPE_NAME, COLLECTION_NAME)
    store = CouchbaseSearchVectorStore.from_texts(
        list(DISTANCES),
        RankedEmbeddings(),
        ids=list(DISTANCES),
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
        index_name=INDEX_NAME,
    )
    time.sleep(SLEEP_DURATION * 3)
    return store


def _ranked(results: Any) -> List[str]:
    return [doc.page_content for doc, _ in results]


def test_vector_search_order(vector_store: Any) -> None:
    results = vector_store.similarity_search_with_score("salad", k=4)
    assert _ranked(results) == ["soup", "cheese", "salad", "bread"]


def test_rrf_fuses_text_and_vector_ranks(vector_store: Any) -> None:
    results = vector_store.similarity_search_with_score(
        "salad",
        k=4,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion=RankFusion.RRF,
    )
    assert _ranked(results) == ["salad", "soup", "cheese", "bread"]
    scores = dict((doc.page_content, score) for doc, score in results)
    # salad: 1st in the text list, 3rd in the vector list.
    assert scores["salad"] == pytest.approx(_rrf(1, 3))
    assert scores["soup"] == pytest.approx(_rrf(1))


def test_rrf_rank_constant(vector_store: Any) -> None:
    results = vector_store.similarity_search_with_score(
        "salad",
        k=4,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rrf",
        rank_constant=1,
    )
    assert results[0][0].page_content == "salad"
    assert results[0][1] == pytest.approx(_rrf(1, 3, rank_constant=1))


def test_boost_weights_the_text_results(vector_store: Any) -> None:
    results = vector_store.similarity_search_with_score(
        "salad",
        k=4,
        search_options={"query": {**TEXT_QUERY, "boost": 2}},
        rank_fusion="rrf",
    )
    assert results[0][0].page_content == "salad"
    assert results[0][1] == pytest.approx(2 / 61 + 1 / 63)


def test_fetch_k_limits_the_fusion_window(vector_store: Any) -> None:
    # A window of 2 keeps only soup and cheese from the vector list, so salad
    # gets nothing from it.
    results = vector_store.similarity_search_with_score(
        "salad",
        k=2,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rrf",
    )
    scores = dict((doc.page_content, score) for doc, score in results)
    assert scores["salad"] == pytest.approx(_rrf(1))

    # fetch_k=4 widens the window so salad's 3rd place in the vector list counts.
    results = vector_store.similarity_search_with_score(
        "salad",
        k=2,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion="rrf",
        fetch_k=4,
    )
    scores = dict((doc.page_content, score) for doc, score in results)
    assert scores["salad"] == pytest.approx(_rrf(1, 3))


def test_rsf_returns_fused_results(vector_store: Any) -> None:
    results = vector_store.similarity_search_with_score(
        "salad",
        k=4,
        search_options={"query": dict(TEXT_QUERY)},
        rank_fusion=RankFusion.RSF,
    )
    assert results[0][0].page_content == "salad"
    assert set(_ranked(results)) == set(DISTANCES)


def test_without_text_query_runs_vector_search(vector_store: Any) -> None:
    with pytest.warns(UserWarning, match="needs a text query"):
        results = vector_store.similarity_search_with_score(
            "salad", k=4, rank_fusion="rrf"
        )
    assert _ranked(results) == ["soup", "cheese", "salad", "bread"]
