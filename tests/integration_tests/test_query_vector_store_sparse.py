"""Integration tests for sparse and hybrid retrieval in the Query vector store.

These need Couchbase Server 8.5 or later and skip on older servers.
"""

import time
import warnings
from typing import Any, Dict, Iterator, List

import pytest

from langchain_couchbase import CouchbaseQueryVectorStore
from langchain_couchbase._server_version import get_server_version
from langchain_couchbase.vectorstores import (
    DistanceStrategy,
    IndexType,
    RetrievalMode,
)
from tests.integration_tests.test_query_vector_store import (
    BUCKET_NAME,
    COLLECTION_NAME,
    SCOPE_NAME,
    SLEEP_DURATION,
    delete_documents,
    delete_index,
    fetch_documents_by_ids,
    get_cluster,
    get_index,
    set_all_env_vars,
)
from tests.utils import ConsistentFakeEmbeddings, KeywordSparseEmbeddings

# Index names used only by these tests, so they never clash with the dense tests
# that share the collection.
SPARSE_HYPERSCALE_INDEX = "langchain_test_sparse_hyperscale_index"
SPARSE_COMPOSITE_INDEX = "langchain_test_sparse_composite_index"
DENSE_HYPERSCALE_INDEX = "langchain_test_hybrid_dense_hyperscale_index"
UNTRAINABLE_INDEX = "langchain_test_untrainable_index"
TEST_INDEXES = [
    SPARSE_HYPERSCALE_INDEX,
    SPARSE_COMPOSITE_INDEX,
    DENSE_HYPERSCALE_INDEX,
    UNTRAINABLE_INDEX,
]

# A collection that the train_list_wait test creates empty and drops afterwards.
EMPTY_COLLECTION_NAME = "langchain_test_empty_vector_docs"
INDEX_ONLINE_TIMEOUT = 120

TEXTS = [
    "tomato is a vibrant red",
    "crimson is a deep red",
    "coral blends pink and orange",
]
METADATAS = [{"lang": "en"}, {"lang": "en"}, {"lang": "fr"}]
IDS = ["tomato", "crimson", "coral"]


def _keyspace(collection_name: str) -> str:
    return f"`{BUCKET_NAME}`.`{SCOPE_NAME}`.`{collection_name}`"


def _wait_until_online(
    cluster: Any, collection_name: str, index_names: List[str]
) -> None:
    """Wait until every named index on the collection is online."""
    deadline = time.time() + INDEX_ONLINE_TIMEOUT
    states: Dict[str, str] = {}
    while time.time() < deadline:
        rows = cluster.query(
            "SELECT RAW [name, state] FROM system:indexes "
            "WHERE bucket_id = $bucket AND scope_id = $scope "
            "AND keyspace_id = $collection",
            bucket=BUCKET_NAME,
            scope=SCOPE_NAME,
            collection=collection_name,
        ).rows()
        states = {name: state for name, state in rows}
        if all(states.get(name) == "online" for name in index_names):
            return
        time.sleep(2)
    raise AssertionError(f"Indexes not online after {INDEX_ONLINE_TIMEOUT}s: {states}")


def _drop_test_indexes(cluster: Any) -> None:
    for index_name in TEST_INDEXES:
        if get_index(cluster, index_name) is not None:
            delete_index(cluster, BUCKET_NAME, SCOPE_NAME, COLLECTION_NAME, index_name)


@pytest.mark.skipif(
    not set_all_env_vars(), reason="Missing Couchbase environment variables"
)
class TestCouchbaseQueryVectorStoreSparse:
    @pytest.fixture(autouse=True)
    def cluster(self) -> Iterator[Any]:
        cluster = get_cluster()
        scope = cluster.bucket(BUCKET_NAME).scope(SCOPE_NAME)
        version = get_server_version(scope)
        if version is None or version < (8, 5):
            pytest.skip(
                "Sparse and hybrid retrieval need Couchbase Server 8.5 or later, "
                f"found {version}"
            )
        delete_documents(cluster, BUCKET_NAME, SCOPE_NAME, COLLECTION_NAME)
        _drop_test_indexes(cluster)
        yield cluster
        _drop_test_indexes(cluster)

    def _store(self, cluster: Any, mode: RetrievalMode) -> CouchbaseQueryVectorStore:
        return CouchbaseQueryVectorStore(
            cluster=cluster,
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            embedding=(
                None if mode == RetrievalMode.SPARSE else ConsistentFakeEmbeddings()
            ),
            distance_metric=DistanceStrategy.EUCLIDEAN,
            retrieval_mode=mode,
            sparse_embedding=KeywordSparseEmbeddings(),
        )

    def _seed(self, store: CouchbaseQueryVectorStore) -> None:
        store.add_texts(TEXTS, metadatas=METADATAS, ids=IDS)
        time.sleep(SLEEP_DURATION)

    def test_sparse_vectors_are_stored_as_index_value_pairs(self, cluster: Any) -> None:
        store = self._store(cluster, RetrievalMode.SPARSE)
        self._seed(store)

        stored = fetch_documents_by_ids(
            cluster, BUCKET_NAME, SCOPE_NAME, COLLECTION_NAME, IDS
        )
        expected = KeywordSparseEmbeddings().embed_query(TEXTS[0])
        assert stored["tomato"]["sparse_embedding"] == [
            expected.indices,
            expected.values,
        ]
        assert "embedding" not in stored["tomato"]

    def test_sparse_search_with_default_hyperscale_index(self, cluster: Any) -> None:
        store = self._store(cluster, RetrievalMode.SPARSE)
        self._seed(store)

        store.create_sparse_index(
            IndexType.HYPERSCALE, index_name=SPARSE_HYPERSCALE_INDEX
        )
        time.sleep(SLEEP_DURATION)

        index = get_index(cluster, SPARSE_HYPERSCALE_INDEX)
        assert index is not None
        assert index["with"]["description"] == "IVF"
        assert index["index_key"] == ["`sparse_embedding` SPARSE VECTOR"]

        results = store.similarity_search_with_score("tomato", k=2)
        assert results
        assert results[0][0].id == "tomato"
        assert results[0][0].page_content == TEXTS[0]
        assert results[0][0].metadata == {"lang": "en"}
        distances = [score for _, score in results]
        assert distances == sorted(distances)

    def test_sparse_composite_index(self, cluster: Any) -> None:
        store = self._store(cluster, RetrievalMode.SPARSE)
        self._seed(store)

        store.create_sparse_index(
            IndexType.COMPOSITE,
            index_name=SPARSE_COMPOSITE_INDEX,
            fields=["metadata.lang"],
        )
        time.sleep(SLEEP_DURATION)

        index = get_index(cluster, SPARSE_COMPOSITE_INDEX)
        assert index is not None
        assert any("SPARSE VECTOR" in key for key in index["index_key"])

        results = store.similarity_search("red", k=3, where_str="metadata.lang = 'en'")
        assert {doc.id for doc in results} == {"tomato", "crimson"}

    def _hybrid_store(self, cluster: Any) -> CouchbaseQueryVectorStore:
        store = self._store(cluster, RetrievalMode.HYBRID)
        self._seed(store)
        store.create_index(
            IndexType.HYPERSCALE,
            index_description="IVF1,SQ8",
            index_name=DENSE_HYPERSCALE_INDEX,
        )
        store.create_sparse_index(
            IndexType.HYPERSCALE, index_name=SPARSE_HYPERSCALE_INDEX
        )
        time.sleep(SLEEP_DURATION)
        return store

    def test_hybrid_search(self, cluster: Any) -> None:
        store = self._hybrid_store(cluster)

        stored = fetch_documents_by_ids(
            cluster, BUCKET_NAME, SCOPE_NAME, COLLECTION_NAME, ["tomato"]
        )
        assert "embedding" in stored["tomato"]
        assert "sparse_embedding" in stored["tomato"]

        results = store.similarity_search_with_score(
            "tomato", k=3, fetch_k=10, sparse_weight=2
        )
        assert len(results) == 3
        assert results[0][0].id == "tomato"
        assert results[0][0].page_content == TEXTS[0]
        scores: List[float] = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_hybrid_search_with_filter(self, cluster: Any) -> None:
        store = self._hybrid_store(cluster)

        results = store.similarity_search(
            "coral", k=3, where_str="metadata.lang = 'en'"
        )
        assert results
        assert all(doc.metadata["lang"] == "en" for doc in results)

    def test_search_by_vector_is_dense_in_hybrid_mode(self, cluster: Any) -> None:
        store = self._hybrid_store(cluster)

        vector = ConsistentFakeEmbeddings().embed_query(TEXTS[1])
        results = store.similarity_search_by_vector(vector, k=1)
        assert len(results) == 1

    def test_index_without_data_builds_in_background(self, cluster: Any) -> None:
        keyspace = _keyspace(EMPTY_COLLECTION_NAME)
        cluster.query(f"CREATE COLLECTION {keyspace} IF NOT EXISTS").execute()
        try:
            time.sleep(SLEEP_DURATION)
            store = CouchbaseQueryVectorStore(
                cluster=cluster,
                bucket_name=BUCKET_NAME,
                scope_name=SCOPE_NAME,
                collection_name=EMPTY_COLLECTION_NAME,
                embedding=ConsistentFakeEmbeddings(),
                distance_metric=DistanceStrategy.EUCLIDEAN,
                retrieval_mode=RetrievalMode.HYBRID,
                sparse_embedding=KeywordSparseEmbeddings(),
            )

            with pytest.warns(UserWarning, match="built in the background"):
                store.create_index(
                    IndexType.HYPERSCALE,
                    index_description="IVF,SQ8",
                    index_name=DENSE_HYPERSCALE_INDEX,
                    train_list_wait=True,
                )
            with pytest.warns(UserWarning, match="built in the background"):
                store.create_sparse_index(
                    IndexType.HYPERSCALE,
                    index_name=SPARSE_HYPERSCALE_INDEX,
                    train_list_wait=True,
                )

            store.add_texts(TEXTS, metadatas=METADATAS, ids=IDS)
            _wait_until_online(
                cluster,
                EMPTY_COLLECTION_NAME,
                [DENSE_HYPERSCALE_INDEX, SPARSE_HYPERSCALE_INDEX],
            )

            results = store.similarity_search("tomato", k=3)
            assert results[0].id == "tomato"
        finally:
            cluster.query(f"DROP COLLECTION {keyspace} IF EXISTS").execute()

    def test_index_on_documents_without_vectors_fails(self, cluster: Any) -> None:
        # The documents have sparse vectors only, so a dense index has nothing to
        # train on. The collection is not empty, so train_list_wait cannot help.
        self._seed(self._store(cluster, RetrievalMode.SPARSE))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # unused sparse_embedding in DENSE mode
            dense_store = self._store(cluster, RetrievalMode.DENSE)
            with pytest.raises(ValueError, match="too few documents have a vector"):
                dense_store.create_index(
                    IndexType.HYPERSCALE,
                    index_description="IVF,SQ8",
                    index_name=UNTRAINABLE_INDEX,
                    train_list_wait=True,
                )
