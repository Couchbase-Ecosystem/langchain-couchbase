"""Unit tests for sparse and hybrid retrieval in the Query vector store."""

import asyncio
import json
import re
import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from couchbase.cluster import Cluster
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from langchain_couchbase import SparseEmbeddings, SparseVector
from langchain_couchbase.vectorstores import (
    CouchbaseQueryVectorStore,
    CouchbaseSearchVectorStore,
    DistanceStrategy,
    IndexType,
    RetrievalMode,
)

BUCKET = "bucket"
SCOPE = "scope"
COLLECTION = "collection"
DENSE_QUERY_VECTOR = [0.5, 0.25]


class FixedDenseEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[float(i), 1.0] for i in range(len(texts))]

    def embed_query(self, text: str) -> List[float]:
        return list(DENSE_QUERY_VECTOR)


class FixedSparseEmbeddings(SparseEmbeddings):
    def embed_documents(self, texts: List[str]) -> List[SparseVector]:
        return [
            SparseVector(indices=[i, 100], values=[1.0, 0.5]) for i in range(len(texts))
        ]

    def embed_query(self, text: str) -> SparseVector:
        return SparseVector(indices=[3, 7], values=[0.75, 0.25])


class FakeCluster:
    """A mocked cluster whose scope records every SQL++ statement it receives."""

    def __init__(self, server_version: Optional[str] = "8.5.0-1234") -> None:
        self.server_version = server_version
        self.queries: List[str] = []
        self.rows: List[Dict[str, Any]] = []
        self.cluster = MagicMock(spec=Cluster)
        bucket = self.cluster.bucket.return_value
        bucket.collections.return_value.get_all_scopes.return_value = [
            SimpleNamespace(name=SCOPE, collections=[SimpleNamespace(name=COLLECTION)])
        ]
        self.scope = bucket.scope.return_value
        self.scope.query.side_effect = self._query
        self.collection = self.scope.collection.return_value
        self.collection.upsert_multi.return_value.all_ok = True
        self.create_index_error: Optional[str] = None

    def _query(self, statement: str) -> Any:
        self.queries.append(statement)
        if (
            self.create_index_error
            and statement.startswith("CREATE")
            and "PRIMARY" not in statement
        ):
            raise Exception(self.create_index_error)
        result = MagicMock()
        if "ds_version()" in statement:
            if self.server_version is None:
                raise Exception("not allowed")
            result.rows.return_value = iter([self.server_version])
        else:
            result.rows.return_value = iter([dict(row) for row in self.rows])
        return result

    def search_queries(self) -> List[str]:
        return [
            q
            for q in self.queries
            if "ds_version()" not in q and "CREATE PRIMARY INDEX" not in q
        ]


def _store(
    fake: FakeCluster,
    mode: RetrievalMode,
    *,
    embedding: Optional[Embeddings] = None,
    sparse_embedding: Optional[SparseEmbeddings] = None,
    **kwargs: Any,
) -> CouchbaseQueryVectorStore:
    if embedding is None and mode != RetrievalMode.SPARSE:
        embedding = FixedDenseEmbeddings()
    if sparse_embedding is None and mode != RetrievalMode.DENSE:
        sparse_embedding = FixedSparseEmbeddings()
    return CouchbaseQueryVectorStore(
        cluster=fake.cluster,
        bucket_name=BUCKET,
        scope_name=SCOPE,
        collection_name=COLLECTION,
        embedding=embedding,
        distance_metric=DistanceStrategy.COSINE,
        retrieval_mode=mode,
        sparse_embedding=sparse_embedding,
        **kwargs,
    )


# SparseVector and SparseEmbeddings


def test_sparse_vector_rejects_length_mismatch() -> None:
    with pytest.raises(ValidationError, match="same length"):
        SparseVector(indices=[1, 2], values=[0.5])


def test_sparse_vector_rejects_duplicate_indices() -> None:
    with pytest.raises(ValidationError, match="unique"):
        SparseVector(indices=[1, 1], values=[0.5, 0.5])


def test_sparse_vector_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SparseVector(indices=[1], values=[0.5], weight=1)  # type: ignore[call-arg]


def test_sparse_embeddings_async_defaults_to_sync() -> None:
    model = FixedSparseEmbeddings()
    assert asyncio.run(model.aembed_query("q")) == model.embed_query("q")
    assert asyncio.run(model.aembed_documents(["a", "b"])) == model.embed_documents(
        ["a", "b"]
    )


# Construction


@pytest.mark.parametrize(
    "mode, embedding, sparse_embedding, message",
    [
        (RetrievalMode.DENSE, None, None, "'embedding' cannot be None"),
        (
            RetrievalMode.SPARSE,
            FixedDenseEmbeddings(),
            None,
            "'sparse_embedding' cannot be None",
        ),
        (RetrievalMode.HYBRID, FixedDenseEmbeddings(), None, "Both"),
        (RetrievalMode.HYBRID, None, FixedSparseEmbeddings(), "Both"),
    ],
)
def test_missing_embeddings_for_mode(
    mode: RetrievalMode,
    embedding: Optional[Embeddings],
    sparse_embedding: Optional[SparseEmbeddings],
    message: str,
) -> None:
    fake = FakeCluster()
    with pytest.raises(ValueError, match=message):
        CouchbaseQueryVectorStore(
            cluster=fake.cluster,
            bucket_name=BUCKET,
            scope_name=SCOPE,
            collection_name=COLLECTION,
            embedding=embedding,
            distance_metric=DistanceStrategy.COSINE,
            retrieval_mode=mode,
            sparse_embedding=sparse_embedding,
        )


def test_dense_mode_warns_about_unused_sparse_embedding() -> None:
    with pytest.warns(UserWarning, match="'sparse_embedding' is ignored"):
        _store(
            FakeCluster(),
            RetrievalMode.DENSE,
            sparse_embedding=FixedSparseEmbeddings(),
        )


def test_sparse_mode_warns_about_unused_dense_embedding() -> None:
    with pytest.warns(UserWarning, match="'embedding' is ignored"):
        _store(FakeCluster(), RetrievalMode.SPARSE, embedding=FixedDenseEmbeddings())


def test_retrieval_mode_accepts_string() -> None:
    store = _store(FakeCluster(), "hybrid")  # type: ignore[arg-type]
    assert store.retrieval_mode is RetrievalMode.HYBRID


def test_dense_mode_does_not_check_server_version() -> None:
    fake = FakeCluster(server_version="8.0.0-1")
    _store(fake, RetrievalMode.DENSE)
    assert not any("ds_version()" in q for q in fake.queries)


@pytest.mark.parametrize("mode", [RetrievalMode.SPARSE, RetrievalMode.HYBRID])
def test_old_server_is_rejected(mode: RetrievalMode) -> None:
    fake = FakeCluster(server_version="8.0.3-1")
    with pytest.raises(ValueError, match="requires Couchbase Server 8.5 or later"):
        _store(fake, mode)
    # The check runs before anything else is sent to the server.
    assert not any("CREATE PRIMARY INDEX" in q for q in fake.queries)


@pytest.mark.parametrize("version", ["8.5.0-1234", "8.6.0", "9.0.0"])
def test_supported_server_is_accepted(version: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _store(FakeCluster(server_version=version), RetrievalMode.HYBRID)


def test_unreadable_server_version_warns() -> None:
    with pytest.warns(UserWarning, match="Could not read the Couchbase Server"):
        _store(FakeCluster(server_version=None), RetrievalMode.SPARSE)


def test_server_version_check_can_be_disabled() -> None:
    fake = FakeCluster(server_version="7.6.0")
    _store(fake, RetrievalMode.HYBRID, validate_server_version=False)
    assert not any("ds_version()" in q for q in fake.queries)


def test_search_store_still_requires_embedding() -> None:
    with pytest.raises(ValueError, match="Embeddings instance must be provided"):
        CouchbaseSearchVectorStore(
            cluster=FakeCluster().cluster,
            bucket_name=BUCKET,
            scope_name=SCOPE,
            collection_name=COLLECTION,
            embedding=None,  # type: ignore[arg-type]
            index_name="index",
        )


# Writes


def _written_docs(fake: FakeCluster) -> Dict[str, Dict[str, Any]]:
    return fake.collection.upsert_multi.call_args.args[0]


def test_dense_mode_writes_dense_vectors_only() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.DENSE).add_texts(["a", "b"], ids=["1", "2"])
    assert _written_docs(fake) == {
        "1": {"text": "a", "metadata": {}, "embedding": [0.0, 1.0]},
        "2": {"text": "b", "metadata": {}, "embedding": [1.0, 1.0]},
    }


def test_sparse_mode_writes_sparse_vectors_only() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.SPARSE).add_texts(["a"], ids=["1"])
    assert _written_docs(fake) == {
        "1": {"text": "a", "metadata": {}, "sparse_embedding": [[0, 100], [1.0, 0.5]]}
    }


def test_hybrid_mode_writes_both_vectors() -> None:
    fake = FakeCluster()
    store = _store(fake, RetrievalMode.HYBRID, sparse_embedding_key="sv")
    store.add_texts(["a"], ids=["1"], metadatas=[{"k": "v"}])
    assert _written_docs(fake) == {
        "1": {
            "text": "a",
            "metadata": {"k": "v"},
            "embedding": [0.0, 1.0],
            "sv": [[0, 100], [1.0, 0.5]],
        }
    }


def test_mismatched_vector_count_is_rejected() -> None:
    class ShortSparse(FixedSparseEmbeddings):
        def embed_documents(self, texts: List[str]) -> List[SparseVector]:
            return super().embed_documents(texts)[:-1]

    fake = FakeCluster()
    store = _store(fake, RetrievalMode.HYBRID, sparse_embedding=ShortSparse())
    with pytest.raises(ValueError, match="Expected 2 vectors for 'sparse_embedding'"):
        store.add_texts(["a", "b"])
    fake.collection.upsert_multi.assert_not_called()


# Searches


def test_dense_query_is_unchanged() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.DENSE).similarity_search("q", k=3, where_str="x = 1")
    assert fake.search_queries() == [
        "SELECT META().id, `text`, `metadata`, "
        "ANN_DISTANCE(`embedding`, [0.5, 0.25], 'cosine') as distance "
        "FROM collection WHERE x = 1 ORDER BY distance LIMIT 3"
    ]


def test_sparse_query() -> None:
    fake = FakeCluster()
    fake.rows = [{"id": "1", "text": "a", "metadata": {"k": "v"}, "distance": -0.5}]
    results = _store(fake, RetrievalMode.SPARSE).similarity_search_with_score("q", k=2)

    assert fake.search_queries() == [
        "SELECT META().id, `text`, `metadata`, "
        "SPARSE_VECTOR_DISTANCE(`sparse_embedding`, [[3, 7], [0.75, 0.25]]) "
        "as distance FROM collection ORDER BY distance LIMIT 2"
    ]
    [(doc, score)] = results
    assert (doc.id, doc.page_content, doc.metadata, score) == (
        "1",
        "a",
        {"k": "v"},
        -0.5,
    )


def _hybrid_query(fake: FakeCluster) -> str:
    [query] = fake.search_queries()
    return query


def test_hybrid_query() -> None:
    fake = FakeCluster()
    fake.rows = [
        {"id": "2", "text": "b", "metadata": {}, "score": 0.03},
        {"id": "1", "text": "a", "metadata": {}, "score": 0.016},
    ]
    store = _store(fake, RetrievalMode.HYBRID)
    results = store.similarity_search_with_score(
        "q", k=2, where_str="metadata.lang = 'en'", dense_weight=1, sparse_weight=2
    )

    query = _hybrid_query(fake)
    assert query == (
        "WITH dense_results AS (SELECT META().id FROM collection "
        "WHERE metadata.lang = 'en' "
        "ORDER BY ANN_DISTANCE(`embedding`, [0.5, 0.25], 'cosine') LIMIT 2), "
        "sparse_results AS (SELECT META().id FROM collection "
        "WHERE metadata.lang = 'en' "
        "ORDER BY SPARSE_VECTOR_DISTANCE(`sparse_embedding`, [[3, 7], [0.75, 0.25]]) "
        "LIMIT 2), "
        "fused_results AS (SELECT RAW RECIPROCAL_FUSION("
        '{"score": true, "limit": 2, "args": [{"weight": 1}, {"weight": 2}]}, '
        "dense_results, sparse_results)) "
        "SELECT f.id, c.`text`, c.`metadata`, f.score AS score "
        "FROM fused_results[0] AS f JOIN collection AS c ON KEYS f.id "
        "ORDER BY f.score DESC"
    )
    assert [(doc.id, score) for doc, score in results] == [("2", 0.03), ("1", 0.016)]


@pytest.mark.parametrize("fetch_k, expected", [(None, 4), (20, 20), (2, 4)])
def test_hybrid_candidates(fetch_k: Optional[int], expected: int) -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.HYBRID).similarity_search("q", k=4, fetch_k=fetch_k)
    query = _hybrid_query(fake)
    assert re.findall(r"LIMIT (\d+)\)", query) == [str(expected), str(expected)]
    options = json.loads(re.search(r"RECIPROCAL_FUSION\((\{.*?\}\]\})", query).group(1))  # type: ignore[union-attr]
    assert options == {
        "score": True,
        "limit": 4,
        "args": [{"weight": 1.0}, {"weight": 1.0}],
    }


def test_hybrid_query_with_custom_fields_and_keys() -> None:
    fake = FakeCluster()
    store = _store(
        fake,
        RetrievalMode.HYBRID,
        text_key="text-body",
        embedding_key="dense-vec",
        sparse_embedding_key="sparse-vec",
    )
    store.similarity_search("q", fields=["metadata.page"])
    query = _hybrid_query(fake)
    assert "ANN_DISTANCE(`dense-vec`," in query
    assert "SPARSE_VECTOR_DISTANCE(`sparse-vec`," in query
    assert "SELECT f.id, c.`metadata`.`page`, c.`text-body`, f.score AS score" in query


def test_search_by_vector_is_dense_in_hybrid_mode() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.HYBRID).similarity_search_by_vector([1.0, 2.0], k=1)
    [query] = fake.search_queries()
    assert "ANN_DISTANCE(`embedding`, [1.0, 2.0], 'cosine')" in query
    assert "SPARSE" not in query


def test_search_by_vector_is_rejected_in_sparse_mode() -> None:
    fake = FakeCluster()
    store = _store(fake, RetrievalMode.SPARSE)
    with pytest.raises(ValueError, match="not available in SPARSE retrieval mode"):
        store.similarity_search_by_vector([1.0, 2.0])
    assert fake.search_queries() == []


@pytest.mark.parametrize("mode", [RetrievalMode.DENSE, RetrievalMode.HYBRID])
def test_missing_distance_metric_fails_at_construction(mode: RetrievalMode) -> None:
    fake = FakeCluster()
    with pytest.raises(ValueError, match="'distance_metric' cannot be None"):
        CouchbaseQueryVectorStore(
            cluster=fake.cluster,
            bucket_name=BUCKET,
            scope_name=SCOPE,
            collection_name=COLLECTION,
            embedding=FixedDenseEmbeddings(),
            retrieval_mode=mode,
            sparse_embedding=(
                FixedSparseEmbeddings() if mode == RetrievalMode.HYBRID else None
            ),
        )
    assert fake.queries == []


def test_sparse_mode_does_not_need_distance_metric() -> None:
    fake = FakeCluster()
    store = CouchbaseQueryVectorStore(
        cluster=fake.cluster,
        bucket_name=BUCKET,
        scope_name=SCOPE,
        collection_name=COLLECTION,
        retrieval_mode=RetrievalMode.SPARSE,
        sparse_embedding=FixedSparseEmbeddings(),
        validate_server_version=False,
    )
    assert store.retrieval_mode == RetrievalMode.SPARSE


@pytest.mark.parametrize(
    "mode, keys, message",
    [
        (
            RetrievalMode.HYBRID,
            {"embedding_key": "vec", "sparse_embedding_key": "vec"},
            "'sparse_embedding_key' and 'embedding_key' both use",
        ),
        (
            RetrievalMode.SPARSE,
            {"sparse_embedding_key": "text"},
            "'sparse_embedding_key' and 'text_key' both use",
        ),
        (
            RetrievalMode.HYBRID,
            {"sparse_embedding_key": "metadata"},
            "'sparse_embedding_key' and 'metadata' both use",
        ),
        (
            RetrievalMode.DENSE,
            {"embedding_key": "text"},
            "'embedding_key' and 'text_key' both use",
        ),
    ],
)
def test_colliding_field_names_are_rejected(
    mode: RetrievalMode, keys: Dict[str, Any], message: str
) -> None:
    fake = FakeCluster()
    with pytest.raises(ValueError, match=message):
        _store(fake, mode, **keys)
    assert fake.queries == []


def test_unused_vector_field_may_share_a_name() -> None:
    # SPARSE mode never writes the dense embedding field, so its name is free.
    store = _store(
        FakeCluster(),
        RetrievalMode.SPARSE,
        embedding_key="vec",
        sparse_embedding_key="vec",
    )
    assert store.retrieval_mode == RetrievalMode.SPARSE


def test_empty_fields_fetches_only_the_text_field() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.SPARSE).similarity_search("q", fields=[])
    assert fake.search_queries()[0].startswith(
        "SELECT META().id, `text`, SPARSE_VECTOR_DISTANCE("
    )


def test_search_does_not_mutate_fields_argument() -> None:
    fields = ["metadata"]
    _store(FakeCluster(), RetrievalMode.DENSE).similarity_search("q", fields=fields)
    assert fields == ["metadata"]


# Indexes


def test_create_sparse_hyperscale_index() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.SPARSE).create_sparse_index(IndexType.HYPERSCALE)
    assert fake.search_queries() == [
        "CREATE VECTOR INDEX langchain_hyperscale_sparse_query_index ON collection "
        "(`sparse_embedding` SPARSE VECTOR) INCLUDE (`text`)  USING GSI "
        "WITH {'similarity': 'dot', 'description': 'IVF'}"
    ]


def test_create_sparse_composite_index_with_options() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.HYBRID).create_sparse_index(
        IndexType.COMPOSITE,
        index_description="IVF,SQ8",
        index_name="my_index",
        fields=["metadata.lang"],
        where_clause="metadata.lang = 'en'",
        index_scan_nprobes=3,
        index_trainlist=1000,
    )
    assert fake.search_queries() == [
        "CREATE INDEX my_index ON collection "
        "(`sparse_embedding` SPARSE VECTOR, `metadata`.`lang`, `text`) "
        "WHERE metadata.lang = 'en' USING GSI "
        "WITH {'similarity': 'dot', 'description': 'IVF,SQ8', "
        "'scan_nprobes': 3, 'train_list': 1000}"
    ]


TRANSIENT_TRAINING_ERROR = (
    "GSI CreateIndex() - cause: Encountered transient error.  Index creation will "
    'be retried in background. ... "key":"indexing.transient_error"'
)
NO_QUALIFYING_VECTORS_ERROR = (
    "GSI CreateIndex() - cause: ErrTraining: Maximum number of retries exceeded: "
    "Number of qualifying/valid vectors (0) is less than what is needed (1)"
)


def test_create_index_with_train_list_wait() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.HYBRID).create_index(
        IndexType.HYPERSCALE,
        "IVF,SQ8",
        index_name="dense_index",
        vector_dimension=2,
        train_list_wait=True,
    )
    assert fake.search_queries()[0].endswith(
        "WITH {'dimension': 2, 'similarity': 'cosine', 'description': 'IVF,SQ8', "
        "'train_list_wait': True}"
    )


def test_create_sparse_index_with_train_list_wait() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.SPARSE).create_sparse_index(
        IndexType.HYPERSCALE, train_list_wait=True
    )
    assert fake.search_queries()[0].endswith(
        "WITH {'similarity': 'dot', 'description': 'IVF', 'train_list_wait': True}"
    )


def test_train_list_wait_warns_when_index_builds_in_background() -> None:
    fake = FakeCluster()
    store = _store(fake, RetrievalMode.SPARSE)
    fake.create_index_error = TRANSIENT_TRAINING_ERROR
    with pytest.warns(UserWarning, match="'my_index' will be built in the background"):
        store.create_sparse_index(
            IndexType.HYPERSCALE, index_name="my_index", train_list_wait=True
        )


def test_transient_error_without_train_list_wait_raises() -> None:
    fake = FakeCluster()
    store = _store(fake, RetrievalMode.SPARSE)
    fake.create_index_error = TRANSIENT_TRAINING_ERROR
    with pytest.raises(ValueError, match="Index creation failed with error"):
        store.create_sparse_index(IndexType.HYPERSCALE)


@pytest.mark.parametrize("train_list_wait", [True, False])
def test_no_qualifying_vectors_error_explains_the_fix(train_list_wait: bool) -> None:
    fake = FakeCluster()
    store = _store(fake, RetrievalMode.SPARSE)
    fake.create_index_error = NO_QUALIFYING_VECTORS_ERROR
    with pytest.raises(ValueError, match="too few documents have a vector"):
        store.create_sparse_index(IndexType.HYPERSCALE, train_list_wait=train_list_wait)


def test_create_dense_index_is_unchanged() -> None:
    fake = FakeCluster()
    _store(fake, RetrievalMode.HYBRID).create_index(
        IndexType.HYPERSCALE, "IVF,SQ8", vector_dimension=2
    )
    assert fake.search_queries() == [
        "CREATE VECTOR INDEX langchain_hyperscale_query_index ON collection "
        "(`embedding` VECTOR) INCLUDE (`text`)  USING GSI "
        "WITH {'dimension': 2, 'similarity': 'cosine', 'description': 'IVF,SQ8'}"
    ]


def test_create_dense_index_needs_dimension_in_sparse_mode() -> None:
    store = _store(FakeCluster(), RetrievalMode.SPARSE)
    with pytest.raises(ValueError, match="Vector dimension is required"):
        store.create_index(
            IndexType.HYPERSCALE, "IVF,SQ8", distance_metric=DistanceStrategy.DOT
        )


# Retrievers and factories


@pytest.mark.parametrize(
    "mode, expected",
    [
        (RetrievalMode.DENSE, ["FixedDenseEmbeddings"]),
        (RetrievalMode.SPARSE, ["FixedSparseEmbeddings"]),
        (RetrievalMode.HYBRID, ["FixedDenseEmbeddings", "FixedSparseEmbeddings"]),
    ],
)
def test_retriever_tags(mode: RetrievalMode, expected: List[str]) -> None:
    retriever = _store(FakeCluster(), mode).as_retriever()
    assert retriever.tags == ["CouchbaseQueryVectorStore", *expected]


def test_from_texts_in_sparse_mode_without_dense_embedding() -> None:
    fake = FakeCluster()
    store = CouchbaseQueryVectorStore.from_texts(
        ["a"],
        cluster=fake.cluster,
        bucket_name=BUCKET,
        scope_name=SCOPE,
        collection_name=COLLECTION,
        retrieval_mode=RetrievalMode.SPARSE,
        sparse_embedding=FixedSparseEmbeddings(),
        ids=["1"],
    )
    assert store.retrieval_mode is RetrievalMode.SPARSE
    assert store.embeddings is None
    assert _written_docs(fake)["1"]["sparse_embedding"] == [[0, 100], [1.0, 0.5]]
