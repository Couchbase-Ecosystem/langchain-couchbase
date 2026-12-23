from __future__ import annotations

import json
import warnings
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type, cast

from couchbase.cluster import Cluster
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from langchain_couchbase._server_version import get_server_version
from langchain_couchbase.sparse_embeddings import SparseEmbeddings, SparseVector
from langchain_couchbase.vectorstores.base_vector_store import BaseCouchbaseVectorStore

_default_sparse_embedding_key = "sparse_embedding"

# The first Couchbase Server version with sparse vectors and RECIPROCAL_FUSION().
_MIN_SPARSE_SERVER_VERSION = (8, 5)


class DistanceStrategy(Enum):
    """
    Distance strategy for the similarity search.
    """

    DOT = "dot"
    # EUCLIDEAN is equivalent to L2
    EUCLIDEAN = "euclidean"
    COSINE = "cosine"
    # EUCLIDEAN_SQUARED is equivalent to L2_SQUARED
    EUCLIDEAN_SQUARED = "euclidean_squared"


class IndexType(Enum):
    """
    Type of the Query index to create.
    """

    COMPOSITE = "composite"
    HYPERSCALE = "hyperscale"


class RetrievalMode(str, Enum):
    """How the Query vector store stores and searches vectors.

    * ``DENSE``: dense vectors only.
    * ``SPARSE``: sparse vectors only. Requires Couchbase Server 8.5 or later.
    * ``HYBRID``: dense and sparse vectors, with the two searches fused by
      reciprocal rank fusion. Requires Couchbase Server 8.5 or later.
    """

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


# Errors the server returns when it cannot train a vector index yet.
_RETRIED_IN_BACKGROUND_ERRORS = (
    "indexing.transient_error",
    "will be retried in background",
)
_NO_QUALIFYING_VECTORS_ERROR = "qualifying/valid vectors"


def _is_retried_in_background(error: str) -> bool:
    """Whether an index creation error means the server will build it later."""
    return any(marker in error for marker in _RETRIED_IN_BACKGROUND_ERRORS)


def _escape_field(field: str) -> str:
    """Escape a field name for SQL++ queries.

    Handles:
    - Simple field names: "text" -> "`text`"
    - Hyphenated names: "text-to-embed" -> "`text-to-embed`"
    - Nested paths: "metadata.page" -> "`metadata`.`page`"

    Args:
        field: The field name to escape.

    Returns:
        The properly escaped field name for SQL++.
    """
    if "." in field:
        parts = field.split(".")
        return ".".join(f"`{part}`" for part in parts)

    return f"`{field}`"


class CouchbaseQueryVectorStore(BaseCouchbaseVectorStore):
    """__Couchbase__ vector store integration using Query and Index service.

    This vector store supports two types of vector indexes:

    * **Hyperscale Vector Index** - Optimized for pure vector searches on large datasets (billions of documents).
      Best for content discovery, recommendations, and applications requiring high accuracy with low memory footprint. Hyperscale Vector indexes compare vectors and scalar values simultaneously.

    * **Composite Vector Index** - Combines a Global Secondary Index (GSI) with a vector column.
      Ideal for searches combining vector similarity with scalar filters where scalars filter out large portions of the dataset. Composite Vector indexes apply scalar filters first, then perform vector searches on the filtered results.

    For guidance on choosing the right index type, see `Choose the Right Vector Index <https://docs.couchbase.com/cloud/vector-index/use-vector-indexes.html>`_.

    Setup:
        Install ``langchain-couchbase`` and head over to `Couchbase Capella <https://cloud.couchbase.com>`_ and create a new cluster with a bucket and collection.

        For more information on the indexes, see `Hyperscale Vector Index documentation <https://docs.couchbase.com/server/current/vector-index/hyperscale-vector-index.html>`_ or `Composite Vector Index documentation <https://docs.couchbase.com/server/current/vector-index/composite-vector-index.html>`_.

        .. code-block:: bash

            pip install -U langchain-couchbase

        .. code-block:: python

            import getpass

            COUCHBASE_CONNECTION_STRING = getpass.getpass("Enter the connection string for the Couchbase cluster: ")
            DB_USERNAME = getpass.getpass("Enter the username for the Couchbase cluster: ")
            DB_PASSWORD = getpass.getpass("Enter the password for the Couchbase cluster: ")

    Key init args — indexing params:
        embedding: Embeddings
            Embedding function to use.

    Key init args — client params:
        cluster: Cluster
            Couchbase cluster object with active connection.
        bucket_name: str
            Name of the bucket to store documents in.
        scope_name: str
            Name of the scope in the bucket to store documents in.
        collection_name: str
            Name of the collection in the scope to store documents in.
        distance_metric: DistanceStrategy
            Distance metric to use for the index. Options are: DOT, L2, EUCLIDEAN, COSINE, L2_SQUARED, EUCLIDEAN_SQUARED.

    Instantiate:
        .. code-block:: python

            from datetime import timedelta
            from langchain_openai import OpenAIEmbeddings
            from couchbase.auth import PasswordAuthenticator
            from couchbase.cluster import Cluster
            from couchbase.options import ClusterOptions
            from langchain_couchbase import CouchbaseQueryVectorStore
            from langchain_couchbase.vectorstores import DistanceStrategy

            auth = PasswordAuthenticator(DB_USERNAME, DB_PASSWORD)
            options = ClusterOptions(auth)
            cluster = Cluster(COUCHBASE_CONNECTION_STRING, options)

            # Wait until the cluster is ready for use.
            cluster.wait_until_ready(timedelta(seconds=5))

            BUCKET_NAME = "langchain_bucket"
            SCOPE_NAME = "_default"
            COLLECTION_NAME = "_default"

            embeddings = OpenAIEmbeddings()

            vector_store = CouchbaseQueryVectorStore(
                cluster=cluster,
                bucket_name=BUCKET_NAME,
                scope_name=SCOPE_NAME,
                collection_name=COLLECTION_NAME,
                embedding=embeddings,
                distance_metric=DistanceStrategy.DOT,
            )

    Add Documents:
        .. code-block:: python

            from langchain_core.documents import Document

            document_1 = Document(page_content="foo", metadata={"baz": "bar"})
            document_2 = Document(page_content="thud", metadata={"bar": "baz"})
            document_3 = Document(page_content="i will be deleted :(")

            documents = [document_1, document_2, document_3]
            ids = ["1", "2", "3"]
            vector_store.add_documents(documents=documents, ids=ids)

        .. Note::
            **Important**: The vector index must be created AFTER adding documents to the vector store.
            Use the ``create_index()`` method after adding your documents to enable efficient vector searches.

    Create Index:
        After adding documents, create the vector index:

        .. code-block:: python

            from langchain_couchbase.vectorstores import IndexType

            # Create a Hyperscale Vector Index
            vector_store.create_index(
                index_type=IndexType.HYPERSCALE,
                index_description="IVF,SQ8",
            )

            # Or create a Composite Vector Index
            vector_store.create_index(
                index_type=IndexType.COMPOSITE,
                index_description="IVF,SQ8",
            )

    Delete Documents:
        .. code-block:: python

            vector_store.delete(ids=["3"])

    Search:
        .. code-block:: python

            results = vector_store.similarity_search(query="thud",k=1)
            for doc in results:
                print(f"* {doc.page_content} [{doc.metadata}]")

        .. code-block:: python

            * thud [{'bar': 'baz'}]

    Search with filter:
        .. code-block:: python

            results = vector_store.similarity_search(query="thud",k=1, where_str="metadata.bar = 'baz'")
            for doc in results:
                print(f"* {doc.page_content} [{doc.metadata}]")

        .. code-block:: python

            * thud [{'bar': 'baz'}]

    Search with score:
        .. code-block:: python

            results = vector_store.similarity_search_with_score(query="qux",k=1)
            for doc, score in results:
                print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")

        .. code-block:: python

            * [SIM=-0.832155] foo [{'baz': 'bar'}]

    Async:
        .. code-block:: python

            # add documents
            await vector_store.aadd_documents(documents=documents, ids=ids)

            # delete documents
            await vector_store.adelete(ids=["3"])

            # search
            results = vector_store.asimilarity_search(query="thud",k=1)

            # search with score
            results = await vector_store.asimilarity_search_with_score(query="qux",k=1)
            for doc,score in results:
                print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")

        .. code-block:: python

            * [SIM=-0.832155] foo [{'baz': 'bar'}]

    Sparse and hybrid search:
        Requires Couchbase Server 8.5 or later. Bring your own sparse model by
        implementing ``SparseEmbeddings``, then pick a ``RetrievalMode``. The store
        writes only the vectors that its mode needs.

        .. code-block:: python

            from langchain_couchbase.vectorstores import RetrievalMode

            vector_store = CouchbaseQueryVectorStore(
                cluster=cluster,
                bucket_name=BUCKET_NAME,
                scope_name=SCOPE_NAME,
                collection_name=COLLECTION_NAME,
                embedding=embeddings,
                distance_metric=DistanceStrategy.DOT,
                retrieval_mode=RetrievalMode.HYBRID,
                sparse_embedding=my_sparse_embeddings,
            )
            vector_store.add_documents(documents=documents, ids=ids)
            vector_store.create_index(IndexType.HYPERSCALE, index_description="IVF,SQ8")
            vector_store.create_sparse_index(IndexType.HYPERSCALE)

            # Scores are reciprocal rank fusion scores: higher is more relevant.
            results = vector_store.similarity_search_with_score(
                "thud", k=1, fetch_k=20, sparse_weight=2.0
            )

            # Sparse only: no dense embedding or distance_metric needed.
            sparse_store = CouchbaseQueryVectorStore(
                cluster=cluster,
                bucket_name=BUCKET_NAME,
                scope_name=SCOPE_NAME,
                collection_name=COLLECTION_NAME,
                retrieval_mode=RetrievalMode.SPARSE,
                sparse_embedding=my_sparse_embeddings,
            )
            sparse_store.add_documents(documents=documents, ids=ids)
            sparse_store.create_sparse_index(IndexType.HYPERSCALE)

            # Scores are sparse distances (negative dot product): lower is more
            # similar.
            results = sparse_store.similarity_search_with_score("thud", k=1)

    Use as Retriever:
        .. code-block:: python

            retriever = vector_store.as_retriever(
                search_kwargs={"k": 1, "fetch_k": 2, "lambda_mult": 0.5},
            )
            retriever.invoke("thud")

        .. code-block:: python

            [Document(id='2', metadata={'bar': 'baz'}, page_content='thud')]
    """  # noqa: E501

    def __init__(
        self,
        cluster: Cluster,
        bucket_name: str,
        scope_name: str,
        collection_name: str,
        embedding: Optional[Embeddings] = None,
        distance_metric: Optional[DistanceStrategy] = None,
        *,
        text_key: Optional[str] = BaseCouchbaseVectorStore._default_text_key,
        embedding_key: Optional[str] = BaseCouchbaseVectorStore._default_embedding_key,
        retrieval_mode: RetrievalMode = RetrievalMode.DENSE,
        sparse_embedding: Optional[SparseEmbeddings] = None,
        sparse_embedding_key: str = _default_sparse_embedding_key,
        validate_server_version: bool = True,
    ):
        """Initialize the Couchbase Query vector store.

        Args:
            cluster (Cluster): Couchbase cluster object with active connection.
            bucket_name (str): Name of the bucket to store documents in.
            scope_name (str): Name of the scope in the bucket to store documents in.
            collection_name (str): Name of the collection in the scope to store
                documents in.
            embedding (Optional[Embeddings]): Dense embedding function. Required in
                DENSE and HYBRID retrieval modes.
            distance_metric (Optional[DistanceStrategy]): Distance metric for dense
                vector searches. Required in DENSE and HYBRID retrieval modes.
            text_key (Optional[str]): Document field that holds the text.
                Defaults to "text".
            embedding_key (Optional[str]): Document field that holds the dense
                embedding. Defaults to "embedding".
            retrieval_mode (RetrievalMode): DENSE, SPARSE or HYBRID.
                Defaults to DENSE.
            sparse_embedding (Optional[SparseEmbeddings]): Sparse embedding
                function. Required in SPARSE and HYBRID retrieval modes.
            sparse_embedding_key (str): Document field that holds the sparse
                embedding. Defaults to "sparse_embedding".
            validate_server_version (bool): In SPARSE and HYBRID modes, check that
                the server is Couchbase Server 8.5 or later. Defaults to True.
        """
        retrieval_mode = RetrievalMode(retrieval_mode)
        self._check_mode_requirements(
            retrieval_mode, embedding, distance_metric, sparse_embedding
        )
        self._check_field_names(
            retrieval_mode, text_key, embedding_key, sparse_embedding_key
        )

        super().__init__(
            cluster=cluster,
            bucket_name=bucket_name,
            scope_name=scope_name,
            collection_name=collection_name,
            embedding=embedding,
            text_key=text_key,
            embedding_key=embedding_key,
        )
        self._distance_metric = distance_metric
        self._retrieval_mode = retrieval_mode
        self._sparse_embedding = sparse_embedding
        self._sparse_embedding_key = sparse_embedding_key

        if validate_server_version and retrieval_mode != RetrievalMode.DENSE:
            self._check_server_supports_sparse_vectors()

        # Create a primary index on the collection if it does not exist
        try:
            self._scope.query(
                f"CREATE PRIMARY INDEX IF NOT EXISTS ON {self._collection_name}"
            ).execute()
        except Exception as e:
            raise ValueError(f"Primary index creation failed with error: {e}")

    @staticmethod
    def _check_mode_requirements(
        retrieval_mode: RetrievalMode,
        embedding: Optional[Embeddings],
        distance_metric: Optional[DistanceStrategy],
        sparse_embedding: Optional[SparseEmbeddings],
    ) -> None:
        """Check that the arguments the retrieval mode needs were provided.

        DENSE and HYBRID need ``embedding`` and ``distance_metric``; SPARSE and
        HYBRID need ``sparse_embedding``.
        """
        if retrieval_mode == RetrievalMode.DENSE:
            if embedding is None:
                raise ValueError(
                    "'embedding' cannot be None when retrieval mode is 'dense'"
                )
            if sparse_embedding is not None:
                warnings.warn(
                    "'sparse_embedding' is ignored when retrieval mode is 'dense'. "
                    "Use RetrievalMode.SPARSE or RetrievalMode.HYBRID to store and "
                    "search sparse vectors.",
                    stacklevel=3,
                )
        elif retrieval_mode == RetrievalMode.SPARSE:
            if sparse_embedding is None:
                raise ValueError(
                    "'sparse_embedding' cannot be None when retrieval mode is 'sparse'"
                )
            if embedding is not None:
                warnings.warn(
                    "'embedding' is ignored when retrieval mode is 'sparse'. "
                    "Use RetrievalMode.DENSE or RetrievalMode.HYBRID to store and "
                    "search dense vectors.",
                    stacklevel=3,
                )
        elif embedding is None or sparse_embedding is None:
            raise ValueError(
                "Both 'embedding' and 'sparse_embedding' must be provided when "
                "retrieval mode is 'hybrid'"
            )

        if retrieval_mode != RetrievalMode.SPARSE and distance_metric is None:
            raise ValueError(
                "'distance_metric' cannot be None when retrieval mode is "
                f"'{retrieval_mode.value}'"
            )

    @classmethod
    def _check_field_names(
        cls,
        retrieval_mode: RetrievalMode,
        text_key: Optional[str],
        embedding_key: Optional[str],
        sparse_embedding_key: str,
    ) -> None:
        """Check that the document fields the store writes all have distinct names.

        A vector field that shares its name with another field would overwrite it
        when documents are added.
        """
        fields = [("text_key", text_key), ("metadata", cls._metadata_key)]
        if retrieval_mode != RetrievalMode.SPARSE:
            fields.append(("embedding_key", embedding_key))
        if retrieval_mode != RetrievalMode.DENSE:
            fields.append(("sparse_embedding_key", sparse_embedding_key))

        seen: Dict[Optional[str], str] = {}
        for argument, field in fields:
            if field in seen:
                raise ValueError(
                    f"'{argument}' and '{seen[field]}' both use the document field "
                    f"'{field}'. Each field the vector store writes needs its own "
                    "name."
                )
            seen[field] = argument

    def _check_server_supports_sparse_vectors(self) -> None:
        """Raise if the server is older than the first version with sparse vectors.

        Warns and continues if the version cannot be read.
        """
        version = get_server_version(self._scope)
        if version is None:
            warnings.warn(
                "Could not read the Couchbase Server version. "
                f"{self._retrieval_mode.value.upper()} retrieval requires Couchbase "
                "Server 8.5 or later. Pass validate_server_version=False to skip "
                "this check.",
                stacklevel=3,
            )
            return
        if version < _MIN_SPARSE_SERVER_VERSION:
            raise ValueError(
                f"{self._retrieval_mode.value.upper()} retrieval requires Couchbase "
                f"Server 8.5 or later, but the server is {version[0]}.{version[1]}."
            )

    @property
    def retrieval_mode(self) -> RetrievalMode:
        """The retrieval mode the vector store searches with."""
        return self._retrieval_mode

    @property
    def sparse_embeddings(self) -> Optional[SparseEmbeddings]:
        """The sparse embedding function, if one was provided."""
        return self._sparse_embedding

    def _require_sparse_embeddings(self, context: str) -> SparseEmbeddings:
        """Return the sparse embeddings, or raise if none were configured."""
        if self._sparse_embedding is None:
            raise ValueError(
                f"A 'sparse_embedding' is required for {context}, but none was "
                "provided to the vector store."
            )
        return self._sparse_embedding

    def _require_distance_metric(self) -> DistanceStrategy:
        if self._distance_metric is None:
            raise ValueError(
                "'distance_metric' is required for dense vector searches. "
                "Pass it to the vector store."
            )
        return self._distance_metric

    def _embed_for_storage(self, texts: List[str]) -> Dict[str, List[Any]]:
        """Embed a batch of texts with the models that the retrieval mode needs.

        DENSE stores dense vectors only, SPARSE stores sparse vectors only and
        HYBRID stores both. Sparse vectors are stored as ``[indices, values]``.
        """
        vectors: Dict[str, List[Any]] = {}
        if self._retrieval_mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
            embeddings = self._require_embeddings("adding texts")
            vectors[self._embedding_key] = embeddings.embed_documents(texts)
        if self._retrieval_mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID):
            sparse_vectors = self._require_sparse_embeddings(
                "adding texts"
            ).embed_documents(texts)
            vectors[self._sparse_embedding_key] = [
                [vector.indices, vector.values] for vector in sparse_vectors
            ]

        for field, field_vectors in vectors.items():
            if len(field_vectors) != len(texts):
                raise ValueError(
                    f"Expected {len(texts)} vectors for '{field}', got "
                    f"{len(field_vectors)}."
                )
        return vectors

    def _get_retriever_tags(self) -> List[str]:
        """Tag retrievers with the embedding classes that the mode uses."""
        tags = [self.__class__.__name__]
        if (
            self._retrieval_mode != RetrievalMode.SPARSE
            and self._embedding_function is not None
        ):
            tags.append(self._embedding_function.__class__.__name__)
        if (
            self._retrieval_mode != RetrievalMode.DENSE
            and self._sparse_embedding is not None
        ):
            tags.append(self._sparse_embedding.__class__.__name__)
        return tags

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        where_str: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return documents most similar to the query.

        The search uses the store's retrieval mode: DENSE, SPARSE or HYBRID.

        Args:
            query (str): Query to look up for similar documents
            k (int): Number of Documents to return.
                Defaults to 4.
            where_str (Optional[str]): Optional where clause to filter the documents.
                In HYBRID mode it filters both the dense and the sparse searches.
                Defaults to None.
            fields (Optional[List[str]]): Optional list of fields to include in the
                metadata of results. Note that these need to be stored in the index.
                If nothing is specified, defaults to all the fields stored in the index.
            fetch_k (Optional[int]): HYBRID mode only. Number of candidates that the
                dense and the sparse searches each return before fusion.
                Defaults to k.
            dense_weight (float): HYBRID mode only. Weight of the dense results in
                the fusion. Defaults to 1.0.
            sparse_weight (float): HYBRID mode only. Weight of the sparse results in
                the fusion. Defaults to 1.0.

        Returns:
            List of Documents most similar to the query.
        """
        docs_with_scores = self.similarity_search_with_score(
            query, k, where_str, **kwargs
        )
        return [doc for doc, _ in docs_with_scores]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        where_str: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Return documents that are most similar to the query with their scores.

        The meaning of the score depends on the retrieval mode:

        * DENSE and SPARSE return a distance. Lower distances are more similar.
        * HYBRID returns the reciprocal rank fusion score. Higher scores are more
          relevant.

        Args:
            query (str): Query to look up for similar documents
            k (int): Number of Documents to return.
                Defaults to 4.
            where_str (Optional[str]): Optional where clause to filter the documents.
                In HYBRID mode it filters both the dense and the sparse searches.
                Defaults to None.
            fields (Optional[List[str]]): Optional list of fields to include in the
                metadata of results. Note that these need to be stored in the index.
                If nothing is specified, defaults to text and metadata fields.
            fetch_k (Optional[int]): HYBRID mode only. Number of candidates that the
                dense and the sparse searches each return before fusion.
                Defaults to k.
            dense_weight (float): HYBRID mode only. Weight of the dense results in
                the fusion. Defaults to 1.0.
            sparse_weight (float): HYBRID mode only. Weight of the sparse results in
                the fusion. Defaults to 1.0.

        Returns:
            List of (Document, score) that are most similar to the query.
        """
        fields = self._fields_to_return(kwargs.get("fields"))

        if self._retrieval_mode == RetrievalMode.DENSE:
            embeddings = self._require_embeddings("DENSE retrieval")
            return self._vector_search(
                self._dense_distance_sql(embeddings.embed_query(query)),
                k,
                where_str,
                fields,
            )

        if self._retrieval_mode == RetrievalMode.SPARSE:
            sparse_embeddings = self._require_sparse_embeddings("SPARSE retrieval")
            return self._vector_search(
                self._sparse_distance_sql(sparse_embeddings.embed_query(query)),
                k,
                where_str,
                fields,
            )

        embeddings = self._require_embeddings("HYBRID retrieval")
        dense_vector = embeddings.embed_query(query)
        sparse_embeddings = self._require_sparse_embeddings("HYBRID retrieval")
        sparse_vector = sparse_embeddings.embed_query(query)
        return self._hybrid_search(
            dense_vector,
            sparse_vector,
            k,
            where_str,
            fields,
            fetch_k=kwargs.get("fetch_k"),
            dense_weight=kwargs.get("dense_weight", 1.0),
            sparse_weight=kwargs.get("sparse_weight", 1.0),
        )

    def similarity_search_with_score_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        where_str: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Return docs most similar to a dense embedding vector with their distances.
        Lower distances are more similar.

        This always runs a dense vector search, whatever the retrieval mode. It is
        not available in SPARSE mode, which stores no dense vectors.

        Args:
            embedding (List[float]): Embedding vector to look up documents similar to.
            k (int): Number of Documents to return.
                Defaults to 4.
            where_str (Optional[str]): Optional where clause to filter the documents.
                Defaults to None.
            fields (Optional[List[str]]): Optional list of fields to include in the
                metadata of results. Note that these need to be stored in the index.
                If nothing is specified, defaults to all the fields stored in the index.

        Returns:
            List of (Document, distance) that are the most similar to the query vector.
            Lower distances are more similar.
        """
        if self._retrieval_mode == RetrievalMode.SPARSE:
            raise ValueError(
                "Searching by vector runs a dense vector search, which is not "
                "available in SPARSE retrieval mode. Use similarity_search(query) "
                "instead."
            )
        fields = self._fields_to_return(kwargs.get("fields"))
        return self._vector_search(
            self._dense_distance_sql(embedding), k, where_str, fields
        )

    def similarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        where_str: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return documents that are most similar to a dense embedding vector.

        This always runs a dense vector search, whatever the retrieval mode. It is
        not available in SPARSE mode, which stores no dense vectors.

        Args:
            embedding (List[float]): Embedding to look up documents similar to.
            k (int): Number of Documents to return.
                Defaults to 4.
            where_str (Optional[str]): Optional where clause to filter the documents.
                Defaults to None.
            fields (Optional[List[str]]): Optional list of fields to include in the
                metadata of results. Note that these need to be stored in the index.
                If nothing is specified, defaults to document text and metadata fields.

        Returns:
            List of Documents most similar to the query.
        """
        docs_with_score = self.similarity_search_with_score_by_vector(
            embedding, k, where_str, **kwargs
        )
        return [doc for doc, _ in docs_with_score]

    # Search internals. A search builds one SQL++ statement and runs it with
    # _execute_search(). DENSE and SPARSE use _vector_search() with the matching
    # *_distance_sql() expression; HYBRID fuses both with _hybrid_search().

    def _fields_to_return(self, fields: Optional[List[str]]) -> List[str]:
        """Return the document fields to fetch, always including the text field.

        Defaults to the text and metadata fields when ``fields`` is None. An empty
        list fetches only the text field.
        """
        result_fields = (
            [self._text_key, self._metadata_key] if fields is None else list(fields)
        )
        if self._text_key not in result_fields:
            result_fields.append(self._text_key)
        return result_fields

    def _dense_distance_sql(self, embedding: List[float]) -> str:
        """SQL++ expression for the distance to a dense query vector."""
        return (
            f"ANN_DISTANCE({_escape_field(self._embedding_key)}, {embedding}, "
            f"'{self._require_distance_metric().value}')"
        )

    def _sparse_distance_sql(self, sparse_vector: SparseVector) -> str:
        """SQL++ expression for the distance to a sparse query vector."""
        query_vector = json.dumps([sparse_vector.indices, sparse_vector.values])
        return (
            f"SPARSE_VECTOR_DISTANCE("
            f"{_escape_field(self._sparse_embedding_key)}, {query_vector})"
        )

    def _vector_search(
        self,
        distance_sql: str,
        k: int,
        where_str: Optional[str],
        fields: List[str],
    ) -> List[Tuple[Document, float]]:
        """Return the k documents with the lowest distance, with their distances."""
        escaped_fields = ", ".join(_escape_field(field) for field in fields)
        where_clause = f"WHERE {where_str} " if where_str else ""
        search_query = (
            f"SELECT META().id, {escaped_fields}, "
            f"{distance_sql} as distance "
            f"FROM {self._collection_name} "
            f"{where_clause}"
            f"ORDER BY distance LIMIT {k}"
        )
        return self._execute_search(search_query, score_key="distance")

    def _hybrid_search(
        self,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        k: int,
        where_str: Optional[str],
        fields: List[str],
        *,
        fetch_k: Optional[int] = None,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> List[Tuple[Document, float]]:
        """Fuse a dense and a sparse search with RECIPROCAL_FUSION().

        Each search returns ``max(fetch_k, k)`` candidates (``k`` if fetch_k is
        not set), filtered by ``where_str``. The fused top ``k`` are joined back to
        their documents and returned with their fusion scores, highest first.
        """
        candidates = max(fetch_k, k) if fetch_k else k
        where_clause = f"WHERE {where_str} " if where_str else ""
        collection = self._collection_name
        fusion_options = json.dumps(
            {
                "score": True,
                "limit": k,
                "args": [{"weight": dense_weight}, {"weight": sparse_weight}],
            }
        )
        result_fields = ", ".join(f"c.{_escape_field(field)}" for field in fields)
        search_query = (
            f"WITH dense_results AS ("
            f"SELECT META().id FROM {collection} {where_clause}"
            f"ORDER BY {self._dense_distance_sql(dense_vector)} LIMIT {candidates}), "
            f"sparse_results AS ("
            f"SELECT META().id FROM {collection} {where_clause}"
            f"ORDER BY {self._sparse_distance_sql(sparse_vector)} LIMIT {candidates}), "
            f"fused_results AS ("
            f"SELECT RAW RECIPROCAL_FUSION({fusion_options}, "
            f"dense_results, sparse_results)) "
            f"SELECT f.id, {result_fields}, f.score AS score "
            f"FROM fused_results[0] AS f "
            f"JOIN {collection} AS c ON KEYS f.id "
            f"ORDER BY f.score DESC"
        )
        return self._execute_search(search_query, score_key="score")

    def _execute_search(
        self, search_query: str, score_key: str
    ) -> List[Tuple[Document, float]]:
        """Run a search query and turn its rows into (Document, score) pairs."""
        try:
            search_iter = self._scope.query(search_query)

            docs_with_score = []

            # Parse the results
            for row in search_iter.rows():
                text = row.pop(self._text_key)
                id = row.pop("id", "")
                score = row.pop(score_key, 0)
                metadata = {}

                if self._metadata_key in row:
                    metadata = row.pop(self._metadata_key)
                else:
                    metadata = row

                doc = Document(id=id, page_content=text, metadata=metadata)
                docs_with_score.append((doc, score))

        except Exception as e:
            raise ValueError(f"Search failed with error: {e}")

        return docs_with_score

    def create_index(
        self,
        index_type: IndexType,
        index_description: str,
        distance_metric: Optional[DistanceStrategy] = None,
        index_name: Optional[str] = None,
        vector_field: Optional[str] = None,
        vector_dimension: Optional[int] = None,
        fields: Optional[List[str]] = None,
        where_clause: Optional[str] = None,
        index_scan_nprobes: Optional[int] = None,
        index_trainlist: Optional[int] = None,
        train_list_wait: bool = False,
    ) -> None:
        """Create a new index for the Query vector store.

        Args:
            index_type (IndexType): Type of the index (HYPERSCALE or COMPOSITE) to create.
            index_description (str): Description of the index like "IVF,SQ8".
            distance_metric (Optional[DistanceStrategy]): Distance metric to use for the
                index. Defaults to the distance metric in the constructor.
            index_name (str): Name of the index to create.
                Defaults to "langchain_{index_type}_query_index".
            vector_field (str): Name of the vector field to use for the index.
                Defaults to the embedding key in the constructor.
            vector_dimension (Optional[int]): Dimension of the vector field.
                If not provided, it will be determined from the embedding object.
            fields (List[str]): List of fields to include in the index.
                Defaults to the text field in the constructor.
            where_clause (Optional[str]): Optional where clause to filter the documents to index.
                Defaults to None.
            index_scan_nprobes (Optional[int]): Number of probes to use for the index.
                Defaults to None.
            index_trainlist (Optional[int]): Number of training samples to use for the index.
                Defaults to None.
            train_list_wait (bool): Create the index even if the collection does not have enough documents to train it yet. The server keeps the index pending and builds it in the background once there are enough documents, and this method issues a warning instead of raising. Requires Couchbase Server 8.5 or later.
                Defaults to False.
        """  # noqa: E501
        if not isinstance(index_type, IndexType):
            raise ValueError(
                f"Invalid index type. Got {type(index_type)}. Expected {IndexType}"
            )

        similarity_metric = distance_metric or self._require_distance_metric()

        if not index_description:
            raise ValueError(
                "Index description is required for creating Vector Query index."
            )

        # Get the vector field for the index
        vector_field = vector_field or self._embedding_key

        # Get the vector dimension for the index
        if not vector_dimension:
            try:
                vector_dimension = len(
                    self._require_embeddings(
                        "determining the vector dimension"
                    ).embed_query("check the size of the vector embeddings")
                )
            except Exception as e:
                raise ValueError(
                    "Vector dimension is required for creating Query index. "
                    f"Unable to determine the dimension from the embedding object. "
                    f"Error: {e}"
                )

        # Create the index parameters for the index creation query
        index_params: Dict[str, Any] = {}
        index_params["dimension"] = vector_dimension
        index_params["similarity"] = similarity_metric.value
        index_params["description"] = index_description
        if index_scan_nprobes:
            index_params["scan_nprobes"] = index_scan_nprobes
        if index_trainlist:
            index_params["train_list"] = index_trainlist
        if train_list_wait:
            index_params["train_list_wait"] = True

        self._create_vector_index(
            index_type=index_type,
            index_name=index_name,
            index_key=f"{_escape_field(vector_field)} VECTOR",
            index_params=index_params,
            fields=fields,
            where_clause=where_clause,
            default_name_template="langchain_{index_type}_query_index",
        )

    def create_sparse_index(
        self,
        index_type: IndexType,
        index_description: str = "IVF",
        index_name: Optional[str] = None,
        sparse_vector_field: Optional[str] = None,
        fields: Optional[List[str]] = None,
        where_clause: Optional[str] = None,
        index_scan_nprobes: Optional[int] = None,
        index_trainlist: Optional[int] = None,
        train_list_wait: bool = False,
    ) -> None:
        """Create a sparse vector index for SPARSE and HYBRID retrieval.

        Requires Couchbase Server 8.5 or later. Sparse vector indexes always use
        dot product similarity. In HYBRID mode, also create a dense index with
        ``create_index()``.

        Args:
            index_type (IndexType): Type of the index (HYPERSCALE or COMPOSITE) to create.
            index_description (str): Description of the index. Defaults to "IVF".
            index_name (Optional[str]): Name of the index to create.
                Defaults to "langchain_{index_type}_sparse_query_index".
            sparse_vector_field (Optional[str]): Name of the sparse vector field to
                index. Defaults to the sparse embedding key in the constructor.
            fields (Optional[List[str]]): List of fields to include in the index.
                Defaults to the text field in the constructor.
            where_clause (Optional[str]): Optional where clause to filter the documents to index.
                Defaults to None.
            index_scan_nprobes (Optional[int]): Number of probes to use for the index.
                Defaults to None.
            index_trainlist (Optional[int]): Number of training samples to use for the index.
                Defaults to None.
            train_list_wait (bool): Create the index even if the collection does not have enough documents to train it yet. The server keeps the index pending and builds it in the background once there are enough documents, and this method issues a warning instead of raising.
            Requires Couchbase Server 8.5 or later.
                Defaults to False.
        """  # noqa: E501
        if not isinstance(index_type, IndexType):
            raise ValueError(
                f"Invalid index type. Got {type(index_type)}. Expected {IndexType}"
            )

        if not index_description:
            raise ValueError(
                "Index description is required for creating a sparse vector index."
            )

        sparse_vector_field = sparse_vector_field or self._sparse_embedding_key

        index_params: Dict[str, Any] = {}
        # Sparse vector indexes only support dot product similarity.
        index_params["similarity"] = DistanceStrategy.DOT.value
        index_params["description"] = index_description
        if index_scan_nprobes:
            index_params["scan_nprobes"] = index_scan_nprobes
        if index_trainlist:
            index_params["train_list"] = index_trainlist
        if train_list_wait:
            index_params["train_list_wait"] = True

        self._create_vector_index(
            index_type=index_type,
            index_name=index_name,
            index_key=f"{_escape_field(sparse_vector_field)} SPARSE VECTOR",
            index_params=index_params,
            fields=fields,
            where_clause=where_clause,
            default_name_template="langchain_{index_type}_sparse_query_index",
        )

    def _create_vector_index(
        self,
        *,
        index_type: IndexType,
        index_name: Optional[str],
        index_key: str,
        index_params: Dict[str, Any],
        fields: Optional[List[str]],
        where_clause: Optional[str],
        default_name_template: str,
    ) -> None:
        """Run the CREATE statement for a Hyperscale or Composite vector index.

        ``index_key`` is the escaped vector field followed by ``VECTOR`` or
        ``SPARSE VECTOR``.
        """
        # Add the text field to the fields if empty or if it is not present
        if not fields:
            fields = [self._text_key]
        else:
            if self._text_key not in fields:
                fields.append(self._text_key)

        # If where clause is provided, add it to the index creation query
        if where_clause:
            where_clause = f"WHERE {where_clause}"
        else:
            where_clause = ""

        escaped_index_fields = ", ".join(_escape_field(field) for field in fields)

        if not index_name:
            index_name = default_name_template.format(index_type=index_type.value)

        if index_type == IndexType.HYPERSCALE:
            INDEX_CREATE_QUERY = (
                f"CREATE VECTOR INDEX {index_name} ON {self._collection_name} "
                f"({index_key}) "
                f"INCLUDE ({escaped_index_fields}) "
                f"{where_clause} USING GSI WITH {index_params}"
            )
        else:
            INDEX_CREATE_QUERY = (
                f"CREATE INDEX {index_name} ON {self._collection_name} "
                f"({index_key}, {escaped_index_fields}) "
                f"{where_clause} "
                f"USING GSI WITH {index_params}"
            )

        try:
            self._scope.query(INDEX_CREATE_QUERY).execute()
        except Exception as e:
            error = str(e)
            if index_params.get("train_list_wait") and _is_retried_in_background(error):
                warnings.warn(
                    f"Index '{index_name}' will be built in the background once "
                    "the collection has enough documents to train it. Until then "
                    "its state in system:indexes is 'pending'.",
                    stacklevel=3,
                )
                return
            if _NO_QUALIFYING_VECTORS_ERROR in error:
                raise ValueError(
                    "Index creation failed: too few documents have a vector in "
                    "the indexed field to train the index. train_list_wait does "
                    "not help here, because it only waits while the collection "
                    "is empty. The server may leave the index in the 'pending' "
                    "state: drop it, add documents with vectors, and create it "
                    f"again. Error: {e}"
                )
            raise ValueError(f"Index creation failed with error: {e}")

    @classmethod
    def _from_kwargs(
        cls: Type[CouchbaseQueryVectorStore],
        embedding: Optional[Embeddings],
        **kwargs: Any,
    ) -> CouchbaseQueryVectorStore:
        """Initialize the Couchbase Query vector store from keyword arguments for the
        vector store.

        Args:
            embedding: Embedding object to use to embed text.
            **kwargs: Keyword arguments to initialize the vector store with.
                Accepted arguments are:
                    - cluster
                    - bucket_name
                    - scope_name
                    - collection_name
                    - distance_metric
                    - text_key
                    - embedding_key
                    - retrieval_mode
                    - sparse_embedding
                    - sparse_embedding_key
                    - validate_server_version

        """
        cluster = kwargs.get("cluster", None)
        bucket_name = kwargs.get("bucket_name", None)
        scope_name = kwargs.get("scope_name", None)
        collection_name = kwargs.get("collection_name", None)
        text_key = kwargs.get("text_key", cls._default_text_key)
        distance_metric = kwargs.get("distance_metric", None)
        embedding_key = kwargs.get("embedding_key", cls._default_embedding_key)
        retrieval_mode = kwargs.get("retrieval_mode", RetrievalMode.DENSE)
        sparse_embedding = kwargs.get("sparse_embedding", None)
        sparse_embedding_key = kwargs.get(
            "sparse_embedding_key", _default_sparse_embedding_key
        )
        validate_server_version = kwargs.get("validate_server_version", True)

        return cls(
            embedding=embedding,
            cluster=cast(Cluster, cluster),
            bucket_name=cast(str, bucket_name),
            scope_name=cast(str, scope_name),
            collection_name=cast(str, collection_name),
            distance_metric=cast(Optional[DistanceStrategy], distance_metric),
            text_key=text_key,
            embedding_key=embedding_key,
            retrieval_mode=retrieval_mode,
            sparse_embedding=sparse_embedding,
            sparse_embedding_key=sparse_embedding_key,
            validate_server_version=validate_server_version,
        )

    @classmethod
    def from_texts(
        cls: Type[CouchbaseQueryVectorStore],
        texts: List[str],
        embedding: Optional[Embeddings] = None,
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> CouchbaseQueryVectorStore:
        """Construct a Couchbase Query Vector Store from a list of texts.

        Example:
            .. code-block:: python

                from langchain_couchbase import CouchbaseQueryVectorStore
                from langchain_couchbase.vectorstores import DistanceStrategy
                from langchain_openai import OpenAIEmbeddings

                from couchbase.cluster import Cluster
                from couchbase.auth import PasswordAuthenticator
                from couchbase.options import ClusterOptions
                from datetime import timedelta

                auth = PasswordAuthenticator(username, password)
                options = ClusterOptions(auth)
                connect_string = "couchbases://localhost"
                cluster = Cluster(connect_string, options)

                # Wait until the cluster is ready for use.
                cluster.wait_until_ready(timedelta(seconds=5))

                embeddings = OpenAIEmbeddings()

                texts = ["hello", "world"]

                vectorstore = CouchbaseQueryVectorStore.from_texts(
                    texts,
                    embedding=embeddings,
                    cluster=cluster,
                    bucket_name="BUCKET_NAME",
                    scope_name="SCOPE_NAME",
                    collection_name="COLLECTION_NAME",
                    distance_metric=DistanceStrategy.COSINE,
                )

        Args:
            texts (List[str]): list of texts to add to the vector store.
            embedding (Optional[Embeddings]): dense embedding function to use.
                Required in DENSE and HYBRID retrieval modes.
            metadatas (optional[List[Dict]): list of metadatas to add to documents.
            **kwargs: Keyword arguments used to initialize the vector store with and/or
                passed to `add_texts` method. Check the constructor and/or `add_texts`
                for the list of accepted arguments.

        Returns:
            A Couchbase Query Vector Store.

        """
        vector_store = cls._from_kwargs(embedding, **kwargs)
        batch_size = kwargs.get("batch_size", vector_store.DEFAULT_BATCH_SIZE)
        ids = kwargs.get("ids", None)
        vector_store.add_texts(
            texts, metadatas=metadatas, ids=ids, batch_size=batch_size
        )

        return vector_store
