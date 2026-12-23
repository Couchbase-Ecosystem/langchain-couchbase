.. _usage:

Usage
=====

``langchain-couchbase`` is the official Couchbase integration for `LangChain <https://python.langchain.com/>`_.

Vector Stores
-------------
Use Couchbase as a vector store for your documents:

Couchbase Query Vector Store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Query vector store uses the Query and Index service to store and search document embeddings. It supports two types of vector indexes:

* **Hyperscale Vector Index** - Optimized for pure vector searches on large datasets (billions of documents). Best for content discovery, recommendations, and applications requiring high accuracy with low memory footprint. Hyperscale Vector indexes compare vectors and scalar values simultaneously.

* **Composite Vector Index** - Combines a Global Secondary Index (GSI) with a vector column. Ideal for searches combining vector similarity with scalar filters where scalars filter out large portions of the dataset. Composite Vector indexes apply scalar filters first, then perform vector searches on the filtered results.

For guidance on choosing the right index type, see `Choose the Right Vector Index <https://docs.couchbase.com/cloud/vector-index/use-vector-indexes.html>`_.

For more information on the indexes, see `Hyperscale Vector Index documentation <https://docs.couchbase.com/server/current/vector-index/hyperscale-vector-index.html>`_ or `Composite Vector Index documentation <https://docs.couchbase.com/server/current/vector-index/composite-vector-index.html>`_.

.. Note::
    This vector store is available in Couchbase Server versions 8.0 and above.

See a `complete query vector store usage example <https://github.com/couchbaselabs/query-vector-search-demo>`_.

.. code-block:: python

        import getpass

        # Constants for the connection
        COUCHBASE_CONNECTION_STRING = getpass.getpass(
            "Enter the connection string for the Couchbase cluster: "
        )
        DB_USERNAME = getpass.getpass("Enter the username for the Couchbase cluster: ")
        DB_PASSWORD = getpass.getpass("Enter the password for the Couchbase cluster: ")

        # Create Couchbase connection object
        from datetime import timedelta

        from couchbase.auth import PasswordAuthenticator
        from couchbase.cluster import Cluster
        from couchbase.options import ClusterOptions

        auth = PasswordAuthenticator(DB_USERNAME, DB_PASSWORD)
        options = ClusterOptions(auth)
        cluster = Cluster(COUCHBASE_CONNECTION_STRING, options)

        # Wait until the cluster is ready for use.
        cluster.wait_until_ready(timedelta(seconds=5))

        from langchain_couchbase import CouchbaseQueryVectorStore
        from langchain_couchbase.vectorstores import DistanceStrategy

        vectorstore = CouchbaseQueryVectorStore(
            cluster=cluster,
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            embedding=my_embeddings,
            distance_metric=DistanceStrategy.COSINE,
        )
        
        # Add documents first
        texts = ["Couchbase is a NoSQL database", "LangChain is a framework for LLM applications"]
        vectorstore.add_texts(texts)
        
        # Important: Create the vector index AFTER adding documents
        from langchain_couchbase.vectorstores import IndexType
        vectorstore.create_index(
            index_type=IndexType.HYPERSCALE,
            index_description="IVF,SQ8",
        )
        
        # Search
        query = "What is Couchbase?"
        docs = vectorstore.similarity_search(query)

.. Note::
    **Important**: The vector index must be created **after** adding documents to the vector store.
    This enables efficient vector searches. Use the ``create_index()`` method after adding your documents.

Sparse and Hybrid Search
^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: 1.3.0

.. Note::
    Sparse and hybrid search require Couchbase Server 8.5 and above.

The Query vector store can also store sparse vectors (for example SPLADE or BM25-style term weights) and fuse a dense and a sparse search with reciprocal rank fusion. Choose the behaviour with ``retrieval_mode``:

* ``RetrievalMode.DENSE`` (default): dense vectors only.
* ``RetrievalMode.SPARSE``: sparse vectors only. No dense ``embedding`` is needed.
* ``RetrievalMode.HYBRID``: dense and sparse vectors, searched together and fused.

Bring your own sparse model by implementing ``SparseEmbeddings``, which returns a ``SparseVector(indices, values)`` per text.

.. code-block:: python

        from langchain_couchbase import SparseEmbeddings, SparseVector
        from langchain_couchbase.vectorstores import IndexType, RetrievalMode


        class MySparseEmbeddings(SparseEmbeddings):
            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

            def embed_query(self, text):
                ...  # call your sparse model here


        vectorstore = CouchbaseQueryVectorStore(
            cluster=cluster,
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            embedding=my_embeddings,
            distance_metric=DistanceStrategy.DOT,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_embedding=MySparseEmbeddings(),
        )

        vectorstore.add_texts(texts)

        # Create a dense and a sparse index after adding documents
        vectorstore.create_index(index_type=IndexType.HYPERSCALE, index_description="IVF,SQ8")
        vectorstore.create_sparse_index(index_type=IndexType.HYPERSCALE)

        docs = vectorstore.similarity_search(
            "What is Couchbase?",
            k=4,
            fetch_k=20,  # candidates from each of the dense and sparse searches (default: k)
            dense_weight=1.0,
            sparse_weight=2.0,
        )

For sparse-only search, use ``RetrievalMode.SPARSE``. It needs no dense ``embedding`` or ``distance_metric``:

.. code-block:: python

        vectorstore = CouchbaseQueryVectorStore(
            cluster=cluster,
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            retrieval_mode=RetrievalMode.SPARSE,
            sparse_embedding=MySparseEmbeddings(),
        )

        vectorstore.add_texts(texts)
        vectorstore.create_sparse_index(index_type=IndexType.HYPERSCALE)

        # Scores are sparse distances (negative dot product): lower is more similar.
        results = vectorstore.similarity_search_with_score("What is Couchbase?", k=4)

The store writes only the vectors that its retrieval mode needs, so switching an existing collection to another mode means adding the documents again.
Scores from ``similarity_search_with_score`` are distances (lower is more similar) in DENSE and SPARSE modes, and reciprocal rank fusion scores (higher is more relevant) in HYBRID mode.
``similarity_search_by_vector`` runs a dense search in DENSE and HYBRID modes, and is not available in SPARSE mode.

To create the indexes before any documents exist, pass ``train_list_wait=True`` to ``create_index`` or ``create_sparse_index`` (Couchbase Server 8.5 and above; new in 1.3.0).
The server keeps the index pending and builds it in the background once the collection has enough documents to train it; the method issues a warning instead of raising.
This only works on an empty collection: if the collection already has documents but too few of them have vectors in the indexed field, index creation still fails.


Couchbase Search Vector Store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Search vector store uses Search Vector Indexes to store and search document embeddings. Search Vector Indexes combine a Couchbase Search index with a vector column, allowing hybrid searches that combine vector searches with Full-Text Search (FTS) and geospatial searches.

For more information on Search Vector Indexes, see the `Couchbase Search Vector Index documentation <https://docs.couchbase.com/server/current/vector-search/vector-search.html>`_.

.. Note::
   This vector store is available in Couchbase Server versions 7.6 and above.


See a `complete search vector store usage example <https://python.langchain.com/docs/integrations/vectorstores/couchbase/>`_.

.. code-block:: python

    import getpass

    # Constants for the connection
    COUCHBASE_CONNECTION_STRING = getpass.getpass(
        "Enter the connection string for the Couchbase cluster: "
    )
    DB_USERNAME = getpass.getpass("Enter the username for the Couchbase cluster: ")
    DB_PASSWORD = getpass.getpass("Enter the password for the Couchbase cluster: ")

    # Create Couchbase connection object
    from datetime import timedelta

    from couchbase.auth import PasswordAuthenticator
    from couchbase.cluster import Cluster
    from couchbase.options import ClusterOptions

    auth = PasswordAuthenticator(DB_USERNAME, DB_PASSWORD)
    options = ClusterOptions(auth)
    cluster = Cluster(COUCHBASE_CONNECTION_STRING, options)

    # Wait until the cluster is ready for use.
    cluster.wait_until_ready(timedelta(seconds=5))

    from langchain_couchbase import CouchbaseSearchVectorStore

    vector_store = CouchbaseSearchVectorStore(
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
        embedding=my_embeddings,
        index_name=SEARCH_INDEX_NAME,
    )
    
    # Add documents
    texts = ["Couchbase is a NoSQL database", "LangChain is a framework for LLM applications"]
    vector_store.add_texts(texts)
    
    # Search
    query = "What is Couchbase?"
    docs = vector_store.similarity_search(query)

Hybrid Search with Rank Fusion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: 1.3.0

.. Note::
   Rank fusion requires Couchbase Server 8.5 and above.

By default, a hybrid search adds the text query's score to the vector score. With ``rank_fusion``, the store runs the text query in ``search_options["query"]`` and the vector search as two result lists and fuses them:

* ``RankFusion.RRF`` (``"rrf"``): reciprocal rank fusion. Each list adds ``boost / (rank_constant + rank)`` for every document it contains, so only ranks count. ``rank_constant`` defaults to 60 on the server.
* ``RankFusion.RSF`` (``"rsf"``): relative score fusion. Each list rescales its scores to 0–1 with min-max normalization, and adds ``boost * score``.

.. code-block:: python

    from langchain_couchbase.vectorstores import RankFusion

    results = vector_store.similarity_search_with_score(
        "What is Couchbase?",
        k=5,
        search_options={"query": {"field": "text", "match": "couchbase"}},
        rank_fusion=RankFusion.RRF,
        fetch_k=50,
    )

``fetch_k`` (default ``k``) sets how many results each list contributes: ``max(fetch_k, k)`` is used as both the vector search's candidate count and the fusion window.
To weight the text results against the vector results, set ``boost`` in the text query (for example ``{"field": "text", "match": "couchbase", "boost": 2}``); ``boost`` is 1 unless set, the vector results always have weight 1, and only the ratio changes the ranking.

Without a text query in ``search_options``, the store issues a warning and runs a plain vector search.
Fusion scores are not comparable with plain vector search scores, or between RRF and RSF.
The server does not allow ``sort`` (other than by descending score), ``search_after`` or ``search_before`` with rank fusion, and facets count only the documents that match the text query.

Cache
-----
Use Couchbase as a cache for LLM responses:

See a `complete cache usage example <https://python.langchain.com/docs/integrations/llm_caching/#couchbase-caches>`_.

.. code-block:: python

    from langchain_couchbase.cache import CouchbaseCache
    from langchain_core.globals import set_llm_cache

    cluster = couchbase_cluster_connection_object

    cache = CouchbaseCache(
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
    )

    set_llm_cache(cache)

Semantic Cache
--------------

Semantic caching allows users to retrieve cached prompts based on the semantic similarity between the user input and previously cached inputs. 
Under the hood it uses Couchbase as both a cache and a vectorstore. The `CouchbaseSemanticCache` needs a Search Index defined to work. 
Please look at the usage example on how to set up the index.

See a `complete semantic cache usage example <https://python.langchain.com/docs/integrations/llm_caching/#couchbase-caches>`_.

.. code-block:: python

    from langchain_couchbase.cache import CouchbaseSemanticCache
    from langchain_core.globals import set_llm_cache
    from langchain_openai import OpenAIEmbeddings

    # use any embedding provider...
    embeddings = OpenAIEmbeddings()

    # Setup cache
    cluster = couchbase_cluster_connection_object

    cache = CouchbaseSemanticCache(
                cluster=cluster,
                embedding=embeddings,
                bucket_name=BUCKET_NAME,
                scope_name=SCOPE_NAME,
                collection_name=COLLECTION_NAME,
                index_name=INDEX_NAME,
        )

    # Set as global cache
    set_llm_cache(cache)


Chat Message History
--------------------

Use Couchbase as the storage for your chat messages.

See a `complete chat message history usage example <https://python.langchain.com/docs/integrations/memory/couchbase_chat_message_history/>`_.

.. code-block:: python

    from langchain_couchbase.chat_message_histories import CouchbaseChatMessageHistory
    
    message_history = CouchbaseChatMessageHistory(
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
        session_id="test-session",
    )
    
    # Add messages
    message_history.add_user_message("Hello!")
    message_history.add_ai_message("Hi there! How can I help you today?")
    
    # Get messages
    messages = message_history.messages 