"""Sparse embedding types for hybrid retrieval with Couchbase Query vector stores.

The interface mirrors ``langchain_qdrant.sparse_embeddings`` so that sparse models
written for one integration are easy to use with the other.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from langchain_core.runnables.config import run_in_executor
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SparseVector(BaseModel):
    """A sparse vector: the non-zero ``values`` at the given ``indices``."""

    model_config = ConfigDict(extra="forbid")

    indices: List[int] = Field(..., description="indices must be unique")
    values: List[float] = Field(
        ..., description="values and indices must be the same length"
    )

    @model_validator(mode="after")
    def _check_indices_and_values(self) -> SparseVector:
        if len(self.indices) != len(self.values):
            raise ValueError(
                "indices and values must be the same length, got "
                f"{len(self.indices)} indices and {len(self.values)} values"
            )
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("indices must be unique")
        return self


class SparseEmbeddings(ABC):
    """Interface for sparse embedding models, such as SPLADE or BM25 encoders."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[SparseVector]:
        """Embed search docs."""

    @abstractmethod
    def embed_query(self, text: str) -> SparseVector:
        """Embed query text."""

    async def aembed_documents(self, texts: List[str]) -> List[SparseVector]:
        """Asynchronously embed search docs."""
        return await run_in_executor(None, self.embed_documents, texts)

    async def aembed_query(self, text: str) -> SparseVector:
        """Asynchronously embed query text."""
        return await run_in_executor(None, self.embed_query, text)
