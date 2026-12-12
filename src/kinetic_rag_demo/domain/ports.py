from typing import Protocol

from kinetic_rag_demo.domain.entities import DocumentChunk, SearchResult


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class VectorStore(Protocol):
    def upsert(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None: ...

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[SearchResult]: ...
