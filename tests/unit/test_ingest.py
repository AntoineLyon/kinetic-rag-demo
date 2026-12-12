from kinetic_rag_demo.application.chunking import TextChunker
from kinetic_rag_demo.application.ingest import IngestDocumentsUseCase
from kinetic_rag_demo.domain.entities import DocumentChunk, SearchResult


class FakeEmbedder:
    """Doublure d'Embedder qui renvoie un vecteur factice par texte."""

    def __init__(self) -> None:
        self.call_count = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        return [[float(i), 1.0] for i in range(len(texts))]


class InMemoryVectorStore:
    """Doublure de VectorStore qui garde chunks et vecteurs en mémoire."""

    def __init__(self) -> None:
        self.saved_chunks: list[DocumentChunk] = []
        self.saved_embeddings: list[list[float]] = []

    def upsert(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None:
        self.saved_chunks.extend(chunks)
        self.saved_embeddings.extend(embeddings)

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[SearchResult]:
        return []


def test_ingest_splits_embeds_and_stores_chunks() -> None:
    chunker = TextChunker(chunk_size=6, chunk_overlap=2)
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    use_case = IngestDocumentsUseCase(
        chunker=chunker, embedder=embedder, vector_store=store
    )

    count = use_case.execute(text="0123456789", source="guide.pdf", page=2)

    assert count == 2
    assert embedder.call_count == 1
    assert len(store.saved_chunks) == 2
    assert len(store.saved_embeddings) == 2
    assert store.saved_chunks[0].page == 2


def test_ingest_blank_text_skips_embedder_and_store() -> None:
    chunker = TextChunker(chunk_size=6, chunk_overlap=2)
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    use_case = IngestDocumentsUseCase(
        chunker=chunker, embedder=embedder, vector_store=store
    )

    count = use_case.execute(text="     \n   ", source="guide.pdf", page=2)

    assert count == 0
    assert embedder.call_count == 0
    assert store.saved_chunks == []
