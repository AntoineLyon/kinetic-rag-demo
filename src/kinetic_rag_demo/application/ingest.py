from kinetic_rag_demo.application.chunking import TextChunker
from kinetic_rag_demo.domain.ports import Embedder, VectorStore


class IngestDocumentsUseCase:
    """Orchestre le découpage, la vectorisation et le stockage d'un document."""

    def __init__(
        self,
        chunker: TextChunker,
        embedder: Embedder,
        vector_store: VectorStore,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store

    def execute(self, text: str, source: str, page: int | None = None) -> int:
        chunks = self._chunker.split(text=text, source=source, page=page)
        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        embeddings = self._embedder.embed(texts)
        self._vector_store.upsert(chunks=chunks, embeddings=embeddings)

        return len(chunks)
