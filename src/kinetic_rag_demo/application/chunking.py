from kinetic_rag_demo.domain.entities import DocumentChunk


class TextChunker:
    """Découpe un texte brut en DocumentChunk avec chevauchement."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size doit être strictement positif.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap ne peut pas être négatif.")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap doit être strictement inférieur à chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(
        self, text: str, source: str, page: int | None = None
    ) -> list[DocumentChunk]:
        cleaned_text = text.strip()
        if not cleaned_text:
            return []

        chunks: list[DocumentChunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        index = 0

        while start < len(cleaned_text):
            end = start + self.chunk_size
            content = cleaned_text[start:end].strip()

            if content:
                page_part = f"::p{page}" if page is not None else ""
                chunk_id = f"{source}{page_part}::c{index}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        source=source,
                        content=content,
                        page=page,
                    )
                )
                index += 1

            if end >= len(cleaned_text):
                break
            start += step

        return chunks
