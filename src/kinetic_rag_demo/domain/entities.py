from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    content: str
    page: int | None = None


@dataclass(frozen=True)
class SourceCitation:
    source: str
    excerpt: str
    score: float
    page: int | None = None


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    citations: tuple[SourceCitation, ...]
    is_grounded: bool


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
