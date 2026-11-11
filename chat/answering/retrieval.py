"""Step 2 of answering: find the passages most relevant to the question.

Searches the knowledge dataset (KnowledgeDocument / KnowledgeChunk) through chat.rag.retrieve,
the Developer stories' search. The question-understanding step produces several search
queries (a rewritten question plus keyword variants), so this runs each one and keeps
every chunk's best score.
"""
from dataclasses import dataclass

from django.conf import settings

from .. import rag

# Below this similarity a match is probably noise, so the bot admits it doesn't know
# rather than offering unrelated health information.
MIN_RELEVANCE = 0.1


@dataclass
class Passage:
    chunk_id: int
    doc_id: int
    title: str
    publisher: str
    url: str
    citation: str
    is_stale: bool
    text: str
    score: float

    @classmethod
    def from_chunk(cls, chunk, score):
        doc = chunk.document
        return cls(
            chunk_id=chunk.pk,
            doc_id=doc.pk,
            title=doc.title,
            publisher=doc.publisher,
            url=doc.source_url,
            citation=doc.citation(),
            is_stale=doc.is_stale,
            text=chunk.text,
            score=score,
        )

    def source_info(self):
        return {'title': self.title, 'source': self.publisher, 'url': self.url, 'citation': self.citation}


def retrieve(queries, k=None, min_score=MIN_RELEVANCE):
    """Return up to k Passages that best match any of the queries, best first."""
    k = k or getattr(settings, 'RAG_TOP_K', 4)
    if isinstance(queries, str):
        queries = [queries]
    best = {}
    for query in queries:
        for score, chunk in rag.retrieve(query, k=k, min_score=min_score):
            if chunk.pk not in best or score > best[chunk.pk].score:
                best[chunk.pk] = Passage.from_chunk(chunk, score)
    return sorted(best.values(), key=lambda p: p.score, reverse=True)[:k]
