"""Step 2 of answering: find the passages most relevant to the question.

This is a dependency-free BM25 keyword retriever over the documents in settings.RAG_DATA_DIR.
It is a stand-in until the Developer stories (#5/#6 dataset + ingestion) land. To plug in
their store, keep the `retrieve(queries, k) -> list[Chunk]` signature and swap `load_corpus()`.

Document file format (.md or .txt), a few header lines, a blank line, then the body:

    title: Kerr County did not use its most far-reaching alert system
    source: Washington Post
    url: https://...
    language: en

    Body text...
"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from django.conf import settings

CHUNK_CHARS = 900  # target size of one passage

STOPWORDS = set(
    # English
    'a an and are as at be but by can do does for from had has have how i if in into is it its me my '
    'no not of on or our so that the their them there these they this to was we were what when where '
    'which who why will with you your about after before after should would could'.split()
    # Spanish
    + 'a al como con de del el en es esta este hay la las lo los mas no o para pero por que se si su '
    'sus un una y ya'.split()
)


@dataclass
class Chunk:
    doc_id: str
    title: str
    source: str
    url: str
    language: str
    text: str
    tokens: list = field(default_factory=list, repr=False)

    def citation(self):
        return {'title': self.title, 'source': self.source, 'url': self.url}


def tokenize(text):
    # Lowercase and strip accents so "evacuación" matches "evacuacion".
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r'[a-z0-9]+', text) if t not in STOPWORDS and len(t) > 1]


def _parse_document(path):
    raw = path.read_text(encoding='utf-8')
    header, _, body = raw.partition('\n\n')
    meta = {}
    for line in header.splitlines():
        key, sep, value = line.partition(':')
        if sep:
            meta[key.strip().lower()] = value.strip()
    if 'title' not in meta:  # no header block: whole file is body
        meta, body = {}, raw
    return meta, body.strip()


def _split(body):
    """Group paragraphs into passages of roughly CHUNK_CHARS characters."""
    passages, current = [], ''
    for para in (p.strip() for p in body.split('\n\n')):
        if not para:
            continue
        if current and len(current) + len(para) > CHUNK_CHARS:
            passages.append(current)
            current = para
        else:
            current = f'{current}\n\n{para}' if current else para
    if current:
        passages.append(current)
    return passages


@lru_cache(maxsize=1)
def load_corpus():
    chunks = []
    data_dir = Path(settings.RAG_DATA_DIR)
    for path in sorted(data_dir.glob('*')):
        if path.suffix.lower() not in ('.md', '.txt') or path.name.lower() == 'readme.md':
            continue
        meta, body = _parse_document(path)
        for passage in _split(body):
            chunk = Chunk(
                doc_id=path.stem,
                title=meta.get('title', path.stem),
                source=meta.get('source', ''),
                url=meta.get('url', ''),
                language=meta.get('language', 'en'),
                text=passage,
            )
            # Title words count toward matching too.
            chunk.tokens = tokenize(f'{chunk.title} {passage}')
            chunks.append(chunk)
    return chunks


def reload_corpus():
    """Drop the cached corpus so edited data files are picked up (hook for Admin story #11)."""
    load_corpus.cache_clear()
    _index.cache_clear()


@lru_cache(maxsize=1)
def _index():
    chunks = load_corpus()
    doc_freq = Counter()
    for chunk in chunks:
        doc_freq.update(set(chunk.tokens))
    avg_len = sum(len(c.tokens) for c in chunks) / len(chunks) if chunks else 0
    return chunks, doc_freq, avg_len


def _bm25(query_tokens, chunk, doc_freq, n_docs, avg_len, k1=1.5, b=0.75):
    counts = Counter(chunk.tokens)
    length = len(chunk.tokens)
    score = 0.0
    for term in set(query_tokens):
        tf = counts.get(term)
        if not tf:
            continue
        idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / (avg_len or 1)))
    return score


def retrieve(queries, k=None):
    """Return up to k chunks that best match any of the queries, best first.

    Each chunk's score is its best score across the queries, so an English query and
    its Spanish translation can each pull in passages from documents in that language.
    """
    k = k or settings.RAG_TOP_K
    if isinstance(queries, str):
        queries = [queries]
    chunks, doc_freq, avg_len = _index()
    if not chunks:
        return []
    scored = []
    for chunk in chunks:
        best = max(
            _bm25(tokenize(q), chunk, doc_freq, len(chunks), avg_len) for q in queries
        )
        if best > 0:
            scored.append((best, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]
