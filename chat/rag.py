"""
Everything the chatbot needs to keep and query its knowledge dataset.

    index_document(doc)       -> (re)chunk and embed one document
    sync_directory(path, ...) -> load a folder of .md/.txt files into the database
    retrieve(query, k)        -> best-matching chunks for a question

Settings (all optional):
    RAG_KNOWLEDGE_DIR    folder the sync command reads (default: BASE_DIR / "knowledge")
    RAG_EMBEDDER         dotted path to a function list[str] -> list[list[float]]
                         (default: this module's hashing_embed, no extra dependencies)
    RAG_CHUNK_SIZE       max characters per chunk (default 800)
    RAG_CHUNK_MIN_SIZE   paragraphs shorter than this are merged with the next (default 120)
    RAG_REVIEW_DAYS      days after last_reviewed before a document is flagged stale (default 180)
"""
import datetime
import hashlib
import math
import re
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone
from django.utils.module_loading import import_string

SUPPORTED_EXTENSIONS = {'.md', '.markdown', '.txt'}


# ---------------------------------------------------------------- embeddings

HASH_DIMENSIONS = 2048
_TOKEN_RE = re.compile(r'[a-z0-9]+')
# Common words that carry no meaning for matching; without this they dominate short questions.
STOPWORDS = frozenset('''
a about after all also am an and any are as at be been before being but by can could did do does
doing don for from get got had has have he her here hers him his how i if in into is it its just
me might more most my nor now of off on once only or other our out over own same she
should so some such than that the their them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you
your yours yourself s t m d ll re ve
'''.split())


def hashing_embed(texts):
    """Dependency-free default embedder: hashed bag of words + bigrams, L2-normalised.

    Good enough for keyword-style matching. For real semantic search, point
    RAG_EMBEDDER at a function that calls a proper embedding model.
    """
    vectors = []
    for text in texts:
        # Crude plural folding so "refunds" matches "refund".
        tokens = [t[:-1] if len(t) > 3 and t.endswith('s') and not t.endswith('ss') else t
                  for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
        features = tokens + [f'{a}_{b}' for a, b in zip(tokens, tokens[1:])]
        vec = [0.0] * HASH_DIMENSIONS
        for feature in features:
            digest = hashlib.md5(feature.encode('utf-8')).digest()
            index = int.from_bytes(digest[:4], 'little') % HASH_DIMENSIONS
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        vectors.append(_normalise(vec))
    return vectors


def _normalise(vec):
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def embedder_name():
    return getattr(settings, 'RAG_EMBEDDER', f'{__name__}.hashing_embed')


def embed(texts):
    func = import_string(embedder_name())
    return [_normalise(list(v)) for v in func(list(texts))]


# ------------------------------------------------------------------ chunking

def chunk_text(text, size=None, min_size=None):
    """Split text into chunks on paragraph boundaries.

    Each paragraph becomes its own chunk, so the bot can quote a chunk as a complete
    answer. Paragraphs shorter than `min_size` are merged with the next one, and
    paragraphs longer than `size` are split at sentence boundaries.
    """
    size = size or getattr(settings, 'RAG_CHUNK_SIZE', 800)
    min_size = min_size if min_size is not None else getattr(settings, 'RAG_CHUNK_MIN_SIZE', 120)

    pieces = []
    for para in (p.strip() for p in re.split(r'\n\s*\n', text)):
        if not para:
            continue
        while len(para) > size:
            cut = max(para.rfind('. ', 0, size), para.rfind('? ', 0, size), para.rfind('! ', 0, size))
            cut = cut + 1 if cut > size // 3 else (para.rfind(' ', 0, size) if para.rfind(' ', 0, size) > 0 else size)
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)

    chunks, pending = [], ''
    for piece in pieces:
        combined = f'{pending}\n\n{piece}' if pending else piece
        if len(combined) < min_size or (pending and len(pending) < min_size and len(combined) <= size):
            pending = combined
            if len(pending) >= min_size:
                chunks.append(pending)
                pending = ''
            continue
        if pending:
            chunks.append(pending)
        if len(piece) < min_size:
            pending = piece
        else:
            chunks.append(piece)
            pending = ''
    if pending:
        if chunks and len(chunks[-1]) + len(pending) + 2 <= size:
            chunks[-1] = f'{chunks[-1]}\n\n{pending}'
        else:
            chunks.append(pending)
    return chunks


# ------------------------------------------------------------------ indexing

def index_document(doc):
    """Replace a document's chunks with freshly embedded ones."""
    from .models import KnowledgeChunk

    texts = chunk_text(doc.content)
    # Prefix the title so a chunk like "Returns take 5 days" still matches "refund policy".
    vectors = embed([f'{doc.title}\n\n{t}' for t in texts]) if texts else []

    with transaction.atomic():
        doc.chunks.all().delete()
        KnowledgeChunk.objects.bulk_create([
            KnowledgeChunk(document=doc, position=i, text=t, embedding=v)
            for i, (t, v) in enumerate(zip(texts, vectors))
        ])
        doc.indexed_hash = doc.content_hash
        doc.embedding_model = embedder_name()
        doc.indexed_at = timezone.now()
        doc.save(update_fields=['indexed_hash', 'embedding_model', 'indexed_at', 'updated_at'])
    return len(texts)


_FRONT_MATTER_RE = re.compile(r'\A---\s*\n(.*?)\n---\s*\n', re.DOTALL)
METADATA_FIELDS = ('title', 'publisher', 'source_url', 'last_reviewed', 'review_by')


def parse_file(path, text):
    """Split a knowledge file into (metadata dict, body).

    Files may start with a simple front-matter block:

        ---
        title: Mold cleanup after a flood
        publisher: CDC
        source_url: https://www.cdc.gov/...
        last_reviewed: 2026-11-01
        review_by: 2027-05-01        (optional)
        ---
    """
    meta = {}
    match = _FRONT_MATTER_RE.match(text)
    if match:
        for line in match.group(1).splitlines():
            if ':' not in line or line.lstrip().startswith('#'):
                continue
            key, value = line.split(':', 1)
            key, value = key.strip().lower(), value.strip().strip('"\'')
            if key not in METADATA_FIELDS or not value:
                continue
            if key in ('last_reviewed', 'review_by'):
                try:
                    value = datetime.date.fromisoformat(value)
                except ValueError:
                    raise ValueError(f'{path.name}: {key} must be a date like 2026-11-01, got "{value}"')
            meta[key] = value
        text = text[match.end():]

    body = text.strip()
    if 'title' not in meta:
        first = body.splitlines()[0].strip() if body else ''
        meta['title'] = first[2:].strip() if first.startswith('# ') else \
            path.stem.replace('-', ' ').replace('_', ' ').strip().capitalize()
    meta.setdefault('publisher', '')
    meta.setdefault('source_url', '')
    meta.setdefault('last_reviewed', None)
    meta.setdefault('review_by', None)
    if meta['last_reviewed'] and not meta['review_by']:
        meta['review_by'] = meta['last_reviewed'] + datetime.timedelta(days=getattr(settings, 'RAG_REVIEW_DAYS', 180))
    return meta, body


def sync_directory(directory=None, prune=False, force=False, dry_run=False):
    """Make the database match the files in `directory`.

    - new files            -> created and indexed
    - changed files        -> updated (and re-indexed if the text changed)
    - unchanged files      -> skipped (unless force=True or the embedder changed)
    - files that vanished  -> deactivated, or deleted if prune=True
    - files starting with "_" (e.g. _TEMPLATE.md) are ignored
    Manual (admin-created) documents are never modified, but are checked for staleness.
    Returns a dict of lists of sources, keyed by what happened to them; 'stale' lists
    active documents that are past their review date or have never been reviewed.
    """
    from .models import KnowledgeDocument

    directory = Path(directory or getattr(settings, 'RAG_KNOWLEDGE_DIR', Path(settings.BASE_DIR) / 'knowledge'))
    if not directory.is_dir():
        raise FileNotFoundError(f'Knowledge directory not found: {directory}')

    report = {key: [] for key in
              ('created', 'updated', 'reindexed', 'unchanged', 'deactivated', 'deleted', 'stale')}
    existing = {d.source: d for d in KnowledgeDocument.objects.filter(origin='file')}
    seen = set()

    for path in sorted(directory.rglob('*')):
        if (not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS
                or path.name.startswith(('_', '.'))):
            continue
        source = path.relative_to(directory).as_posix()
        seen.add(source)
        meta, body = parse_file(path, path.read_text(encoding='utf-8'))
        doc = existing.get(source)

        if doc is None:
            if KnowledgeDocument.objects.filter(source=source).exists():
                raise ValueError(f'"{source}" already exists as a manual document; rename one of them.')
            report['created'].append(source)
            if not dry_run:
                doc = KnowledgeDocument.objects.create(source=source, origin='file', content=body, **meta)
                index_document(doc)
            continue

        text_changed = doc.content_hash != KnowledgeDocument.compute_hash(meta['title'], body)
        meta_changed = any(getattr(doc, f) != meta[f] for f in METADATA_FIELDS if f != 'title')
        if text_changed or meta_changed or not doc.is_active:
            report['updated'].append(source)
            if not dry_run:
                for field, value in meta.items():
                    setattr(doc, field, value)
                doc.content, doc.is_active = body, True
                doc.save()
                if doc.needs_reindex or force:
                    index_document(doc)
        elif force or doc.needs_reindex:
            report['reindexed'].append(source)
            if not dry_run:
                index_document(doc)
        else:
            report['unchanged'].append(source)

    for source, doc in existing.items():
        if source in seen:
            continue
        if prune:
            report['deleted'].append(source)
            if not dry_run:
                doc.delete()
        elif doc.is_active:
            report['deactivated'].append(source)
            if not dry_run:
                doc.is_active = False
                doc.save(update_fields=['is_active', 'updated_at'])

    if not dry_run:
        report['stale'] = [d.source for d in KnowledgeDocument.objects.filter(is_active=True) if d.is_stale]
    return report


# ----------------------------------------------------------------- retrieval

def retrieve(query, k=4, min_score=0.0):
    """Return up to k (score, chunk) pairs from active documents, best first.

    Scores are cosine similarity. This scans every chunk in Python, which is fine
    for a few thousand chunks; beyond that, move embeddings into pgvector or a vector DB.
    """
    from .models import KnowledgeChunk

    if not query.strip():
        return []
    [q] = embed([query])
    chunks = (KnowledgeChunk.objects
              .filter(document__is_active=True, document__embedding_model=embedder_name())
              .select_related('document'))
    scored = []
    for chunk in chunks:
        if len(chunk.embedding) != len(q):
            continue
        score = sum(a * b for a, b in zip(q, chunk.embedding))
        if score > min_score:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def build_context(query, k=4):
    """Format retrieved chunks as a block of text to put in the LLM prompt."""
    return '\n\n---\n\n'.join(
        f'[Source: {chunk.document.citation()}]\n{chunk.text}' for _, chunk in retrieve(query, k)
    )