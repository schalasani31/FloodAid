"""Developer-only web page ingestion, sharing the existing document indexer."""
import hashlib
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
from django.core.validators import URLValidator
from django.core.exceptions import ValidationError
from django.db import transaction

from .models import KnowledgeDocument
from .rag import index_document

MAX_PAGE_BYTES = 2 * 1024 * 1024


def ingest_url(url, title=None, publisher='', last_reviewed=None):
    """Fetch HTML, remove page chrome, and create/update one document per URL.

    Pages must return readable HTML; JavaScript-only sites and PDFs are not supported.
    Fetching a page does not mark it as reviewed by a person.
    """
    url = url.strip()
    try:
        URLValidator(schemes=['http', 'https'])(url)
    except ValidationError as exc:
        raise ValueError('Provide a valid http:// or https:// page URL.') from exc
    if len(url) > 500 or urlsplit(url).username or urlsplit(url).password:
        raise ValueError('URLs must be at most 500 characters and contain no credentials.')
    request = Request(url, headers={'User-Agent': 'FloodAid/1.0 (knowledge ingestion)'})
    with urlopen(request, timeout=20) as response:
        if response.headers.get_content_type() not in ('text/html', 'application/xhtml+xml'):
            raise ValueError('Only HTML web pages are supported; use sync_knowledge for text files.')
        raw = response.read(MAX_PAGE_BYTES + 1)
        if len(raw) > MAX_PAGE_BYTES:
            raise ValueError('Page is larger than the 2 MB ingestion limit.')
        html = raw.decode(response.headers.get_content_charset() or 'utf-8', errors='replace')

    soup = BeautifulSoup(html, 'html.parser')
    page_title = soup.title.get_text(' ', strip=True) if soup.title else urlsplit(url).hostname
    for element in soup(['script', 'style', 'nav', 'header', 'footer', 'noscript', 'svg', 'aside']):
        element.decompose()
    body = soup.find('main') or soup.find('article') or soup.body or soup
    content = '\n\n'.join(line.strip() for line in body.get_text('\n').splitlines() if line.strip())
    if not content:
        raise ValueError('Page contains no readable text.')
    final_title = title.strip() if title is not None else page_title
    if not final_title or len(final_title) > 255 or len(publisher) > 255:
        raise ValueError('Title and publisher must be at most 255 characters; title cannot be empty.')

    source = 'url:' + hashlib.sha256(url.encode()).hexdigest()
    with transaction.atomic():
        doc, created = KnowledgeDocument.objects.get_or_create(source=source, defaults={
            'origin': 'url', 'title': final_title, 'content': content, 'source_url': url})
        if doc.origin != 'url':
            raise ValueError('This source already belongs to a non-URL document.')
        doc.title, doc.content, doc.publisher = final_title, content, publisher
        doc.source_url, doc.is_active = url, True
        # Changed text needs another human review; do not silently retain the old date.
        if doc.content_hash != doc.compute_hash(final_title, content) or last_reviewed is not None:
            doc.last_reviewed, doc.review_by = last_reviewed, None
        doc.save()
        if doc.needs_reindex:
            index_document(doc)
    return doc, created
