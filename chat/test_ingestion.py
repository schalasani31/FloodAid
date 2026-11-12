import datetime
import tempfile
from email.message import Message
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase

from .ingestion import MAX_PAGE_BYTES, ingest_url
from .models import KnowledgeDocument
from .rag import index_document, retrieve, sync_directory


def html_response(html, content_type='text/html; charset=utf-8'):
    response = BytesIO(html.encode('utf-8'))
    response.headers = Message()
    response.headers['Content-Type'] = content_type
    return response


class WebIngestionTests(TestCase):
    url = 'https://example.org/flood-recovery'
    html = ('<html><head><title>Recovery guide</title></head><body>'
            '<nav>Menu links</nav><main><h1>Recovery</h1>'
            '<p>Wear protective gloves for flood cleanup.</p>'
            '<script>hidden code</script></main><footer>Copyright</footer></body></html>')

    def load(self, html=None, **kwargs):
        with patch('chat.ingestion.urlopen', return_value=html_response(html or self.html)):
            return ingest_url(self.url, **kwargs)

    def test_scrapes_indexes_and_preserves_citation(self):
        doc, created = self.load(publisher='Example Agency', last_reviewed=datetime.date.today())
        self.assertTrue(created)
        self.assertEqual(doc.origin, 'url')
        self.assertEqual(doc.title, 'Recovery guide')
        self.assertEqual(doc.source_url, self.url)
        self.assertIn('protective gloves', doc.content)
        for excluded in ['Menu links', 'hidden code', 'Copyright']:
            self.assertNotIn(excluded, doc.content)
        self.assertFalse(doc.is_stale)
        self.assertEqual(retrieve('protective gloves')[0][1].document.pk, doc.pk)

    def test_repeat_import_updates_without_duplicates(self):
        doc, _ = self.load(last_reviewed=datetime.date.today())
        old_indexed = doc.indexed_at
        same, created = self.load()
        self.assertFalse(created)
        self.assertEqual(same.indexed_at, old_indexed)
        changed, _ = self.load(self.html.replace('gloves', 'goggles'))
        self.assertEqual(KnowledgeDocument.objects.count(), 1)
        self.assertIn('goggles', changed.chunks.get().text)
        self.assertIsNone(changed.last_reviewed)
        self.assertTrue(changed.is_stale)

    def test_file_sync_does_not_remove_web_documents(self):
        doc, _ = self.load()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'water.txt').write_text('Flooded well water needs testing.')
            sync_directory(directory, prune=True)
        doc.refresh_from_db()
        self.assertTrue(doc.is_active)
        self.assertEqual(set(KnowledgeDocument.objects.values_list('origin', flat=True)), {'file', 'url'})

    def test_rejects_bad_urls_before_fetching(self):
        for url in ['file:///etc/passwd', 'ftp://example.org/a', 'not a URL',
                    'https://user:pass@example.org/page']:
            with self.subTest(url=url), patch('chat.ingestion.urlopen') as fetch:
                with self.assertRaises(ValueError):
                    ingest_url(url)
                fetch.assert_not_called()

    def test_bad_page_does_not_write_documents(self):
        for response in [html_response('<main></main>'),
                         html_response('pdf data', 'application/pdf'),
                         html_response('x' * (MAX_PAGE_BYTES + 1))]:
            with patch('chat.ingestion.urlopen', return_value=response):
                with self.assertRaises(ValueError):
                    ingest_url(self.url)
        self.assertEqual(KnowledgeDocument.objects.count(), 0)

    def test_command_and_friendly_errors(self):
        out = StringIO()
        with patch('chat.ingestion.urlopen', return_value=html_response(self.html)):
            call_command('ingest_url', self.url, '--publisher', 'Agency', stdout=out)
        self.assertIn('Created "Recovery guide"', out.getvalue())
        with self.assertRaises(CommandError):
            call_command('ingest_url', self.url, '--last-reviewed', 'yesterday')
        with patch('chat.ingestion.urlopen', side_effect=URLError('unreachable')):
            with self.assertRaisesMessage(CommandError, 'Could not ingest page'):
                call_command('ingest_url', self.url)


    def test_preconfigured_url_list(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'sources.json')
            path.write_text(json.dumps([{'url': self.url, 'publisher': 'Agency'}]))
            out = StringIO()
            with patch('chat.ingestion.urlopen', return_value=html_response(self.html)):
                call_command('ingest_urls', '--file', str(path), stdout=out)
            self.assertIn('1 imported, 0 failed', out.getvalue())
            self.assertEqual(KnowledgeDocument.objects.get().publisher, 'Agency')

    def test_preconfigured_list_keeps_successes_and_reports_failures(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'sources.json')
            path.write_text(json.dumps([{'url': self.url}, {'url': 'https://example.org/blocked'}]))
            with patch('chat.ingestion.urlopen', side_effect=[html_response(self.html), URLError('blocked')]):
                with self.assertRaisesMessage(CommandError, 'Successful imports were kept'):
                    call_command('ingest_urls', '--file', str(path), stdout=StringIO(), stderr=StringIO())
            self.assertEqual(KnowledgeDocument.objects.count(), 1)
