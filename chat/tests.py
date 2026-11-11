import datetime
import tempfile
from io import StringIO
from pathlib import Path

from django.core.management import call_command
from django.test import TestCase, override_settings

from .models import KnowledgeChunk, KnowledgeDocument
from .rag import build_context, chunk_text, index_document, retrieve, sync_directory
from .safety import CRISIS_RESPONSE, is_crisis


class ChunkingTests(TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text('Hello world.', size=100), ['Hello world.'])

    def test_long_text_respects_size(self):
        text = '\n\n'.join(f'Paragraph {i} ' + 'word ' * 40 for i in range(20))
        chunks = chunk_text(text, size=300, min_size=50)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 300 for c in chunks))

    def test_empty_text(self):
        self.assertEqual(chunk_text('   '), [])

    def test_each_paragraph_is_a_whole_chunk(self):
        paras = [f'Paragraph {i} says something complete about topic {i}. ' * 3 for i in range(4)]
        chunks = chunk_text('\n\n'.join(paras), size=800, min_size=50)
        self.assertEqual(chunks, [p.strip() for p in paras])

    def test_short_paragraphs_are_merged(self):
        chunks = chunk_text('Short.\n\nAlso short.\n\n' + 'A long paragraph. ' * 20, size=800, min_size=100)
        self.assertEqual(len(chunks), 1)

    def test_long_paragraph_splits_at_sentences(self):
        chunks = chunk_text('This is one sentence. ' * 60, size=300, min_size=50)
        self.assertTrue(all(c.endswith('.') for c in chunks))


class SyncTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / 'faq').mkdir()
        (self.dir / 'faq' / 'shipping.md').write_text('# Shipping\n\nOrders ship within 2 business days.')
        (self.dir / 'returns.txt').write_text('Refunds are issued within 14 days of receiving the item.')
        (self.dir / 'ignored.pdf').write_text('not text')

    def tearDown(self):
        self.tmp.cleanup()

    def test_initial_sync_creates_and_indexes(self):
        report = sync_directory(self.dir)
        self.assertEqual(sorted(report['created']), ['faq/shipping.md', 'returns.txt'])
        doc = KnowledgeDocument.objects.get(source='faq/shipping.md')
        self.assertEqual(doc.title, 'Shipping')
        self.assertEqual(doc.origin, 'file')
        self.assertFalse(doc.needs_reindex)
        self.assertEqual(doc.chunks.count(), 1)

    def test_second_sync_skips_unchanged(self):
        sync_directory(self.dir)
        report = sync_directory(self.dir)
        self.assertEqual(len(report['unchanged']), 2)
        self.assertFalse(report['updated'])

    def test_edited_file_is_reindexed(self):
        sync_directory(self.dir)
        (self.dir / 'returns.txt').write_text('Refunds are now issued within 30 days.')
        report = sync_directory(self.dir)
        self.assertEqual(report['updated'], ['returns.txt'])
        chunk = KnowledgeChunk.objects.get(document__source='returns.txt')
        self.assertIn('30 days', chunk.text)

    def test_removed_file_is_deactivated_then_pruned(self):
        sync_directory(self.dir)
        (self.dir / 'returns.txt').unlink()
        self.assertEqual(sync_directory(self.dir)['deactivated'], ['returns.txt'])
        self.assertFalse(KnowledgeDocument.objects.get(source='returns.txt').is_active)
        self.assertEqual(sync_directory(self.dir, prune=True)['deleted'], ['returns.txt'])
        self.assertFalse(KnowledgeDocument.objects.filter(source='returns.txt').exists())

    def test_restored_file_is_reactivated(self):
        sync_directory(self.dir)
        content = (self.dir / 'returns.txt').read_text()
        (self.dir / 'returns.txt').unlink()
        sync_directory(self.dir)
        (self.dir / 'returns.txt').write_text(content)
        self.assertEqual(sync_directory(self.dir)['updated'], ['returns.txt'])
        self.assertTrue(KnowledgeDocument.objects.get(source='returns.txt').is_active)

    def test_manual_documents_are_left_alone(self):
        manual = KnowledgeDocument.objects.create(source='hours', title='Hours', content='Open 9 to 5.')
        sync_directory(self.dir, prune=True)
        manual.refresh_from_db()
        self.assertTrue(manual.is_active)

    def test_dry_run_writes_nothing(self):
        report = sync_directory(self.dir, dry_run=True)
        self.assertEqual(len(report['created']), 2)
        self.assertEqual(KnowledgeDocument.objects.count(), 0)

    def test_changing_embedder_triggers_reindex(self):
        sync_directory(self.dir)
        with override_settings(RAG_EMBEDDER=f'{__name__}.tiny_embed'):
            report = sync_directory(self.dir)
            self.assertEqual(len(report['reindexed']), 2)
            self.assertEqual(len(KnowledgeChunk.objects.first().embedding), 3)

    def test_management_command(self):
        out = StringIO()
        call_command('sync_knowledge', '--dir', str(self.dir), stdout=out)
        self.assertIn('2 created', out.getvalue())


def tiny_embed(texts):
    return [[1.0, float(len(t)), 0.5] for t in texts]


class RetrievalTests(TestCase):
    def setUp(self):
        for source, title, content in [
            ('shipping', 'Shipping', 'Orders ship within two business days by standard post.'),
            ('returns', 'Returns', 'You can return an item for a refund within 30 days.'),
            ('hours', 'Opening hours', 'The support desk is open Monday to Friday, 9am to 5pm.'),
        ]:
            index_document(KnowledgeDocument.objects.create(source=source, title=title, content=content))

    def test_best_match_first(self):
        results = retrieve('how do I get a refund for my return?', k=2)
        self.assertEqual(results[0][1].document.source, 'returns')

    def test_inactive_documents_are_excluded(self):
        KnowledgeDocument.objects.filter(source='returns').update(is_active=False)
        sources = [c.document.source for _, c in retrieve('refund return', k=3)]
        self.assertNotIn('returns', sources)

    def test_blank_query(self):
        self.assertEqual(retrieve('   '), [])


class BotReplyTests(TestCase):
    def test_answers_from_dataset(self):
        from .views import get_bot_reply
        index_document(KnowledgeDocument.objects.create(
            source='returns', title='Returns', content='You can return an item for a refund within 30 days.'))
        self.assertIn('30 days', get_bot_reply('Can I get a refund?'))

    def test_reply_reflects_updated_dataset(self):
        from .views import get_bot_reply
        doc = KnowledgeDocument.objects.create(source='returns', title='Returns', content='Refunds within 30 days.')
        index_document(doc)
        doc.content = 'Refunds within 60 days.'
        doc.save()
        index_document(doc)
        self.assertIn('60 days', get_bot_reply('refund'))

    def test_unknown_topic(self):
        from .views import NO_ANSWER, get_bot_reply
        self.assertEqual(get_bot_reply('What is the weather on Mars?'), NO_ANSWER)


class ProvenanceTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / 'mold.md').write_text(
            '---\n'
            'title: Mold cleanup after a flood\n'
            'publisher: CDC\n'
            'source_url: https://www.cdc.gov/mold\n'
            'last_reviewed: 2026-11-01\n'
            '---\n\n'
            'Wear an N95 respirator, gloves and goggles when cleaning up mold.\n')
        (self.dir / '_TEMPLATE.md').write_text('---\ntitle: Template\n---\nignore me')

    def tearDown(self):
        self.tmp.cleanup()

    def test_front_matter_is_stored_and_stripped(self):
        sync_directory(self.dir)
        doc = KnowledgeDocument.objects.get(source='mold.md')
        self.assertEqual(doc.title, 'Mold cleanup after a flood')
        self.assertEqual(doc.publisher, 'CDC')
        self.assertEqual(doc.last_reviewed, datetime.date(2026, 11, 1))
        self.assertEqual(doc.review_by, datetime.date(2026, 11, 1) + datetime.timedelta(days=180))
        self.assertNotIn('publisher:', doc.content)

    def test_underscore_files_are_ignored(self):
        sync_directory(self.dir)
        self.assertFalse(KnowledgeDocument.objects.filter(source='_TEMPLATE.md').exists())

    def test_resync_with_default_review_date_is_unchanged(self):
        sync_directory(self.dir)
        self.assertEqual(sync_directory(self.dir)['unchanged'], ['mold.md'])

    def test_metadata_only_change_updates_without_reembedding(self):
        sync_directory(self.dir)
        indexed_at = KnowledgeDocument.objects.get().indexed_at
        path = self.dir / 'mold.md'
        path.write_text(path.read_text().replace('2026-11-01', '2026-11-10'))
        self.assertEqual(sync_directory(self.dir)['updated'], ['mold.md'])
        doc = KnowledgeDocument.objects.get()
        self.assertEqual(doc.last_reviewed, datetime.date(2026, 11, 10))
        self.assertEqual(doc.indexed_at, indexed_at)

    def test_bad_date_is_reported(self):
        (self.dir / 'bad.md').write_text('---\nlast_reviewed: last week\n---\nText')
        with self.assertRaises(ValueError):
            sync_directory(self.dir)

    def test_stale_documents_are_reported(self):
        (self.dir / 'old.md').write_text('---\nlast_reviewed: 2020-01-01\n---\nOld shelter list.')
        (self.dir / 'unreviewed.md').write_text('No review date here.')
        stale = sync_directory(self.dir)['stale']
        self.assertIn('old.md', stale)
        self.assertIn('unreviewed.md', stale)

    def test_reply_cites_source(self):
        from .views import get_bot_reply
        sync_directory(self.dir)
        reply = get_bot_reply('how do I clean up mold')
        self.assertIn('N95', reply)
        self.assertIn('Source: CDC — https://www.cdc.gov/mold', reply)

    def test_stale_reply_carries_warning(self):
        from .views import get_bot_reply
        index_document(KnowledgeDocument.objects.create(
            source='shelters', title='Shelters', content='The high school gym is an open shelter.',
            last_reviewed=datetime.date(2020, 1, 1)))
        self.assertIn('may be out of date', get_bot_reply('where is an open shelter'))

    def test_build_context_includes_sources(self):
        sync_directory(self.dir)
        self.assertIn('[Source: CDC', build_context('mold cleanup'))


class CrisisTests(TestCase):
    def test_detects_crisis_language(self):
        for text in ['I want to kill myself', 'I feel like I can not go on', 'I cannot take this anymore', "I don't want to live anymore after losing everything",
                     'thinking about suicide', 'I keep hurting myself', "we'd be better off dead"]:
            self.assertTrue(is_crisis(text), text)

    def test_ordinary_questions_are_not_crisis(self):
        for text in ['Is the tap water safe to drink?', 'where can I find a therapist',
                     'how do I kill mold', 'my basement is dead quiet now']:
            self.assertFalse(is_crisis(text), text)

    def test_crisis_reply_ignores_dataset(self):
        from .views import get_bot_reply
        index_document(KnowledgeDocument.objects.create(
            source='suicide-myths', title='Suicide myths', content='Talking about suicide does not cause it.'))
        reply = get_bot_reply("I'm thinking about suicide")
        self.assertEqual(reply, CRISIS_RESPONSE)
        self.assertIn('988', reply)
        self.assertIn('1-800-985-5990', reply)

    def test_no_answer_points_to_help(self):
        from .views import get_bot_reply
        reply = get_bot_reply('What is the weather on Mars?')
        self.assertIn('211', reply)
        self.assertIn('1-800-985-5990', reply)