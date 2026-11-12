import datetime
import tempfile
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx2
from django.core.management import call_command
from django.test import TestCase, override_settings
from google.genai import errors as genai_errors

from .answering import answer
from .answering import retrieval as answering_retrieval
from .answering.query import QueryPlan
from .models import KnowledgeChunk, KnowledgeDocument, Message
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

# ===================================================================================
# End User story #2: asking natural-language questions (chat/answering/).
# Gemini is mocked everywhere, so these run offline and cost nothing.
# ===================================================================================

def make_plan(category='on_topic', queries=None, standalone='q', crisis=False):
    return QueryPlan(
        standalone_question=standalone,
        search_queries=queries or ['mold cleanup protective gear'],
        category=category,
        crisis=crisis,
    )


class FakeGemini:
    """Stands in for genai.Client(); records what the pipeline sends."""

    def __init__(self, plan=None, answer_text='Here is what the sources say.', error=None):
        self.plan_calls, self.answer_calls = [], []
        self.plan, self.answer_text, self.error = plan or make_plan(), answer_text, error
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        if self.error:
            raise self.error
        if kwargs['config'].response_schema is not None:  # the question-planning step
            self.plan_calls.append(kwargs)
            return SimpleNamespace(parsed=self.plan, text=None)
        self.answer_calls.append(kwargs)
        return SimpleNamespace(parsed=None, text=self.answer_text)


def last_text(call):
    return call['contents'][-1].parts[0].text


class AnsweringTestCase(TestCase):
    """Small dataset plus a helper to swap in a fake Gemini client."""

    def setUp(self):
        for source, title, publisher, content, reviewed in [
            ('mold.md', 'Mold cleanup after a flood', 'CDC',
             'Wear an N95 respirator, gloves and goggles when cleaning up mold. '
             'Dry everything within 24 to 48 hours.', datetime.date.today()),
            ('well.md', 'Well water after a flood', 'Georgia EPD',
             'If your private well was flooded, do not drink the water until it has been '
             'disinfected and tested.', datetime.date.today()),
            ('stress.md', 'How floods affect mental health', 'SAMHSA',
             'Feeling anxious, sad or having trouble sleeping after a flood is a common reaction.',
             datetime.date(2020, 1, 1)),  # stale on purpose
        ]:
            index_document(KnowledgeDocument.objects.create(
                source=source, title=title, publisher=publisher, content=content,
                last_reviewed=reviewed))

    def use_gemini(self, client):
        for target in ('chat.answering.query.get_client', 'chat.answering.generate.get_client'):
            patcher = mock.patch(target, return_value=client)
            patcher.start()
            self.addCleanup(patcher.stop)
        return client


class AnsweringRetrievalTests(AnsweringTestCase):
    def test_best_match_from_dataset(self):
        passages = answering_retrieval.retrieve(['mold cleanup respirator'])
        self.assertEqual(passages[0].publisher, 'CDC')

    def test_multiple_queries_merge_results(self):
        passages = answering_retrieval.retrieve(['mold cleanup', 'well water disinfected'])
        self.assertEqual({p.publisher for p in passages} >= {'CDC', 'Georgia EPD'}, True)

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(answering_retrieval.retrieve(['basketball playoff scores']), [])


class AnsweringPipelineTests(AnsweringTestCase):
    def test_on_topic_question_gets_answer_with_sources(self):
        client = self.use_gemini(FakeGemini(plan=make_plan(
            queries=['mold cleanup respirator'], standalone='How do I clean up mold safely?')))
        result = answer('how do i clean mold')

        self.assertEqual(result.category, 'on_topic')
        self.assertEqual(result.text, 'Here is what the sources say.')
        self.assertEqual(result.sources[0]['source'], 'CDC')
        # The retrieved passage is actually given to Gemini.
        prompt = last_text(client.answer_calls[0])
        self.assertIn('N95 respirator', prompt)
        self.assertIn('how do i clean mold', prompt)
        self.assertEqual(client.plan_calls, [])
        self.assertEqual(len(client.answer_calls), 1)

    def test_follow_up_passes_history_to_answer_without_planner(self):
        client = self.use_gemini(FakeGemini(plan=make_plan(queries=['well water disinfected'])))
        history = [
            {'role': 'user', 'content': 'How do I clean up mold?'},
            {'role': 'assistant', 'content': 'Wear an N95 respirator.'},
        ]
        answer('what about my well?', history)

        self.assertEqual(client.plan_calls, [])
        contents = client.answer_calls[0]['contents']
        self.assertIn('How do I clean up mold?', contents[0].parts[0].text)
        self.assertIn('what about my well?', contents[-1].parts[0].text)
        self.assertEqual(client.answer_calls[0]['contents'][0].role, 'user')

    def test_history_never_starts_with_bot_turn(self):
        client = self.use_gemini(FakeGemini(plan=make_plan(queries=['mold cleanup'])))
        answer('how do I clean mold?', [{'role': 'assistant', 'content': 'Hi!'}])
        self.assertEqual(client.answer_calls[0]['contents'][0].role, 'user')

    def test_empty_question_is_rejected_without_api_call(self):
        client = self.use_gemini(FakeGemini())
        result = answer('   ')
        self.assertEqual(result.category, 'invalid')
        self.assertEqual(client.plan_calls, [])

    @override_settings(CHAT_MAX_QUESTION_CHARS=20)
    def test_long_question_is_rejected(self):
        self.use_gemini(FakeGemini())
        result = answer('x' * 21)
        self.assertEqual(result.category, 'invalid')
        self.assertIn('20 characters', result.text)

    def test_question_without_dataset_match_can_use_general_knowledge(self):
        client = self.use_gemini(FakeGemini(plan=make_plan(category='off_topic')))
        result = answer('who won the basketball game?')
        self.assertEqual(result.category, 'on_topic')
        self.assertEqual(len(client.answer_calls), 1)
        self.assertEqual(result.sources, [])

    def test_greeting_gets_intro(self):
        self.use_gemini(FakeGemini(plan=make_plan(category='greeting')))
        result = answer('hello')
        self.assertEqual(result.category, 'greeting')
        self.assertIn('FloodAid', result.text)

    def test_no_matching_passages_still_calls_gemini_without_false_citations(self):
        client = self.use_gemini(FakeGemini(plan=make_plan(
            queries=['tornado shelter oklahoma'], standalone='tornado shelter oklahoma')))
        result = answer('where is a tornado shelter in oklahoma')
        self.assertEqual(result.category, 'on_topic')
        self.assertEqual(result.text, 'Here is what the sources say.')
        self.assertEqual(result.sources, [])
        self.assertEqual(len(client.answer_calls), 1)
        self.assertIn('<sources>\n\n</sources>', last_text(client.answer_calls[0]))

    def test_crisis_keywords_skip_gemini_entirely(self):
        client = self.use_gemini(FakeGemini())
        result = answer("since the flood I don't want to live anymore")
        self.assertEqual(result.category, 'crisis')
        self.assertEqual(result.text, CRISIS_RESPONSE)
        self.assertEqual(client.plan_calls, [])

    def test_crisis_detection_is_local(self):
        client = self.use_gemini(FakeGemini())
        result = answer('I am thinking about suicide')
        self.assertEqual(result.text, CRISIS_RESPONSE)
        self.assertEqual(client.plan_calls, [])
        self.assertEqual(client.answer_calls, [])

    def test_stale_source_adds_warning(self):
        self.use_gemini(FakeGemini(plan=make_plan(queries=['anxious trouble sleeping after flood'])))
        result = answer("I can't sleep since the flood")
        self.assertIn('may be out of date', result.text)

    def test_gemini_failure_falls_back_to_quoting_dataset(self):
        self.use_gemini(FakeGemini(error=httpx2.ConnectError('network down')))
        result = answer('how do I clean up mold')
        self.assertEqual(result.category, 'fallback')
        self.assertEqual(result.error, 'connection')
        self.assertIn('N95', result.text)
        self.assertIn('Source: CDC', result.text)

    def test_rate_limit_is_reported(self):
        self.use_gemini(FakeGemini(error=genai_errors.ClientError(
            429, {'error': {'message': 'Resource exhausted', 'status': 'RESOURCE_EXHAUSTED'}})))
        result = answer('how do I clean up mold')
        self.assertEqual(result.error, 'rate_limit')

    def test_blocked_answer_falls_back(self):
        self.use_gemini(FakeGemini(answer_text=None, plan=make_plan(queries=['mold cleanup'])))
        result = answer('how do I clean up mold')
        self.assertEqual(result.category, 'fallback')

    @mock.patch.dict('os.environ', {'GEMINI_API_KEY': '', 'GOOGLE_API_KEY': ''})
    def test_missing_api_key_falls_back_instead_of_crashing(self):
        result = answer('how do I clean up mold')
        self.assertEqual(result.error, 'no_api_key')
        self.assertIn('N95', result.text)


class ChatViewTests(AnsweringTestCase):
    def test_ask_endpoint_returns_reply_and_saves_messages(self):
        self.use_gemini(FakeGemini(plan=make_plan(queries=['mold cleanup'])))
        data = self.client.post('/chat/ask/', {'q': 'How do I clean up mold?'}).json()
        self.assertEqual(data['reply'], 'Here is what the sources say.')
        self.assertTrue(data['saved'])
        self.assertEqual(data['sources'][0]['source'], 'CDC')
        self.assertEqual(list(Message.objects.values_list('role', flat=True)), ['user', 'bot'])

    def test_ask_endpoint_does_not_save_empty_input(self):
        self.use_gemini(FakeGemini())
        data = self.client.post('/chat/ask/', {'q': ''}).json()
        self.assertFalse(data['saved'])
        self.assertEqual(Message.objects.count(), 0)

    def test_form_post_still_works_without_javascript(self):
        self.use_gemini(FakeGemini(plan=make_plan(queries=['mold cleanup'])))
        response = self.client.post('/chat/', {'q': 'How do I clean up mold?'})
        self.assertRedirects(response, '/chat/')
        self.assertEqual(Message.objects.count(), 2)

    def test_empty_chat_shows_suggestions(self):
        response = self.client.get('/chat/')
        self.assertContains(response, 'Try asking')
