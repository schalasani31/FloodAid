import json
from types import SimpleNamespace
from unittest import mock

import httpx2
from django.test import override_settings
from google.genai import types

from .answering.pipeline import RagResult, stream_answer
from .models import Message
from .tests import AnsweringTestCase, FakeGemini, make_plan


class StreamingTests(AnsweringTestCase):
    def setup_stream(self, chunks=None):
        client = self.use_gemini(FakeGemini(plan=make_plan(queries=['mold cleanup respirator'])))
        client.models.generate_content_stream = mock.Mock(return_value=iter(chunks or [
            SimpleNamespace(text='Wear ', candidates=[]),
            SimpleNamespace(text='an N95.', candidates=[]),
        ]))
        return client

    def test_actual_sdk_chunks_reach_caller_before_completion(self):
        client = self.setup_stream()
        events = stream_answer('how do I clean mold')
        self.assertEqual(next(events), {'type': 'delta', 'text': 'Wear '})
        self.assertEqual(next(events), {'type': 'delta', 'text': 'an N95.'})
        final = next(events)
        self.assertIsInstance(final, RagResult)
        self.assertEqual(final.text, 'Wear an N95.')
        self.assertEqual(client.plan_calls, [])
        self.assertEqual(client.answer_calls, [])
        client.models.generate_content_stream.assert_called_once()
        self.assertEqual(final.sources[0]['source'], 'CDC')
        self.assertIn('N95 respirator', client.models.generate_content_stream.call_args.kwargs['contents'][-1].parts[0].text)

    def test_endpoint_streams_then_saves_one_complete_reply(self):
        self.setup_stream()
        response = self.client.post('/chat/ask/stream/', {'q': 'how do I clean mold'})
        self.assertTrue(response.streaming)
        events = iter(response.streaming_content)
        self.assertEqual(json.loads(next(events)), {'type': 'start'})
        self.assertEqual(Message.objects.count(), 0)
        self.assertEqual(json.loads(next(events))['text'], 'Wear ')
        self.assertEqual(Message.objects.count(), 0)
        rest = [json.loads(line) for line in events]
        self.assertEqual(rest[-1]['type'], 'done')
        self.assertTrue(rest[-1]['saved'])
        self.assertEqual(list(Message.objects.values_list('text', flat=True)),
                         ['how do I clean mold', 'Wear an N95.'])

    def test_invalid_input_is_not_saved(self):
        client = self.setup_stream()
        response = self.client.post('/chat/ask/stream/', {'q': ''})
        events = [json.loads(line) for line in response.streaming_content]
        self.assertFalse(events[-1]['saved'])
        self.assertEqual(Message.objects.count(), 0)
        self.assertFalse(client.plan_calls)

    def test_midstream_network_failure_replaces_partial_with_sourced_fallback(self):
        client = self.setup_stream()
        def fail():
            yield SimpleNamespace(text='Unfinished answer', candidates=[])
            raise httpx2.ConnectError('connection lost')
        client.models.generate_content_stream.return_value = fail()
        events = list(stream_answer('how do I clean mold'))
        self.assertEqual(events[0]['text'], 'Unfinished answer')
        self.assertEqual(events[-1].category, 'fallback')
        self.assertIn('N95', events[-1].text)
        self.assertNotIn('Unfinished answer', events[-1].text)

    def test_safety_block_replaces_partial_reply(self):
        self.setup_stream(chunks=[SimpleNamespace(text='partial', candidates=[]),
            SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason=types.FinishReason.SAFETY)])])
        final = list(stream_answer('how do I clean mold'))[-1]
        self.assertEqual(final.error, 'empty_or_refused')
        self.assertNotIn('partial', final.text)

    def test_unexpected_failure_is_framed_and_not_saved(self):
        with mock.patch('chat.views.stream_answer', side_effect=RuntimeError('failure')):
            response = self.client.post('/chat/ask/stream/', {'q': 'how do I clean mold'})
            events = [json.loads(line) for line in response.streaming_content]
        self.assertEqual(events[-1]['type'], 'error')
        self.assertEqual(Message.objects.count(), 0)

    def test_stream_requires_post(self):
        self.assertEqual(self.client.get('/chat/ask/stream/').status_code, 405)

    def test_direct_question_is_used_for_retrieval(self):
        self.setup_stream()
        from .answering.retrieval import retrieve
        with mock.patch('chat.answering.pipeline.retrieve', wraps=retrieve) as search:
            list(stream_answer('  how do I clean mold  '))
        search.assert_called_once_with('how do I clean mold')

    def test_general_knowledge_answer_streams_without_retrieved_passages(self):
        self.setup_stream()
        with mock.patch('chat.answering.pipeline.retrieve', return_value=[]):
            events = list(stream_answer('A question missing from the dataset'))
        self.assertEqual(events[0]['type'], 'delta')
        self.assertEqual(events[-1].text, 'Wear an N95.')
        self.assertEqual(events[-1].sources, [])

    def test_missing_key_without_passages_retains_safe_fallback(self):
        from .answering.llm import MissingAPIKey
        with mock.patch('chat.answering.pipeline.retrieve', return_value=[]), \
             mock.patch('chat.answering.generate.get_client', side_effect=MissingAPIKey()):
            final = list(stream_answer('basketball results'))[-1]
        self.assertEqual(final.category, 'no_match')
        self.assertEqual(final.error, 'no_api_key')
        self.assertEqual(final.sources, [])
