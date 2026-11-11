"""Tests for End User story #2: asking natural-language questions.

Gemini is mocked everywhere, so these run offline and cost nothing:
    python manage.py test chat
"""
from types import SimpleNamespace
from unittest import mock

import httpx2
from django.test import TestCase, override_settings
from google.genai import errors as genai_errors

from .models import Message
from .rag import answer
from .rag.query import QueryPlan
from .rag.retrieval import reload_corpus, retrieve, tokenize


def make_plan(category='on_topic', queries=None, standalone='q', crisis=False):
    return QueryPlan(
        standalone_question=standalone,
        search_queries=queries or ['kerr county alert phones'],
        category=category,
        crisis=crisis,
    )


def connection_error():
    return httpx2.ConnectError('network down')


class FakeClient:
    """Stands in for genai.Client(); records what the pipeline sends."""

    def __init__(self, plan=None, answer_text='Here is what the sources say.', error=None):
        self.plan_calls, self.answer_calls = [], []
        self.plan, self.answer_text, self.error = plan or make_plan(), answer_text, error
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        if self.error:
            raise self.error
        if kwargs['config'].response_schema is not None:  # the planner step
            self.plan_calls.append(kwargs)
            return SimpleNamespace(parsed=self.plan, text=None)
        self.answer_calls.append(kwargs)
        return SimpleNamespace(parsed=None, text=self.answer_text)


def last_text(call):
    return call['contents'][-1].parts[0].text


def patch_client(client):
    return mock.patch('chat.rag.query.get_client', return_value=client), \
        mock.patch('chat.rag.generate.get_client', return_value=client)


class PatchedClientMixin:
    def use_client(self, client):
        for patcher in patch_client(client):
            patcher.start()
            self.addCleanup(patcher.stop)
        return client


class RetrievalTests(TestCase):
    def setUp(self):
        reload_corpus()

    def test_finds_relevant_english_article(self):
        chunks = retrieve(['Kerr County emergency alert cellphone'])
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].doc_id, 'kerr-county-alert-system')

    def test_spanish_query_finds_spanish_article(self):
        chunks = retrieve(['alerta teléfonos inundaciones Valencia'])
        self.assertIn('valencia-alerta-cronologia', [c.doc_id for c in chunks])

    def test_accents_are_ignored(self):
        self.assertEqual(tokenize('Cronología alerta'), tokenize('cronologia ALERTA'))

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(retrieve(['basketball playoff scores']), [])


class PipelineTests(PatchedClientMixin, TestCase):
    def setUp(self):
        reload_corpus()

    def test_on_topic_question_gets_grounded_answer_with_sources(self):
        client = self.use_client(FakeClient(plan=make_plan(
            queries=['Kerr County alert cellphones', 'alerta teléfonos Kerr'],
            standalone='Did Kerr County send emergency alerts to phones?',
        )))
        result = answer('did they send phone alerts in kerr county')

        self.assertEqual(result.category, 'on_topic')
        self.assertEqual(result.text, 'Here is what the sources say.')
        self.assertEqual(result.sources[0]['source'], 'Washington Post')
        # The retrieved passage is actually given to Gemini.
        prompt = last_text(client.answer_calls[0])
        self.assertIn('far-reaching alert system', prompt)
        self.assertIn('Did Kerr County send emergency alerts to phones?', prompt)

    def test_follow_up_question_passes_history_to_planner(self):
        client = self.use_client(FakeClient(plan=make_plan(queries=['Valencia PTSD'])))
        history = [
            {'role': 'user', 'content': 'How common is PTSD after the Kerr County floods?'},
            {'role': 'assistant', 'content': 'Adult PTSD is projected to more than triple.'},
        ]
        answer('what about in Valencia?', history)

        planner_prompt = client.plan_calls[0]['contents']
        self.assertIn('How common is PTSD after the Kerr County floods?', planner_prompt)
        self.assertIn('what about in Valencia?', planner_prompt)
        # History is also sent to the answer step as real conversation turns.
        self.assertEqual(client.answer_calls[0]['contents'][0].role, 'user')

    def test_history_never_starts_with_bot_turn(self):
        client = self.use_client(FakeClient(plan=make_plan(queries=['Valencia rain panic'])))
        answer('why do people panic?', [{'role': 'assistant', 'content': 'Hi!'}])
        self.assertEqual(client.answer_calls[0]['contents'][0].role, 'user')

    def test_empty_question_is_rejected_without_api_call(self):
        client = self.use_client(FakeClient())
        result = answer('   ')
        self.assertEqual(result.category, 'invalid')
        self.assertEqual(client.plan_calls, [])

    @override_settings(CHAT_MAX_QUESTION_CHARS=20)
    def test_long_question_is_rejected(self):
        self.use_client(FakeClient())
        result = answer('x' * 21)
        self.assertEqual(result.category, 'invalid')
        self.assertIn('20 characters', result.text)

    def test_off_topic_question_is_redirected(self):
        client = self.use_client(FakeClient(plan=make_plan(category='off_topic')))
        result = answer('who won the basketball game?')
        self.assertEqual(result.category, 'off_topic')
        self.assertEqual(client.answer_calls, [])

    def test_greeting_gets_intro(self):
        self.use_client(FakeClient(plan=make_plan(category='greeting')))
        result = answer('hello')
        self.assertEqual(result.category, 'greeting')
        self.assertIn('FloodAid', result.text)

    def test_no_matching_passages(self):
        client = self.use_client(FakeClient(plan=make_plan(
            queries=['tornado shelter oklahoma'], standalone='tornado shelter oklahoma')))
        result = answer('where is a tornado shelter in oklahoma')
        self.assertEqual(result.category, 'no_match')
        self.assertEqual(client.answer_calls, [])

    def test_crisis_message_shows_988(self):
        self.use_client(FakeClient(plan=make_plan(crisis=True, queries=['flood mental health'])))
        result = answer("I can't go on after the flood")
        self.assertIn('988', result.text)

    def test_rate_limit_is_reported(self):
        self.use_client(FakeClient(error=genai_errors.ClientError(
            429, {'error': {'message': 'Resource exhausted', 'status': 'RESOURCE_EXHAUSTED'}})))
        result = answer('Did Kerr County send alerts?')
        self.assertEqual(result.error, 'rate_limit')

    def test_blocked_answer_returns_friendly_error(self):
        self.use_client(FakeClient(answer_text=None))
        result = answer('Did Kerr County send alerts?')
        self.assertEqual(result.category, 'error')

    def test_crisis_keywords_show_988_even_if_model_misses_it(self):
        self.use_client(FakeClient(plan=make_plan(crisis=False, queries=['flood mental health'])))
        result = answer('since the flood I want to die')
        self.assertIn('988', result.text)

    def test_api_failure_returns_friendly_error(self):
        self.use_client(FakeClient(error=connection_error()))
        result = answer('Did Kerr County send alerts?')
        self.assertEqual(result.category, 'error')
        self.assertEqual(result.error, 'connection')
        self.assertIn('try again', result.text)


class MissingKeyTests(TestCase):
    @mock.patch.dict('os.environ', {'GEMINI_API_KEY': '', 'GOOGLE_API_KEY': ''})
    def test_missing_api_key_returns_friendly_error_not_crash(self):
        result = answer('Did Kerr County send alerts?')
        self.assertEqual(result.category, 'error')
        self.assertEqual(result.error, 'no_api_key')


class ChatViewTests(PatchedClientMixin, TestCase):
    def setUp(self):
        reload_corpus()

    def test_failed_answer_is_not_saved(self):
        self.use_client(FakeClient(error=connection_error()))
        data = self.client.post('/chat/ask/', {'q': 'Did Kerr County send alerts?'}).json()
        self.assertFalse(data['saved'])
        self.assertEqual(Message.objects.count(), 0)

    def test_ask_endpoint_returns_reply_and_saves_messages(self):
        self.use_client(FakeClient())
        response = self.client.post('/chat/ask/', {'q': 'Did Kerr County send alerts?'})
        data = response.json()
        self.assertEqual(data['reply'], 'Here is what the sources say.')
        self.assertTrue(data['saved'])
        self.assertEqual(
            list(Message.objects.values_list('role', flat=True)), ['user', 'bot'])

    def test_ask_endpoint_does_not_save_empty_input(self):
        self.use_client(FakeClient())
        data = self.client.post('/chat/ask/', {'q': ''}).json()
        self.assertFalse(data['saved'])
        self.assertEqual(Message.objects.count(), 0)

    def test_form_post_still_works_without_javascript(self):
        self.use_client(FakeClient())
        response = self.client.post('/chat/', {'q': 'Did Kerr County send alerts?'})
        self.assertRedirects(response, '/chat/')
        self.assertEqual(Message.objects.count(), 2)

    def test_empty_chat_shows_suggestions(self):
        response = self.client.get('/chat/')
        self.assertContains(response, 'Try asking')
