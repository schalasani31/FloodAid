import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import ChatRequestLog, KnowledgeChunk, KnowledgeDocument
from .rag import index_document


class AdminStoryTests(TestCase):

    def setUp(self):
        User = get_user_model()
        self.staff = User.objects.create_user(
            username='stafftest',
            password='test-password',
            is_staff=True,
        )
        self.visitor = User.objects.create_user(
            username='visitor',
            password='test-password',
        )
        self.dashboard = reverse('chat.admin_dashboard')
        self.knowledge = reverse('chat.admin_knowledge')

    def test_dashboard_requires_staff(self):
        self.assertEqual(self.client.get(self.dashboard).status_code, 302)

        self.client.force_login(self.visitor)
        self.assertEqual(self.client.get(self.dashboard).status_code, 302)

        self.client.force_login(self.staff)
        self.assertEqual(self.client.get(self.dashboard).status_code, 200)

    def test_chatbot_request_is_logged(self):
        result = SimpleNamespace(
            text='Flood recovery advice',
            category='on_topic',
            sources=[],
            latency_ms=150,
            error=None,
        )

        with patch('chat.views.answer', return_value=result):
            response = self.client.post(
                reverse('chat.ask'),
                {'q': 'How do I recover from a flood?'},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(ChatRequestLog.objects.count(), 1)

        log = ChatRequestLog.objects.get()
        self.assertEqual(log.latency_ms, 150)
        self.assertFalse(log.failed)

    def test_failures_appear_in_metrics(self):
        result = SimpleNamespace(
            text='Fallback answer',
            category='fallback',
            sources=[],
            latency_ms=250,
            error='rate_limit',
        )

        with patch('chat.views.answer', return_value=result):
            self.client.post(
                reverse('chat.ask'),
                {'q': 'Is flood water safe?'},
            )

        self.client.force_login(self.staff)
        response = self.client.get(self.dashboard)

        self.assertEqual(response.context['failure_count'], 1)
        self.assertEqual(response.context['failure_rate'], 100)

    def test_clear_preserves_source_documents(self):
        doc = KnowledgeDocument.objects.create(
            source='manual-test',
            title='Flood Safety',
            content='Avoid contaminated flood water.',
        )
        index_document(doc)

        self.assertTrue(KnowledgeChunk.objects.exists())

        self.client.force_login(self.staff)

        self.assertEqual(
            self.client.get(self.knowledge).status_code,
            405,
        )

        self.client.post(
            self.knowledge,
            {'action': 'clear', 'confirm': 'clear'},
        )

        self.assertFalse(KnowledgeChunk.objects.exists())
        self.assertTrue(
            KnowledgeDocument.objects.filter(pk=doc.pk).exists()
        )

    def test_nonstaff_cannot_clear_knowledge(self):
        doc = KnowledgeDocument.objects.create(
            source='protected-test',
            title='Protected Data',
            content='This content must remain protected.',
        )
        index_document(doc)

        self.client.force_login(self.visitor)

        self.client.post(
            self.knowledge,
            {'action': 'clear', 'confirm': 'clear'},
        )

        self.assertTrue(KnowledgeChunk.objects.exists())

    def test_reload_restores_knowledge(self):
        self.client.force_login(self.staff)

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'safety.md').write_text(
                '# Flood Safety\n\nAvoid contaminated water.',
                encoding='utf-8',
            )

            with override_settings(RAG_KNOWLEDGE_DIR=directory):
                response = self.client.post(
                    self.knowledge,
                    {'action': 'reload'},
                )

            self.assertEqual(response.status_code, 302)
            self.assertTrue(
                KnowledgeDocument.objects.filter(
                    source='safety.md'
                ).exists()
            )
            self.assertTrue(
                KnowledgeChunk.objects.filter(
                    document__source='safety.md'
                ).exists()
            )
