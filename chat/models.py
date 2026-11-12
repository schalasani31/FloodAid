import datetime
import hashlib

from django.conf import settings
from django.db import models


class Message(models.Model):
    # One chat bubble: either something the user sent or the bot's reply

    ROLE_CHOICES = [
        ('user', 'User'),
        ('bot', 'Bot'),
    ]

    # Ties messages to one visitor's browser session so each person only sees their own conversation.
    session_key = models.CharField(max_length=40, db_index=True)
    role = models.CharField(max_length=4, choices=ROLE_CHOICES)
    text = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['created_at', 'id']

    def __str__(self):
        return f'{self.role}: {self.text[:50]}'


class KnowledgeDocument(models.Model):
    # One document in the RAG dataset. Either synced from a file in RAG_KNOWLEDGE_DIR
    # (origin='file'), written in admin (origin='manual'), or scraped (origin='url').

    ORIGIN_CHOICES = [
        ('file', 'File'),
        ('manual', 'Manual'),
        ('url', 'Web page'),
    ]

    # For file documents this is the path relative to RAG_KNOWLEDGE_DIR, e.g. "faq/shipping.md".
    # For manual documents it's any unique label you choose.
    source = models.CharField(max_length=255, unique=True)
    origin = models.CharField(max_length=6, choices=ORIGIN_CHOICES, default='manual')
    title = models.CharField(max_length=255)
    content = models.TextField()
    # Inactive documents stay in the database but are never retrieved.
    is_active = models.BooleanField(default=True)

    # Provenance, so every answer can say where it came from and how current it is.
    # Health guidance and resource listings (hotlines, clinics, shelters) go out of date,
    # so each document carries a date by which someone must re-check it.
    publisher = models.CharField(max_length=255, blank=True, help_text='e.g. CDC, SAMHSA, County Health Dept.')
    source_url = models.URLField(max_length=500, blank=True)
    last_reviewed = models.DateField(null=True, blank=True, help_text='When someone last checked this against the source.')
    review_by = models.DateField(null=True, blank=True,
                                 help_text='Re-check by this date. Defaults to last_reviewed + RAG_REVIEW_DAYS.')

    # Bookkeeping so we only re-embed when something actually changed.
    content_hash = models.CharField(max_length=64, editable=False, blank=True)
    indexed_hash = models.CharField(max_length=64, editable=False, blank=True)
    embedding_model = models.CharField(max_length=100, editable=False, blank=True)
    indexed_at = models.DateTimeField(null=True, blank=True, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['source']

    def __str__(self):
        return self.title or self.source

    @staticmethod
    def compute_hash(title, content):
        return hashlib.sha256(f'{title}\n\n{content}'.encode('utf-8')).hexdigest()

    def save(self, *args, **kwargs):
        self.content_hash = self.compute_hash(self.title, self.content)
        if self.last_reviewed and not self.review_by:
            days = getattr(settings, 'RAG_REVIEW_DAYS', 180)
            self.review_by = self.last_reviewed + datetime.timedelta(days=days)
        super().save(*args, **kwargs)

    @property
    def is_stale(self):
        # Never reviewed, or past its review date.
        return self.review_by is None or self.review_by < datetime.date.today()

    def citation(self):
        parts = [self.publisher or self.title]
        if self.source_url:
            parts.append(self.source_url)
        if self.last_reviewed:
            d = self.last_reviewed  # built by hand: '%-d' isn't supported on Windows
            parts.append(f'last reviewed {d:%b} {d.day}, {d.year}')
        return ' — '.join(parts)

    @property
    def needs_reindex(self):
        from .rag import embedder_name
        return (
            self.indexed_hash != self.content_hash
            or self.embedding_model != embedder_name()
        )


class KnowledgeChunk(models.Model):
    # A retrievable slice of a document, with its embedding vector.

    document = models.ForeignKey(KnowledgeDocument, on_delete=models.CASCADE, related_name='chunks')
    position = models.PositiveIntegerField()
    text = models.TextField()
    embedding = models.JSONField()

    class Meta:
        ordering = ['document', 'position']
        constraints = [
            models.UniqueConstraint(fields=['document', 'position'], name='unique_chunk_position'),
        ]

    def __str__(self):
        return f'{self.document.source} #{self.position}'


class ChatRequestLog(models.Model):
    """Operational metrics for each chatbot request."""

    created_at = models.DateTimeField(
        auto_now_add=True,
        db_index=True,
    )
    latency_ms = models.PositiveIntegerField(default=0)
    category = models.CharField(max_length=32, blank=True)
    error_code = models.CharField(max_length=80, blank=True)

    class Meta:
        ordering = ['-created_at', '-id']

    @property
    def failed(self):
        return bool(self.error_code)
