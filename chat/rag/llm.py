"""Shared Gemini client and helpers for the chatbot.

Uses Google's Gemini API free tier. Get a key at https://aistudio.google.com (no credit card)
and put it in .env as GEMINI_API_KEY.
"""
import os
from functools import lru_cache

from django.conf import settings
from google import genai
from google.genai import types


class MissingAPIKey(RuntimeError):
    """GEMINI_API_KEY isn't configured (add it to the .env file)."""


def get_client():
    """Raises MissingAPIKey if no key is set, instead of a confusing SDK error."""
    if not _api_key():
        raise MissingAPIKey('Set GEMINI_API_KEY in the .env file next to manage.py.')
    return _client(_api_key())


def _api_key():
    return os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')


@lru_cache(maxsize=1)
def _client(api_key):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,  # milliseconds; a stuck request fails instead of hanging the page
            # Retry briefly on rate limits / server hiccups (the free tier has per-minute limits).
            retry_options=types.HttpRetryOptions(attempts=3, http_status_codes=[429, 500, 503]),
        ),
    )


def model_name():
    """Model that writes answers."""
    return settings.GEMINI_MODEL


def fast_model_name():
    """Faster model for the question-interpreting step."""
    return settings.GEMINI_FAST_MODEL


def to_contents(history):
    """Convert [{'role': 'user'|'assistant', 'content': str}] into Gemini's format."""
    return [
        types.Content(
            role='user' if turn['role'] == 'user' else 'model',
            parts=[types.Part(text=turn['content'])],
        )
        for turn in history
    ]
