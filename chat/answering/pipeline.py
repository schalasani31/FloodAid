"""Answer a natural-language question about floods (End User story #2).

    result = answer("How do I clean up mold safely?", history=[...])
    result.text      -> reply to show the user
    result.sources   -> [{'title', 'source', 'url', 'citation'}] used for the answer (story #4 / UI)
    result.category  -> 'on_topic' | 'crisis' | 'greeting' | 'off_topic' | 'no_match'
                        | 'fallback' | 'invalid'
    result.latency_ms, result.error -> for monitoring/usage logs (Admin stories #10, #12)

Order of checks:
  1. Crisis keywords (chat.safety) run FIRST, before any API call, and always get the fixed
     crisis response, so help never depends on Gemini or the dataset.
  2. Gemini interprets the question (follow-ups, keywords, category, its own crisis flag).
  3. The knowledge dataset is searched; nothing relevant -> the fixed "no answer" response.
  4. Gemini writes a plain-language answer from the retrieved passages.
If Gemini is unavailable at any point, the bot falls back to quoting the best passage
with its source (the original extractive reply), so users still get sourced information.
"""
import logging
import time
from dataclasses import dataclass, field

import httpx2
from django.conf import settings
from google.genai import errors as genai_errors

from ..safety import CRISIS_RESPONSE, NO_ANSWER_RESPONSE, is_crisis
from .fallback import STALE_WARNING, extractive_reply
from .generate import generate_answer
from .llm import MissingAPIKey
from .query import QuestionError, clean_question, plan_query
from .retrieval import retrieve

logger = logging.getLogger(__name__)

HISTORY_TURNS = 6  # how many earlier messages to consider for follow-up questions

GREETING_REPLY = (
    "Hi! I'm FloodAid. I answer questions about floods using official sources like FEMA, the CDC "
    "and SAMHSA. You can ask about:\n"
    "• coping with stress or anxiety after a flood, and where to find support\n"
    "• health dangers like mold, unsafe water, carbon monoxide and electrical hazards\n"
    "• getting disaster assistance from FEMA\n"
    "What would you like to know?"
)
OFF_TOPIC_REPLY = (
    "I can only help with questions about floods: staying safe and healthy afterward, recovery "
    "help, and finding mental-health support. Try asking something like "
    '"How do I clean up mold safely?"'
)

DEV_HINTS = {
    'no_api_key': 'GEMINI_API_KEY is not set, so this is the basic (no-AI) reply. Copy .env.example '
                  'to .env next to manage.py, add your key, then restart the server.',
    'auth': 'Gemini rejected the API key. Check GEMINI_API_KEY in .env.',
    'rate_limit': 'Gemini free-tier rate limit reached. Wait a minute and try again.',
    'connection': 'Could not reach the Gemini API. Check your internet connection.',
    'empty_or_refused': 'Gemini returned no answer (possibly blocked by its safety filter).',
    'api_504': 'Gemini took too long (server timeout). Try again, or pick a faster GEMINI_MODEL in .env.',
    'api_404': 'Gemini model not found. Set GEMINI_MODEL in .env to a current model name '
               '(see https://ai.google.dev/gemini-api/docs/models).',
}


@dataclass
class RagResult:
    text: str
    category: str
    sources: list = field(default_factory=list)
    latency_ms: int = 0
    error: str = None


def _trim_history(history):
    """Keep the last few turns, starting with a user turn (the API requires that)."""
    recent = [h for h in history if h.get('content')][-HISTORY_TURNS:]
    while recent and recent[0]['role'] != 'user':
        recent.pop(0)
    return recent


def _sources(passages):
    """One entry per document, in retrieval order."""
    sources, seen = [], set()
    for p in passages:
        if p.doc_id not in seen:
            seen.add(p.doc_id)
            sources.append(p.source_info())
    return sources


def answer(raw_question, history=()):
    start = time.monotonic()

    def done(text, category, sources=(), error=None):
        if error and settings.DEBUG:
            # Only on local dev servers: say what actually went wrong.
            text += f'\n\n(Developer note: {DEV_HINTS.get(error, error)})'
        result = RagResult(
            text=text,
            category=category,
            sources=list(sources),
            latency_ms=int((time.monotonic() - start) * 1000),
            error=error,
        )
        logger.info('chat answer category=%s latency_ms=%s error=%s',
                    result.category, result.latency_ms, result.error)
        return result

    try:
        question = clean_question(raw_question)
    except QuestionError as exc:
        return done(str(exc), 'invalid')

    # 1. Crisis check first: no API call, no dependence on the dataset.
    if is_crisis(question):
        return done(CRISIS_RESPONSE, 'crisis')

    history = _trim_history(list(history))
    try:
        # 2. Understand the question.
        plan = plan_query(question, history)
        if plan.crisis:
            return done(CRISIS_RESPONSE, 'crisis')
        if plan.category == 'greeting':
            return done(GREETING_REPLY, 'greeting')
        if plan.category == 'off_topic':
            return done(OFF_TOPIC_REPLY, 'off_topic')

        # 3. Search the dataset.
        passages = retrieve(plan.search_queries + [plan.standalone_question])
        if not passages:
            return done(NO_ANSWER_RESPONSE, 'no_match')

        # 4. Write the answer.
        reply = generate_answer(plan.standalone_question, passages, history)
        if not reply:
            return _fallback(question, done, 'empty_or_refused')
        if any(p.is_stale for p in passages) and 'out of date' not in reply:
            reply += f'\n\n{STALE_WARNING}'
        return done(reply, 'on_topic', _sources(passages))

    except MissingAPIKey:
        logger.error('GEMINI_API_KEY is not set; add it to .env')
        return _fallback(question, done, 'no_api_key')
    except genai_errors.APIError as exc:
        if exc.code in (400, 401, 403) and 'API key' in str(exc):
            logger.error('Gemini rejected the API key')
            return _fallback(question, done, 'auth')
        if exc.code == 429:
            logger.warning('Gemini rate limit hit')
            return _fallback(question, done, 'rate_limit')
        logger.exception('Gemini API error %s', exc.code)
        return _fallback(question, done, f'api_{exc.code}')
    except httpx2.TransportError:
        logger.exception('Could not reach Gemini')
        return _fallback(question, done, 'connection')


def _fallback(question, done, error):
    """Gemini failed: quote the best passage with its source instead."""
    passages = retrieve(question, k=1)
    category = 'fallback' if passages else 'no_match'
    return done(extractive_reply(question), category, _sources(passages), error=error)
