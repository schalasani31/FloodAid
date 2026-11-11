"""Answer a natural-language question about floods (End User story #2).

    result = answer("Did Kerr County send phone alerts?", history=[...])
    result.text      -> reply to show the user
    result.sources   -> [{'title', 'source', 'url'}] used for the answer (for story #4 / UI)
    result.category  -> 'on_topic' | 'greeting' | 'off_topic' | 'no_match' | 'invalid' | 'error'
    result.latency_ms, result.error -> for monitoring/usage logs (Admin stories #10, #12)
"""
import logging
import time
from dataclasses import dataclass, field

import re

import httpx2
from django.conf import settings
from google.genai import errors as genai_errors

from .generate import generate_answer
from .llm import MissingAPIKey
from .query import QuestionError, clean_question, plan_query
from .retrieval import retrieve

logger = logging.getLogger(__name__)

HISTORY_TURNS = 6  # how many earlier messages to consider for follow-up questions

CRISIS_NOTE = (
    "If you're thinking about hurting yourself or feel unsafe right now, please call or text 988 "
    "(Suicide & Crisis Lifeline) or call 911. You don't have to go through this alone."
)
GREETING_REPLY = (
    "Hi! I'm FloodAid. I answer questions about floods using trusted news sources. You can ask about:\n"
    "• the mental-health effects of flooding and where to find support\n"
    "• health dangers after a flood\n"
    "• how flood warnings and emergency alerts work (and when they failed)\n"
    "What would you like to know?"
)
OFF_TOPIC_REPLY = (
    "I can only help with questions about floods, staying safe and healthy afterward, "
    "emergency alerts, and finding mental-health support. Try asking something like "
    '"How do floods affect mental health?"'
)
NO_MATCH_REPLY = (
    "I couldn't find anything about that in my sources. I know the most about the mental-health "
    "effects of the Texas Hill Country and Valencia floods, and about how emergency alerts were "
    "handled. Could you try asking in a different way?"
)
ERROR_REPLY = (
    "Sorry, I'm having trouble answering right now. Please try again in a minute."
)

DEV_HINTS = {
    'no_api_key': 'GEMINI_API_KEY is not set. Copy .env.example to .env next to manage.py, '
                  'add your key, then restart the server.',
    'auth': 'Gemini rejected the API key. Check GEMINI_API_KEY in .env.',
    'rate_limit': 'Gemini free-tier rate limit reached. Wait a minute and try again.',
    'connection': 'Could not reach the Gemini API. Check your internet connection.',
    'api_504': 'Gemini took too long (server timeout). Try again, or pick a faster GEMINI_MODEL in .env.',
    'api_404': 'Gemini model not found. Set GEMINI_MODEL in .env to a current model name '
               '(see https://ai.google.dev/gemini-api/docs/models).',
}

# Backup check in case the model's crisis flag is missed (e.g. its reply was safety-blocked).
CRISIS_PATTERN = re.compile(
    r'\b(suicid\w*|kill (my|him|her)self|end (my|it all)|hurt (my)?self|self[- ]harm|'
    r"don'?t want to (live|be alive)|can'?t go on|want to die)\b",
    re.IGNORECASE,
)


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

    history = _trim_history(list(history))
    try:
        plan = plan_query(question, history)
        crisis = plan.crisis or bool(CRISIS_PATTERN.search(question))
        prefix = f'{CRISIS_NOTE}\n\n' if crisis else ''

        if plan.category == 'greeting':
            return done(prefix + GREETING_REPLY, 'greeting')
        if plan.category == 'off_topic' and not crisis:
            return done(OFF_TOPIC_REPLY, 'off_topic')

        chunks = retrieve(plan.search_queries + [plan.standalone_question])
        if not chunks:
            return done(prefix + NO_MATCH_REPLY, 'no_match')

        reply = generate_answer(plan.standalone_question, chunks, history)
        if not reply:
            return done(prefix + ERROR_REPLY, 'error', error='empty_or_refused')

        # De-duplicate sources by document, keeping retrieval order.
        sources, seen = [], set()
        for chunk in chunks:
            if chunk.doc_id not in seen:
                seen.add(chunk.doc_id)
                sources.append(chunk.citation())
        return done(prefix + reply, 'on_topic', sources)

    except MissingAPIKey:
        logger.error('GEMINI_API_KEY is not set; add it to .env')
        return done(ERROR_REPLY, 'error', error='no_api_key')
    except genai_errors.APIError as exc:
        if exc.code in (400, 401, 403) and 'API key' in str(exc):
            logger.error('Gemini rejected the API key')
            return done(ERROR_REPLY, 'error', error='auth')
        if exc.code == 429:
            logger.warning('Gemini rate limit hit')
            return done(ERROR_REPLY, 'error', error='rate_limit')
        logger.exception('Gemini API error %s', exc.code)
        return done(ERROR_REPLY, 'error', error=f'api_{exc.code}')
    except httpx2.TransportError:
        logger.exception('Could not reach Gemini')
        return done(ERROR_REPLY, 'error', error='connection')
