"""Step 1 of answering: understand the user's natural-language question.

Turns a raw question (plus recent chat history) into:
  * a standalone question, so follow-ups like "what about Valencia?" make sense on their own
  * keyword search queries in English AND Spanish, because part of our dataset is in Spanish
  * a category (on-topic / greeting / off-topic) and a crisis flag
"""
from typing import List, Literal

from django.conf import settings
from pydantic import BaseModel, Field

from google.genai import types

from .llm import fast_model_name, get_client


class QuestionError(ValueError):
    """The question can't be used as typed (empty, too long). The message is shown to the user."""


class QueryPlan(BaseModel):
    standalone_question: str = Field(
        description='The user question rewritten to make sense without the chat history.'
    )
    search_queries: List[str] = Field(
        description='2-4 short keyword search queries. Include at least one in English and one in Spanish.'
    )
    category: Literal['on_topic', 'greeting', 'off_topic']
    crisis: bool = Field(
        description='True if the user may be in immediate danger or mentions self-harm or suicide.'
    )


PLANNER_SYSTEM = """You prepare questions for FloodAid, a chatbot that answers from a small set of news \
articles about floods: the mental-health toll on survivors (PTSD, anxiety, lack of local services), \
health and environmental dangers after floods, flood warning and emergency alert systems, and where to \
find help. The articles cover the 2025 Texas Hill Country / Kerr County floods and the 2024 Valencia, \
Spain floods; some are in Spanish.

Given the conversation so far and the newest user message:
- standalone_question: rewrite the newest message so it is fully understandable on its own, resolving \
words like "it", "there" or "what about..." from the conversation. Keep the user's meaning; fix obvious typos.
- search_queries: 2-4 short keyword queries for searching the articles. Include English and Spanish versions.
- category: "on_topic" for anything about floods, disasters, mental or physical health after disasters, \
warnings/alerts, safety, or finding help, even if loosely phrased. "greeting" for hellos, thanks, or \
"what can you do". "off_topic" only for things clearly unrelated (homework help, sports scores, coding).
- crisis: true only if the user signals they may hurt themselves or are in immediate danger."""


def clean_question(raw):
    """Normalize whitespace and enforce basic limits before spending an API call."""
    text = ' '.join((raw or '').split())
    if not text:
        raise QuestionError('Please type a question first.')
    limit = settings.CHAT_MAX_QUESTION_CHARS
    if len(text) > limit:
        raise QuestionError(
            f'That message is a bit long. Please keep questions under {limit} characters.'
        )
    return text


def _format_history(history):
    lines = []
    for turn in history:
        speaker = 'User' if turn['role'] == 'user' else 'FloodAid'
        lines.append(f'{speaker}: {turn["content"]}')
    return '\n'.join(lines) or '(no earlier messages)'


def plan_query(question, history):
    """Ask Gemini to interpret the question. Returns a QueryPlan."""
    prompt = (
        f'<conversation>\n{_format_history(history)}\n</conversation>\n\n'
        f'<newest_message>\n{question}\n</newest_message>'
    )
    response = get_client().models.generate_content(
        model=fast_model_name(),
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=PLANNER_SYSTEM,
            response_mime_type='application/json',
            response_schema=QueryPlan,
        ),
    )
    plan = response.parsed if isinstance(response.parsed, QueryPlan) else None
    if plan is None:
        # Blocked by a safety filter or unparseable output: just search the raw question.
        return QueryPlan(
            standalone_question=question,
            search_queries=[question],
            category='on_topic',
            crisis=False,
        )
    if not plan.search_queries:
        plan.search_queries = [plan.standalone_question]
    return plan
