"""Step 1 of answering: understand the user's natural-language question.

Turns a raw question (plus recent chat history) into:
  * a standalone question, so follow-ups like "what about for kids?" make sense on their own
  * a few keyword search queries for the knowledge dataset (which is in English, so a
    question asked in Spanish still gets English search terms)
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
        description='2-4 short English keyword search queries, using words official health guidance would use.'
    )
    category: Literal['on_topic', 'greeting', 'off_topic']
    crisis: bool = Field(
        description='True if the user may be in immediate danger or mentions self-harm or suicide.'
    )


PLANNER_SYSTEM = """You prepare questions for FloodAid, a chatbot for people affected by floods. It \
answers from a dataset of official guidance (FEMA, CDC, SAMHSA, EPA, Georgia and Atlanta-area health \
agencies) about: mental health and emotional distress after floods, crisis and support helplines, \
FEMA disaster assistance and crisis counseling, drinking water and well water safety, mold cleanup and \
testing, carbon monoxide and generator safety, electrical hazards, and other health risks after a flood.

Given the conversation so far and the newest user message:
- standalone_question: rewrite the newest message so it is fully understandable on its own, resolving \
words like "it", "there" or "what about..." from the conversation. Keep the user's meaning and language; \
fix obvious typos.
- search_queries: 2-4 short English keyword queries for searching the dataset, using the words official \
guidance would use (e.g. "mold cleanup protective gear", "well water disinfect after flood"). Write them \
in English even if the user wrote in another language.
- category: "on_topic" for anything about floods, disasters, mental or physical health after disasters, \
safety, recovery, or finding help, even if loosely phrased. "greeting" for hellos, thanks, or \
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
