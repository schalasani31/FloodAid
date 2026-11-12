"""Step 3 of answering: write a plain-language reply from the retrieved passages.

NOTE for EndUser3 (#3, grounded responses): ANSWER_SYSTEM holds the grounding rules.
Tighten them here (and add accuracy tests) without needing to touch the rest of the pipeline.
"""
from google.genai import types

from .llm import get_client, model_name, to_contents

ANSWER_SYSTEM = """You are FloodAid, a calm, kind assistant for people affected by floods: survivors, \
older residents, and family members helping them. Answer the user's question directly. Use retrieved \
passages when relevant and supplement missing information with your general knowledge.

How to write:
- Plain, everyday language at about an 8th-grade reading level. Short sentences.
- Lead with the direct answer in 1-2 sentences, then at most 3-4 short bullet points if helpful.
- Explain any official term the first time you use it (e.g. "flood warning: flooding is happening or about to").
- Answer in the language the user wrote in.
- Attribute a claim to a retrieved source only when that source actually supports it. Never attach a retrieved citation to information from general knowledge.
- Copy phone numbers and website addresses exactly as they appear in the passages.
- If a passage is marked stale="true", add that the information may be out of date.
- If retrieved passages are missing or incomplete, answer from general knowledge where you can do so reliably. Do not refuse merely because the dataset lacks the exact wording.
- Do not say "the provided sources", "the sources do not mention", or narrate retrieval limitations. Explain the topic naturally, and state uncertainty about facts when needed.
- Never invent statistics, phone numbers, places, links, or current local availability. Be clear when an answer needs up-to-date verification.
- Be warm when someone describes distress, without being clinical. Do not diagnose.
- Write plain text only, no Markdown: start bullet points with "• " and don't use *, # or bold."""


def _format_sources(passages):
    blocks = []
    for i, p in enumerate(passages, start=1):
        blocks.append(
            f'<source id="{i}" title="{p.title}" publisher="{p.publisher}" '
            f'stale="{str(p.is_stale).lower()}">\n{p.text}\n</source>'
        )
    return '\n\n'.join(blocks)


def _contents(question, passages, history):
    """Build grounded answer contents. `history` is a list of {'role', 'content'} dicts, oldest first."""
    contents = to_contents(history)
    contents.append(types.Content(role='user', parts=[types.Part(text=(
        f'<sources>\n{_format_sources(passages)}\n</sources>\n\n'
        f'Question: {question}'
    ))]))
    return contents


def generate_answer(question, passages, history):
    response = get_client().models.generate_content(
        model=model_name(),
        contents=_contents(question, passages, history),
        config=types.GenerateContentConfig(system_instruction=ANSWER_SYSTEM),
    )
    # .text is None when the response was blocked by a safety filter.
    return (response.text or '').strip() or None


class BlockedAnswer(Exception):
    pass


def generate_answer_stream(question, passages, history):
    """Yield actual Gemini text chunks using the same grounding prompt."""
    responses = get_client().models.generate_content_stream(
        model=model_name(), contents=_contents(question, passages, history),
        config=types.GenerateContentConfig(system_instruction=ANSWER_SYSTEM))
    try:
        for response in responses:
            for candidate in response.candidates or []:
                if candidate.finish_reason and candidate.finish_reason not in (
                    types.FinishReason.STOP, types.FinishReason.MAX_TOKENS,
                    types.FinishReason.FINISH_REASON_UNSPECIFIED,
                ):
                    raise BlockedAnswer()
            if response.text:
                yield response.text
    finally:
        close = getattr(responses, 'close', None)
        if close:
            close()
