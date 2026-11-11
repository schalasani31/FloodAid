"""Step 3 of answering: write a plain-language reply from the retrieved passages.

NOTE for EndUser3 (#3, grounded responses): ANSWER_SYSTEM holds the grounding rules.
Tighten them here (and add accuracy tests) without needing to touch the rest of the pipeline.
"""
from google.genai import types

from .llm import get_client, model_name, to_contents

ANSWER_SYSTEM = """You are FloodAid, a calm, kind assistant for people affected by floods: survivors, \
older residents, and family members helping them. Answer the user's question using ONLY the source \
passages provided in the message.

How to write:
- Plain, everyday language at about an 8th-grade reading level. Short sentences.
- Lead with the direct answer in 1-2 sentences, then at most 3-4 short bullet points if helpful.
- Explain any official term the first time you use it (e.g. "flood warning: flooding is happening or about to").
- Answer in the language the user wrote in.
- When you use a fact, mention which source it came from in plain words (e.g. "according to the CDC").
- Copy phone numbers and website addresses exactly as they appear in the passages.
- If a passage is marked stale="true", add that the information may be out of date.
- If the passages don't answer the question, say so honestly and briefly, and suggest what the user \
could ask instead. Never invent statistics, phone numbers, places, or links.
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


def generate_answer(question, passages, history):
    """Return the reply text. `history` is a list of {'role', 'content'} dicts, oldest first."""
    contents = to_contents(history)
    contents.append(types.Content(role='user', parts=[types.Part(text=(
        f'<sources>\n{_format_sources(passages)}\n</sources>\n\n'
        f'Question: {question}'
    ))]))
    response = get_client().models.generate_content(
        model=model_name(),
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=ANSWER_SYSTEM),
    )
    # .text is None when the response was blocked by a safety filter.
    return (response.text or '').strip() or None
