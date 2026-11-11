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
- If a passage is in Spanish, answer in the user's language anyway.
- When you use a fact, mention which source it came from in plain words (e.g. "according to the Washington Post").
- If the passages don't answer the question, say so honestly and briefly, and suggest what the user \
could ask instead. Never invent statistics, phone numbers, places, or links.
- Be warm when someone describes distress, without being clinical. Do not diagnose.
- Write plain text only, no Markdown: start bullet points with "• " and don't use *, # or bold."""


def _format_sources(chunks):
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        label = f'{chunk.title} ({chunk.source})' if chunk.source else chunk.title
        blocks.append(
            f'<source id="{i}" title="{label}" language="{chunk.language}">\n{chunk.text}\n</source>'
        )
    return '\n\n'.join(blocks)


def generate_answer(question, chunks, history):
    """Return the reply text. `history` is a list of {'role', 'content'} dicts, oldest first."""
    contents = to_contents(history)
    contents.append(types.Content(role='user', parts=[types.Part(text=(
        f'<sources>\n{_format_sources(chunks)}\n</sources>\n\n'
        f'Question: {question}'
    ))]))
    response = get_client().models.generate_content(
        model=model_name(),
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=ANSWER_SYSTEM),
    )
    # .text is None when the response was blocked by a safety filter.
    return (response.text or '').strip() or None
