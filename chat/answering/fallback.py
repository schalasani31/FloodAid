"""Answer without the language model: return the best-matching passage word for word.

This was the bot's original reply logic (from the dataset work). It is used when Gemini
is unavailable (no key, rate limit, outage), so users still get sourced information.
"""
from ..safety import CRISIS_RESPONSE, NO_ANSWER_RESPONSE, is_crisis
from .retrieval import retrieve

STALE_WARNING = '(This information may be out of date. Please check the source for the latest guidance.)'


def extractive_reply(user_text):
    if is_crisis(user_text):
        return CRISIS_RESPONSE

    passages = retrieve(user_text, k=1)
    if not passages:
        return NO_ANSWER_RESPONSE
    best = passages[0]
    reply = f'{best.text}\n\nSource: {best.citation}'
    if best.is_stale:
        reply += f'\n{STALE_WARNING}'
    return reply
