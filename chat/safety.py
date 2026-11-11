"""
Fixed responses that must never depend on what's in the knowledge dataset.

These are checked BEFORE retrieval, so a person in crisis always gets crisis
contacts even if the dataset is empty, stale, or matches the wrong document.

Phone numbers verified November 2026 against samhsa.gov and 988lifeline.org.
Re-check them whenever you review the knowledge dataset.
"""
import re

# Phrases that suggest risk of suicide or self-harm. Deliberately broad: a false
# positive costs one extra message; a false negative could cost much more.
# A keyword list is a floor, not a ceiling. If you add an LLM, also ask it to
# flag crisis messages, and keep this check in front of it.
_CRISIS_PATTERNS = [
    r'\bsuicid',
    r'\bkill(ing)? my ?self\b',
    r'\bend(ing)? (my|it all|my own) li(fe|ves)\b',
    r'\bend it all\b',
    r'\btake my (own )?life\b',
    r'\b(want|wanna|going) to die\b',
    r'\bdon\'?t want to (live|be alive|wake up)\b',
    r'\bno (reason|point) (to|in) (live|living|go on|going on)\b',
    r'\bbetter off (dead|without me)\b',
    r'\bself[- ]?harm',
    r'\b(hurt(ing)?|harm(ing)?|cut(ting)?) my ?self\b',
    r'\bcan(\'?t| ?not) (go on|keep going|take (it|this) any ?more)\b',
    r'\b(no|nothing) (left )?to live for\b',
]
_CRISIS_RE = re.compile('|'.join(_CRISIS_PATTERNS), re.IGNORECASE)


def is_crisis(text):
    return bool(_CRISIS_RE.search(text or ''))


CRISIS_RESPONSE = (
    "I'm really sorry you're going through this, and I'm glad you said something. "
    "You don't have to handle it alone. Please reach out to someone right now:\n\n"
    "• 988 Suicide & Crisis Lifeline: call or text 988, or chat at 988lifeline.org (24/7, free, confidential)\n"
    "• Disaster Distress Helpline: call or text 1-800-985-5990 (24/7, for distress after floods and other disasters; "
    "press 2 for Spanish)\n"
    "• If you are in immediate danger, call 911.\n\n"
    "If it would help, you can keep talking to me while you reach out."
)

NO_ANSWER_RESPONSE = (
    "I don't have reliable information about that yet. "
    "For help finding local shelters, food, clinics or other flood recovery services, call or text 211. "
    "If you're feeling overwhelmed, the Disaster Distress Helpline is available 24/7: call or text 1-800-985-5990."
)