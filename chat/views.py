import json
import logging

from django.db import transaction
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from .answering import answer
from .answering.pipeline import RagResult, stream_answer
from .answering.fallback import extractive_reply
from .models import Message
from .safety import NO_ANSWER_RESPONSE

NO_ANSWER = NO_ANSWER_RESPONSE

# Example questions shown on an empty chat ("Try asking").
SUGGESTED_QUESTIONS = [
    "I've felt anxious and can't sleep since the flood. Is that normal?",
    'How do I clean up mold safely?',
    'Is my well water safe to drink after a flood?',
]


def get_bot_reply(user_text):
    """Basic reply without the language model: the best-matching passage, with its source.

    The chat page uses answer() (Gemini + the dataset); this is also its fallback when
    Gemini is unavailable.
    """
    return extractive_reply(user_text)


def _session_key(request):
    # Make sure this visitor has a session so we can group their messages.
    if not request.session.session_key:
        request.session.create()
    return request.session.session_key


def _history(session_key):
    """Earlier messages as {'role', 'content'} dicts, oldest first."""
    return [
        {'role': 'user' if m.role == 'user' else 'assistant', 'content': m.text}
        for m in Message.objects.filter(session_key=session_key)
    ]


def _should_save(result):
    return result.category != 'invalid'


def _handle_question(session_key, text):
    """Answer a question and save both sides of the exchange. Returns the RagResult."""
    history = _history(session_key)
    result = answer(text, history)
    # Don't save empty or over-long input, so the user can fix it and resend.
    if _should_save(result):
        Message.objects.create(session_key=session_key, role='user', text=text.strip())
        Message.objects.create(session_key=session_key, role='bot', text=result.text)
    return result


def index(request):
    session_key = _session_key(request)

    if request.method == 'POST':
        # Plain form submit (works without JavaScript).
        _handle_question(session_key, request.POST.get('q', ''))
        # Redirect after POST so refreshing the page doesn't resend the message.
        return redirect('chat.index')

    chat_messages = Message.objects.filter(session_key=session_key)
    return render(request, 'chat/index.html', {
        'chat_messages': chat_messages,
        'suggested_questions': SUGGESTED_QUESTIONS,
    })


@require_POST
def ask(request):
    """JSON endpoint used by the chat page so it can show a typing indicator."""
    session_key = _session_key(request)
    result = _handle_question(session_key, request.POST.get('q', ''))
    return JsonResponse({
        'reply': result.text,
        'category': result.category,
        'sources': result.sources,
        'saved': _should_save(result),
    })


@require_POST
def ask_stream(request):
    """Newline-delimited JSON: incremental text, followed by one canonical reply."""
    session_key = _session_key(request)
    text = request.POST.get('q', '')
    history = _history(session_key)

    def events():
        # Flush headers immediately while question planning/retrieval runs.
        yield json.dumps({'type': 'start'}) + '\n'
        try:
            for event in stream_answer(text, history):
                if isinstance(event, RagResult):
                    saved = _should_save(event)
                    if saved:
                        with transaction.atomic():
                            Message.objects.create(session_key=session_key, role='user', text=text.strip())
                            Message.objects.create(session_key=session_key, role='bot', text=event.text)
                    event = {'type': 'done', 'reply': event.text, 'category': event.category,
                             'sources': event.sources, 'saved': saved}
                yield json.dumps(event) + '\n'
        except Exception:
            logging.getLogger(__name__).exception('Chat stream failed')
            yield json.dumps({'type': 'error', 'message':
                              'The response was interrupted. Please try again.'}) + '\n'

    response = StreamingHttpResponse(events(), content_type='application/x-ndjson')
    response['Cache-Control'] = 'no-cache'
    response['X-Accel-Buffering'] = 'no'
    return response
