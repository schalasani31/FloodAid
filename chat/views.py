from django.shortcuts import redirect, render

from .models import Message
from .rag import retrieve
from .safety import CRISIS_RESPONSE, NO_ANSWER_RESPONSE, is_crisis

# Below this similarity the match is probably noise, so the bot admits it doesn't know
# rather than offering unrelated health information.
MIN_RELEVANCE = 0.1
NO_ANSWER = NO_ANSWER_RESPONSE
def get_bot_reply(user_text):
    """Answer from the knowledge dataset by returning the best-matching passage, with its source.

    When an LLM is added, keep the crisis check first and the retrieve() call, and pass
    the passages (rag.build_context includes their sources) to the model as context.
    """
    if is_crisis(user_text):
        return CRISIS_RESPONSE

    results = retrieve(user_text, k=1, min_score=MIN_RELEVANCE)
    if not results:
        return NO_ANSWER
    chunk = results[0][1]
    doc = chunk.document
    reply = f'{chunk.text}\n\nSource: {doc.citation()}'
    if doc.is_stale:
        reply += '\n(This information may be out of date. Please check the source for the latest guidance.)'
    return reply


def index(request):
    # Make sure this visitor has a session so we can group their messages.
    if not request.session.session_key:
        request.session.create()
    session_key = request.session.session_key

    if request.method == 'POST':
        text = request.POST.get('q', '').strip()
        if text:
            Message.objects.create(session_key=session_key, role='user', text=text)
            Message.objects.create(session_key=session_key, role='bot', text=get_bot_reply(text))
        # Redirect after POST so refreshing the page doesn't resend the message.
        return redirect('chat.index')

    chat_messages = Message.objects.filter(session_key=session_key)
    return render(request, 'chat/index.html', {'chat_messages': chat_messages})
