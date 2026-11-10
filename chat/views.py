from django.shortcuts import redirect, render

from .models import Message


def get_bot_reply(user_text):
    """Placeholder for the real chatbot. Swap this out for the RAG logic later."""
    return 'Response'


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
