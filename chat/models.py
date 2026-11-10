from django.db import models


class Message(models.Model):
    # One chat bubble: either something the user sent or the bot's reply

    ROLE_CHOICES = [
        ('user', 'User'),
        ('bot', 'Bot'),
    ]

    # Ties messages to one visitor's browser session so each person only sees their own conversation.
    session_key = models.CharField(max_length=40, db_index=True)
    role = models.CharField(max_length=4, choices=ROLE_CHOICES)
    text = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['created_at', 'id']

    def __str__(self):
        return f'{self.role}: {self.text[:50]}'
