from django.urls import path
from . import admin_views, views

urlpatterns = [
    path('', views.index, name='chat.index'),
    path('ask/', views.ask, name='chat.ask'),
    path('ask/stream/', views.ask_stream, name='chat.ask_stream'),
    path(
        'manage/',
        admin_views.dashboard,
        name='chat.admin_dashboard',
    ),
    path(
        'manage/knowledge/',
        admin_views.knowledge_action,
        name='chat.admin_knowledge',
    ),
]