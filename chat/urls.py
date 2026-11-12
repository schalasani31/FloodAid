from django.urls import path
from . import views
urlpatterns = [
    path('', views.index, name='chat.index'),
    path('ask/', views.ask, name='chat.ask'),
    path('ask/stream/', views.ask_stream, name='chat.ask_stream'),
]
