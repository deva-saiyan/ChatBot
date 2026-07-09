
from django.contrib import admin
from django.urls import path 
from django.conf import settings
from django.conf.urls.static import static

from Bot import views

app_name = 'Bot'

urlpatterns = [
    path('', views.home, name='home'),
    path('ingest_view/', views.ingest_view, name='ingest_view'),
    path("chatbot/", views.chatbot_view, name="chatbot"),
    


        
]


if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)