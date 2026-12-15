from django.conf import settings
from django.conf.urls.static import static
from django.urls import include, path

handler404 = "recommender.views.custom_404"
handler500 = "recommender.views.custom_500"

urlpatterns = [
    path("", include("recommender.urls")),
] + static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
