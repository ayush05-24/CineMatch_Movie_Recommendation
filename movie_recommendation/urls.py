from django.urls import include, path

handler404 = "recommender.views.custom_404"
handler500 = "recommender.views.custom_500"

urlpatterns = [
    path("", include("recommender.urls")),
]
