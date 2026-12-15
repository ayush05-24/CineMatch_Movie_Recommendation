import os

# Cap BLAS/OpenMP thread pools before Django/NumPy initialization to avoid ~480+ MB
# multi-core virtual memory/arena over-allocation on 512 MB containers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "movie_recommendation.settings")

application = get_wsgi_application()
