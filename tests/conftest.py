"""Settings shared by every test module."""

import os

# The tests run in parallel, one worker per core. One thread per worker keeps
# the workers' torch and BLAS thread pools from competing for the cores. This
# module loads before numpy or torch is imported, and before the workers
# start, so each worker inherits it.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
