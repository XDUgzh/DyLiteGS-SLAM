import os

# Anaconda MKL-numpy and pip torch both ship libiomp5md.dll on Windows; avoid the abort in tests.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
