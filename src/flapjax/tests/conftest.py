import ctypes
import gc
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.2")

import jax
import pytest

from flapjax.utils.print_utils import set_verbosity


def _malloc_trim() -> None:
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


@pytest.fixture(autouse=True, scope="session")
def silence_output():
    set_verbosity("warning")


@pytest.fixture(autouse=True, scope="module")
def clear_jax_cache():
    yield
    jax.clear_caches()
    gc.collect()
    _malloc_trim()
