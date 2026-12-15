import ctypes
import gc
import os
import resource
import sys
from contextlib import nullcontext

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


def _rss_gib() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except OSError:
        # macOS has no statm; ru_maxrss is a byte-valued high-water mark there
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


@pytest.fixture(autouse=True, scope="session")
def silence_output():
    set_verbosity("warning")


@pytest.fixture(autouse=True, scope="module")
def clear_jax_cache(request):
    yield
    jax.clear_caches()
    gc.collect()
    rss_untrimmed = _rss_gib()
    _malloc_trim()

    live = jax.live_arrays()
    msg = (
        f"LIVE {request.node.name}: {len(live)} arrays, "
        f"{sum(a.nbytes for a in live) / 2 ** 30:.3f} GiB live, "
        f"{rss_untrimmed:.3f} -> {_rss_gib():.3f} GiB rss"
    )
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    cap = request.config.pluginmanager.get_plugin("capturemanager")
    with cap.global_and_fixture_disabled() if cap else nullcontext():
        if reporter is None:
            print(msg)
        else:
            reporter.write_line(msg)
