"""Machine-wide spacing for NCBI E-utilities requests.

NCBI allows 3 requests per second per IP address without an API key. The
pipeline fetches in several worker processes, and fetch_papers and
genome_database each kept their own per-process timer, so together they could
exceed that limit and collect HTTP 429 responses. This module spaces request
start times across threads and processes through one lock file per user.
"""

import os
import tempfile
import threading
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: no flock; fall back to per-process spacing.
    fcntl = None

_THREAD_LOCK = threading.Lock()
_last_request_at = 0.0


def rate_file_path() -> Path:
    override = os.environ.get("PHAGE_NCBI_RATE_LIMIT_FILE")
    if override:
        return Path(override)
    user = os.getuid() if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")
    return Path(tempfile.gettempdir()) / f"phage-evidence-ai-ncbi-{user}.rate"


def _sleep_until_slot(last_request_at: float, min_interval_seconds: float) -> None:
    wait = min_interval_seconds - (time.time() - last_request_at)
    if wait > 0:
        # Clamp so a clock step backwards never causes a long stall.
        time.sleep(min(wait, min_interval_seconds))


def wait_for_request_slot(min_interval_seconds: float) -> None:
    """Block until a new NCBI request may start on this machine."""
    global _last_request_at
    with _THREAD_LOCK:
        if fcntl is not None:
            try:
                with open(rate_file_path(), "a+b") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                    handle.seek(0)
                    try:
                        last = float(handle.read() or 0.0)
                    except ValueError:
                        last = 0.0
                    _sleep_until_slot(max(last, _last_request_at), min_interval_seconds)
                    _last_request_at = time.time()
                    handle.seek(0)
                    handle.truncate()
                    handle.write(repr(_last_request_at).encode("ascii"))
                    handle.flush()
                return  # closing the file releases the lock
            except OSError:
                pass  # unwritable temp dir: space requests within this process only
        _sleep_until_slot(_last_request_at, min_interval_seconds)
        _last_request_at = time.time()
