"""Retry helper with exponential backoff."""

import time


def retry(fn, attempts=3, base_delay=0.1):
    """Call fn, retrying on exception with exponential backoff."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** i))
