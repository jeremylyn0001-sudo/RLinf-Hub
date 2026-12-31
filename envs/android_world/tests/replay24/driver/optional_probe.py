"""Collection sidecar only. Never wrap an environment call or a dispatch."""

import logging
from contextlib import contextmanager


@contextmanager
def diagnostic(stage):
    try:
        yield
    except Exception:
        logging.getLogger(__name__).warning(
            "Shadow evidence unavailable at %s", stage, exc_info=True
        )
