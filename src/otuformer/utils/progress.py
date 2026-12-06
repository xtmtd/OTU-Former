"""Console-only progress using the downstream terminal convention."""

import sys

from tqdm import tqdm


def progress(iterable=None, **kwargs):
    """Use stderr's real terminal and leave redirected output and logs clean."""
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    return tqdm(iterable, file=sys.stderr, ncols=120,
                disable=not bool(getattr(terminal, "isatty", lambda: False)()), **kwargs)
