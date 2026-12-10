"""Console-only progress using the downstream terminal convention."""

import sys

from tqdm import tqdm


def progress(iterable=None, **kwargs):
    """Use stderr's real terminal and leave redirected output and logs clean."""
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    # dynamic_ncols keeps long postfixes (e.g. pretrain losses) readable on the
    # user's terminal instead of clipping them to a fixed 120 columns.
    kwargs.setdefault("dynamic_ncols", True)
    return tqdm(iterable, file=sys.stderr,
                disable=not bool(getattr(terminal, "isatty", lambda: False)()), **kwargs)
