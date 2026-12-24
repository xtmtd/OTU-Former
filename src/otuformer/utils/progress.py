"""Console-only progress using the downstream terminal convention."""

from __future__ import annotations

import sys
import weakref

from tqdm import tqdm as _RealTqdm

tqdm = _RealTqdm
_ACTIVE_BARS: "weakref.WeakSet[object]" = weakref.WeakSet()


class _TrackedTqdm(_RealTqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.disable:
            _ACTIVE_BARS.add(self)

    def close(self):
        _ACTIVE_BARS.discard(self)
        return super().close()


def _stream_for(**kwargs):
    return kwargs.get("file", sys.stderr)


def _is_stdout_tty(stream) -> bool:
    terminal = getattr(stream, "terminal", stream)
    try:
        return bool(terminal.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def progress(iterable=None, **kwargs):
    """Use stderr's real terminal and leave redirected output and logs clean.

    In non-TTY output the bar is always disabled, even when a caller requests
    the visual bar; callers still receive every iterable item and can emit
    durable text through :func:`emit_progress_line`.
    """
    stream = _stream_for(**kwargs)
    kwargs["file"] = stream
    terminal = getattr(stream, "terminal", stream)
    tty = _is_stdout_tty(stream)
    requested_disabled = bool(kwargs.get("disable", False))
    kwargs["disable"] = requested_disabled or not tty
    kwargs.setdefault("dynamic_ncols", True)
    factory = _TrackedTqdm if tqdm is _RealTqdm else tqdm
    return factory(iterable, **kwargs)


def emit_progress_line(message: str, *, file=None) -> None:
    """Write a durable event without letting active bars swallow or corrupt it."""
    stream = file if file is not None else sys.stderr
    text = str(message)
    if not text.endswith("\n"):
        text += "\n"
    active = [
        bar for bar in list(_ACTIVE_BARS)
        if getattr(bar, "fp", None) is stream
    ]
    for bar in active:
        try:
            bar.clear()
        except Exception:
            pass
    stream.write(text)
    stream.flush()
    for bar in reversed(active):
        try:
            bar.refresh()
        except Exception:
            pass
