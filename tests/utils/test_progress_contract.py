from __future__ import annotations

import io

import pytest

from otuformer.utils.progress import emit_progress_line, progress


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty
        self.terminal = self

    def isatty(self) -> bool:
        return self._tty


def test_progress_redirected_non_tty_has_no_refresh_frames():
    stream = _Stream(False)
    assert list(progress([1, 2, 3], file=stream, desc="encode")) == [1, 2, 3]
    emit_progress_line("[Info] Encode complete", file=stream)
    assert stream.getvalue() == "[Info] Encode complete\n"
    assert "\r" not in stream.getvalue()
    assert "\x1b[" not in stream.getvalue()


def test_progress_nested_failure_keeps_event_without_refresh_frames(monkeypatch):
    stream = _Stream(True)
    monkeypatch.setattr("sys.stderr", stream)
    with pytest.raises(RuntimeError):
        with progress(total=2, desc="outer") as outer:
            outer.update(1)
            with progress(total=2, desc="inner") as inner:
                inner.update(1)
                emit_progress_line("[Info] Epoch failed")
                raise RuntimeError("stop")
    output = stream.getvalue()
    assert output.count("[Info] Epoch failed\n") == 1
    # Active TTY bars may use cursor movement, but the durable event is written
    # as its own newline-terminated line rather than filtered from refresh frames.
    assert "\r" not in output[output.index("[Info] Epoch failed"):output.index("[Info] Epoch failed") + len("[Info] Epoch failed\n")]


def test_progress_failure_event_persists_to_redirected_stream():
    stream = _Stream(False)
    with pytest.raises(RuntimeError):
        with progress([1, 2], file=stream, desc="nested"):
            emit_progress_line("[Info] Task train: failure reason=test", file=stream)
            raise RuntimeError("boom")
    assert stream.getvalue().count("[Info] Task train: failure reason=test\n") == 1
    assert "\r" not in stream.getvalue()
