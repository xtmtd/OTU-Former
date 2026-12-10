"""Natural label ordering shared by the delineation output tables."""

from __future__ import annotations

import re

_NUMBER = re.compile(r"(\d+)")


def natural_label_key(name: str) -> tuple:
    """Order ``OTU_2`` before ``OTU_10``; labels without digits stay string-sorted."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in _NUMBER.split(str(name))
    )
