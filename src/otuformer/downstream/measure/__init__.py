"""Deterministic geometric measurement of existing object masks.

Task behaviour lives in this package; the CLI only parses and renders. Modules
are imported lazily by responsibility, so importing the package pulls neither
optional dependencies nor the CLI.
"""

from __future__ import annotations
