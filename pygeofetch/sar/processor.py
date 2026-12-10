"""
Compatibility shim: ``pygeofetch.sar.processor.SARProcessor``.

There is one SARProcessor implementation, in
:mod:`pygeofetch.processing.sar` (the class behind ``client.sar``). This
module used to hold a second, near-identical copy that had drifted from it.
It now re-exports the canonical class, so every import path gives the same
object::

    from pygeofetch.sar import SARProcessor           # same class
    from pygeofetch.processing import SARProcessor    # same class
"""

from __future__ import annotations

from pygeofetch.processing.sar import SARProcessor

__all__ = ["SARProcessor"]
