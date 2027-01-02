"""
In-memory cache for metadata parsed from files on disk.

Forming one pair parses the same orbit (.EOF) files and SAFE annotation
(.zip) files several times (coregistration, burst timing, ESD, burst
synchronisation), and a stack of pairs parses each date again for every
pair and sub-swath. A parse result depends only on the file and the
arguments, so it is cached here.

The key is the resolved path plus the file's size and modification time
(so a re-downloaded or edited file is parsed again) plus the call's
arguments (e.g. the sub-swath ``member_hint``). File-like objects (remote
streams) are never cached. Each call gets its own copy of the cached
value, so a caller that changes its result cannot change the cache.
"""

from __future__ import annotations

import copy
import functools
import inspect
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger("pygeofetch.insar.cache")

_MAX_ENTRIES = 256
_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_LOCK = threading.Lock()
_STATS = {"hits": 0, "misses": 0}


def clear_metadata_cache() -> None:
    """Forget every cached parse result (e.g. between tests, or to free memory)."""
    with _LOCK:
        _CACHE.clear()
        _STATS["hits"] = _STATS["misses"] = 0


def metadata_cache_stats() -> dict:
    """{"hits", "misses", "entries"} since the last clear_metadata_cache()."""
    with _LOCK:
        return {**_STATS, "entries": len(_CACHE)}


def _file_key(path: Any) -> Optional[tuple]:
    if not isinstance(path, (str, os.PathLike)):
        return None
    try:
        st = os.stat(path)
        return (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return None  # let the parser raise its own, clearer error


def _freeze(v: Any) -> Any:
    if isinstance(v, str):
        return v.lower()  # member_hint "IW2" and "iw2" select the same annotation
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


def cached_file_parse(copier: Callable[[Any], Any] = copy.deepcopy):
    """Decorator for ``parse(path, ...)`` functions: cache the result per file and arguments.

    Args:
        copier: Function that copies the cached value before it is returned.
    """

    def deco(func):
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            items = list(bound.arguments.items())
            fkey = _file_key(items[0][1]) if items else None
            if fkey is None:
                return func(*args, **kwargs)
            key = (
                func.__qualname__,
                fkey,
                tuple((k, _freeze(v)) for k, v in items[1:]),
            )
            with _LOCK:
                hit = key in _CACHE
                if hit:
                    _CACHE.move_to_end(key)
                    _STATS["hits"] += 1
                    value = _CACHE[key]
            if hit:
                logger.debug("%s: reusing parsed %s", func.__name__, Path(fkey[0]).name)
                return copier(value)
            value = func(*args, **kwargs)
            with _LOCK:
                _STATS["misses"] += 1
                _CACHE[key] = value
                _CACHE.move_to_end(key)
                while len(_CACHE) > _MAX_ENTRIES:
                    _CACHE.popitem(last=False)
            return copier(value)

        return wrapper

    return deco
