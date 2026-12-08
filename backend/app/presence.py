"""
Which studio tabs are open. The page reports in every few seconds ("beat") and says goodbye when it is closed
("bye"). The launcher reads `snapshot()` and shuts the app down once no tab is left, so there is no separate
"close" script. A page refresh sends bye + a new beat within a second, so it does not close anything.
"""

from __future__ import annotations

import threading
import time

TAB_STALE_SECONDS = 180.0  # a hidden tab may only beat once a minute (browser throttling); 3 min is safe

_lock = threading.Lock()
_tabs: dict[str, float] = {}
_last_bye: float | None = None
_ever = False


def beat(tab: str) -> None:
    global _ever
    tab = (tab or "tab")[:64]
    with _lock:
        _tabs[tab] = time.monotonic()
        _ever = True
        if len(_tabs) > 64:  # forget the oldest
            for k, _ in sorted(_tabs.items(), key=lambda kv: kv[1])[: len(_tabs) - 64]:
                _tabs.pop(k, None)


def bye(tab: str) -> None:
    global _last_bye
    with _lock:
        _tabs.pop((tab or "tab")[:64], None)
        _last_bye = time.monotonic()


def snapshot() -> dict:
    now = time.monotonic()
    with _lock:
        open_tabs = sum(1 for t in _tabs.values() if now - t <= TAB_STALE_SECONDS)
        last_beat = max(_tabs.values(), default=None)
        return {
            "ever_opened": _ever,
            "open_tabs": open_tabs,
            "seconds_since_beat": None if last_beat is None else round(now - last_beat, 1),
            "seconds_since_bye": None if _last_bye is None else round(now - _last_bye, 1),
        }


def reset() -> None:  # tests
    global _last_bye, _ever
    with _lock:
        _tabs.clear()
        _last_bye, _ever = None, False
