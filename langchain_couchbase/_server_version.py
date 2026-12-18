"""Read the Couchbase Server version through the Query service."""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)")


def get_server_version(scope: Any) -> Optional[Tuple[int, int]]:
    """Return the ``(major, minor)`` version reported by ``ds_version()``.

    ``ds_version()`` needs no cluster-level permissions, so it also works for
    Capella database users. Returns ``None`` if the version cannot be read or
    parsed.
    """
    try:
        rows = list(scope.query("SELECT RAW ds_version()").rows())
    except Exception:
        return None
    if not rows or not isinstance(rows[0], str):
        return None
    match = _VERSION_PATTERN.match(rows[0])
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))
