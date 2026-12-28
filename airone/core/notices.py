"""Collect AirOne's warnings so that the CLI and GUI can show them."""

from __future__ import annotations

import warnings
from typing import Any, Callable

from airone.exceptions import AirOneWarning


def call_with_notices(fn: Callable[..., Any], *args: Any) -> tuple[Any, list[str]]:
    """
    Call ``fn(*args)`` and return its result with the text of every
    AirOneWarning it raised. Other warnings are passed on unchanged.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", AirOneWarning)
        result = fn(*args)

    notices = []
    for warning in caught:
        if issubclass(warning.category, AirOneWarning):
            notices.append(str(warning.message))
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
    return result, notices
