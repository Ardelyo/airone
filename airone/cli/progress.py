"""Progress bar for one file."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

import click


@contextmanager
def progress_bar(label: str) -> Iterator[Callable[[int, int], None]]:
    """
    Show a bar and yield the function that moves it: ``progress(done, total)``.
    The bar jumps to the end if the block succeeds, whether that was called or not.
    """
    with click.progressbar(length=100, label=label) as bar:

        def progress(done: int, total: int) -> None:
            bar.update(100 * done // max(total, 1) - bar.pos)

        yield progress
        progress(1, 1)
