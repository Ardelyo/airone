"""
AirOne CLI - decompress command
"""

from __future__ import annotations

import click

from airone.api import AirOne
from airone.cli.progress import progress_bar
from airone.core.notices import call_with_notices
from airone.orchestrator.orchestrator import AirOneConfig


@click.command("decompress")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", help="Output file path")
@click.option(
    "--max-output",
    type=click.IntRange(min=0),
    metavar="BYTES",
    help="Refuse files whose original is larger than this. For files from strangers. "
    "Also refuses some JSON files, and images and PDFs from older versions.",
)
@click.option(
    "--base",
    type=click.Path(exists=True),
    metavar="FILE_OR_FOLDER",
    help="For files that hold only changes: the older version they were made from, or "
    "the folder that contains it.",
)
@click.option("--verbose", is_flag=True, help="Verbose output")
def decompress_command(
    input_file: str,
    output: str | None,
    max_output: int | None,
    base: str | None,
    verbose: bool,
) -> None:
    """Decompress an .air file."""
    if not input_file.endswith(".air"):
        raise click.ClickException("Input file must have .air extension.")

    chosen = output is not None
    if not output:
        output = input_file[:-4]  # Remove .air extension

    airone = AirOne(AirOneConfig(max_output=max_output))

    with progress_bar("Decompressing") as progress:
        try:
            size, notices = call_with_notices(
                airone.decompress_file, input_file, output, progress, base, chosen
            )
        except Exception as exc:
            raise click.ClickException(str(exc))

    click.echo()
    click.secho("  Decompression Complete", fg="green", bold=True)
    click.echo(f"  {'Output':<15} {output}")
    click.echo(f"  {'Size':<15} {size:,} bytes")
    for notice in notices:
        click.secho(f"  Warning: {notice}", fg="yellow")
    click.echo()
