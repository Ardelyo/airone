"""
AirOne CLI - compress command
"""

from __future__ import annotations

import click

from airone.api import AirOne
from airone.cli.progress import progress_bar
from airone.core.air2 import MODES
from airone.core.notices import call_with_notices
from airone.orchestrator.orchestrator import AirOneConfig


@click.command("compress")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", help="Output file path (.air)")
@click.option(
    "--mode",
    type=click.Choice(MODES),
    default="standard",
    show_default=True,
    help="For PDF, ZIP, Office, GZIP and JPEG files. 'small' saves more but takes "
    "several times longer to compress.",
)
@click.option(
    "--base",
    type=click.Path(exists=True, dir_okay=False),
    metavar="FILE",
    help="An older version that the receiver has too. Only the changes are stored if that "
    "is clearly smaller; then exactly this file is needed to open the result.",
)
@click.option("--verbose", is_flag=True, help="Verbose output")
def compress_command(
    input_file: str, output: str | None, mode: str, base: str | None, verbose: bool
) -> None:
    """Compress a file into an .air container."""
    if not output:
        output = input_file + ".air"

    airone = AirOne(AirOneConfig(mode=mode))

    with progress_bar("Compressing") as progress:
        try:
            result, notices = call_with_notices(
                airone.compress_file, input_file, output, progress, base
            )
        except Exception as exc:
            raise click.ClickException(str(exc))

    click.echo()
    click.secho("  Compression Complete", fg="green", bold=True)
    click.echo(f"  {'Output':<15} {output}")
    click.echo(f"  {'Original':<15} {result.original_size:,} bytes")
    click.echo(f"  {'Compressed':<15} {result.compressed_size:,} bytes")
    click.echo(f"  {'Ratio':<15} {result.ratio:.2f}x")
    click.echo(f"  {'Strategy':<15} {result.strategy_name}")
    if "base_path" in result.metadata:
        size = result.metadata["base_size"]
        click.echo(f"  {'Needs':<15} {result.metadata['base_path']} ({size:,} bytes) to open")
    for notice in notices:
        click.secho(f"  Warning: {notice}", fg="yellow")
    click.echo()
