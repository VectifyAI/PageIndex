"""The `pageindex` command."""
from __future__ import annotations

import argparse
import sys

from ._version import sdk_version
from .errors import PageIndexAPIError


def _mcp(arguments) -> None:
    from .library import Library
    from .library_mcp import serve
    from .local_pages import library_path
    if arguments.library:
        library = Library.open(arguments.library)
    else:
        folder = library_path(arguments.storage_path)
        try:
            library = Library.open(folder)
        except PageIndexAPIError as e:
            raise PageIndexAPIError(
                f"{e}. Submit a document with pageindex[pagedb] installed first, or "
                "pass --storage-path with the full path of the client's storage_path."
                if not folder.exists() else str(e)) from e
    serve(library)


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="pageindex")
    parser.add_argument("--version", action="version", version=sdk_version())
    commands = parser.add_subparsers(dest="command", required=True)
    mcp = commands.add_parser(
        "mcp", help="serve local documents to an MCP client over stdio",
        description="An MCP server over stdio with tools that read the documents kept "
                    "on this machine. It needs no API key.")
    where = mcp.add_mutually_exclusive_group()
    where.add_argument("--storage-path", default=".pageindex", metavar="DIR",
                       help="the storage_path documents were submitted with "
                            "(default: %(default)s)")
    where.add_argument("--library", metavar="DIR",
                       help="the folder of a PageDB collection that another program keeps")
    mcp.set_defaults(run=_mcp)
    arguments = parser.parse_args(argv)
    try:
        arguments.run(arguments)
    except PageIndexAPIError as e:
        print(f"pageindex {arguments.command}: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
