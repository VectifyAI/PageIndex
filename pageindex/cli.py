"""The `pageindex` command."""
from __future__ import annotations

import argparse
import os
import sys

from ._version import sdk_version
from .errors import PageIndexAPIError


def _mcp(arguments) -> None:
    from .library_mcp import serve
    from .local_store import open_store
    from .pagedb_store import open_library
    search_api_key = None
    if arguments.search_by_meaning:
        search_api_key = os.environ.get("PAGEINDEX_API_KEY", "").strip()
        if not search_api_key:
            raise PageIndexAPIError("--search-by-meaning needs a PageIndex API key in the "
                                    "PAGEINDEX_API_KEY environment variable.")
    if arguments.library:
        store = open_library(arguments.library)
    else:
        store = open_store(arguments.storage_path)
        if not store.exists():
            raise PageIndexAPIError(
                f"No documents at {arguments.storage_path}. Submit one first, or pass "
                "--storage-path with the full path of the client's storage_path.")
    serve(store, search_api_key)


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="pageindex")
    parser.add_argument("--version", action="version", version=sdk_version())
    commands = parser.add_subparsers(dest="command", required=True)
    mcp = commands.add_parser(
        "mcp", help="serve local documents to an MCP client over stdio",
        description="An MCP server over stdio with tools that read the documents kept "
                    "on this machine. Only --search-by-meaning needs an API key.")
    where = mcp.add_mutually_exclusive_group()
    where.add_argument("--storage-path", default=".pageindex", metavar="DIR",
                       help="the storage_path documents were submitted with "
                            "(default: %(default)s)")
    where.add_argument("--library", metavar="DIR",
                       help="the folder of a PageDB collection that another program keeps")
    mcp.add_argument("--search-by-meaning", action="store_true",
                     help="search with the PageIndex API, by the key in PAGEINDEX_API_KEY: "
                          "each search sends it the pages it looks at, or each document's "
                          "name, metadata and first pages, and is priced as a cloud search")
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
