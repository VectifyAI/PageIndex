"""The `pageindex` command."""
from __future__ import annotations

import argparse
import os
import sys

from ._version import sdk_version
from .errors import PageIndexAPIError


def _add(arguments) -> int:
    from .client import PageIndexLocalClient
    client = PageIndexLocalClient(storage_path=arguments.storage_path,
                                  index_model=arguments.index_model)
    failed = 0
    for path in arguments.files:
        try:
            print(client.submit_document(path)["name"], flush=True)
        except (PageIndexAPIError, FileNotFoundError) as e:
            failed = 1
            print(f"pageindex add: {path}: {e}", file=sys.stderr)
    return failed


def _mcp(arguments) -> int:
    from .library_mcp import serve
    from .local_store import open_store
    from .pagedb_store import open_library
    api_key = None
    if arguments.search_by_meaning:
        api_key = os.environ.get("PAGEINDEX_API_KEY", "").strip()
        if not api_key:
            raise PageIndexAPIError("--search-by-meaning needs a PageIndex API key in the "
                                    "PAGEINDEX_API_KEY environment variable.")
    if arguments.library is not None:
        if arguments.manage:
            raise PageIndexAPIError("--manage is for --storage-path: the documents of a "
                                    "--library are deleted by the program that keeps it.")
        store = open_library(arguments.library)
    else:
        store = open_store(arguments.storage_path)
        if not store.exists():
            raise PageIndexAPIError(
                f"No documents at {arguments.storage_path}. Submit one first, as with "
                "`pageindex add`, or pass --storage-path with the full path of the "
                "client's storage_path.")
    serve(store, arguments.manage, api_key)
    return 0


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="pageindex")
    parser.add_argument("--version", action="version", version=sdk_version())
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser(
        "add", help="index PDFs on this machine",
        description="Indexes PDFs and prints the name each is kept under. Only "
                    "--index-model needs an API key: its provider's, in the environment.")
    add.add_argument("files", nargs="+", metavar="FILE")
    add.add_argument("--storage-path", default=".pageindex", metavar="DIR",
                     help="where to keep the documents (default: %(default)s)")
    add.add_argument("--index-model", metavar="MODEL",
                     help="also summarize and refine each outline with this model, "
                          "by its LiteLLM name")
    add.set_defaults(run=_add)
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
    mcp.add_argument("--manage", action="store_true",
                     help="also let the MCP client delete documents")
    mcp.set_defaults(run=_mcp)
    arguments = parser.parse_args(argv)
    try:
        return arguments.run(arguments)
    except PageIndexAPIError as e:
        print(f"pageindex {arguments.command}: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
