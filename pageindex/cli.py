"""The `pageindex` command."""
from __future__ import annotations

import argparse
import sys

from ._version import sdk_version
from .errors import PageIndexAPIError


def _add(arguments) -> int:
    from .client import PageIndexLocalClient
    client = PageIndexLocalClient(storage_path=arguments.storage_path,
                                  index_model=arguments.index_model,
                                  outline=arguments.outline)
    collection_id = (None if arguments.collection is None
                     else _collection(client, arguments.collection))
    failed = 0
    for path in arguments.files:
        try:
            print(client.submit_document(path, collection_id=collection_id)["name"],
                  flush=True)
        except (PageIndexAPIError, FileNotFoundError) as e:
            failed = 1
            print(f"pageindex add: {path}: {e}", file=sys.stderr)
    return failed


def _collection(client, name: str) -> str:
    """The ID of the collection of this name, made if need be."""
    try:
        made = client.create_collection(name)["collection"]
    except PageIndexAPIError as e:
        if e.status_code != 409:
            raise
        return client.get_collection_id(name)
    print(f"pageindex add: made the collection {made['name']!r}", file=sys.stderr)
    return made["id"]


def _mcp(arguments) -> int:
    from .client import _env_search_key
    from .library_mcp import serve
    from .local_api import is_library, library_at, library_in
    api_key = None if arguments.search == "keyword" else _env_search_key()
    if arguments.search == "relevance" and api_key is None:
        raise PageIndexAPIError(
            "--search relevance needs a PageIndex API key: set PAGEINDEX_API_KEY. Get one at "
            "https://developer.pageindex.ai/api-keys.")
    if arguments.library is not None:
        if arguments.manage:
            raise PageIndexAPIError("--manage is for --storage-path: the documents of a "
                                    "--library are deleted by the program that keeps it.")
        library = library_in(arguments.library)
    else:
        library = library_at(arguments.storage_path)
        if not is_library(library):
            raise PageIndexAPIError(
                f"No documents at {arguments.storage_path}. Submit one first, as with "
                "`pageindex add`, or pass --storage-path with the full path of the "
                "client's storage_path.")
    serve(library, arguments.manage, api_key, arguments.collection, arguments.collection_id,
          arguments.search)
    return 0


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(prog="pageindex")
    parser.add_argument("--version", action="version", version=sdk_version())
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser(
        "add", help="index documents on this machine",
        description="Indexes PDFs, and Word (.docx) and PowerPoint (.pptx) files with "
                    "pip install 'pageindex[office]', and prints the name each is kept "
                    "under. Only --index-model and --outline cloud need an API key, in the "
                    "environment: the model provider's, and PAGEINDEX_API_KEY.")
    add.add_argument("files", nargs="+", metavar="FILE")
    add.add_argument("--storage-path", default=".pageindex", metavar="DIR",
                     help="where to keep the documents (default: %(default)s)")
    add.add_argument("--collection", metavar="NAME",
                     help="the collection to add them to, made if there is none of that "
                          "name (default: none)")
    add.add_argument("--index-model", metavar="MODEL",
                     help="only if you want summaries: write them, and refine each "
                          "outline, with this model, by its LiteLLM name")
    add.add_argument("--outline", choices=("local", "cloud"), default="local",
                     help="local: make outlines on this machine. cloud: send each PDF to "
                          "the PageIndex API, which charges by the page, for its outline, "
                          "and keep both on this machine only (default: %(default)s)")
    add.set_defaults(run=_add)
    mcp = commands.add_parser(
        "mcp", help="serve local documents to an MCP client over stdio",
        description="An MCP server over stdio with tools that read the documents kept "
                    "on this machine. Only Relevance Search needs an API key.")
    where = mcp.add_mutually_exclusive_group()
    where.add_argument("--storage-path", default=".pageindex", metavar="DIR",
                       help="the storage_path documents were submitted with "
                            "(default: %(default)s)")
    where.add_argument("--library", metavar="DIR",
                       help="the folder of a PageDB database that another program keeps")
    which = mcp.add_mutually_exclusive_group()
    which.add_argument("--collection", metavar="NAME",
                       help="the collection to serve (default: the documents that were "
                            "submitted without one; of another program's library, name one)")
    which.add_argument("--collection-id", metavar="ID",
                       help="the same by its ID, which stays when it is renamed")
    mcp.add_argument("--search", choices=("auto", "keyword", "relevance"), default="auto",
                     help="how pages are found in a document. keyword: Keyword Search, on "
                          "this machine and free. relevance: Relevance Search, with the "
                          "PageIndex API: each search sends it the pages it looks at, and "
                          "is priced as a cloud search. auto: the model picks one for each "
                          "search when PAGEINDEX_API_KEY is set, in the environment or "
                          ".env, else keyword (default: %(default)s)")
    mcp.add_argument("--manage", action="store_true",
                     help="also let the MCP client delete documents")
    mcp.set_defaults(run=_mcp)
    arguments = parser.parse_args(argv)
    try:
        return arguments.run(arguments)
    except (PageIndexAPIError, OSError) as e:
        print(f"pageindex {arguments.command}: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
