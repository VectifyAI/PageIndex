"""Page Search: the pages, and the documents, that help answer a question."""
import os
import time
import warnings
from typing import Any, Optional, Union

from .client import (PageIndexClient, _cloud_client, _page_range,
                     _pageindex_alias, _renamed)
from .errors import PageIndexAPIError


class PageSearchClient:
    """
    Page Search over your PageIndex cloud documents. Cloud-only.

        client = PageSearchClient()   # reads PAGEINDEX_API_KEY
        doc = client.upload("report.pdf")
        client.search("What was revenue in 2024?", doc_id=doc["doc_id"])

    ``upload()`` stores a document's pages and builds no outline. The
    documents are the ones every other client sees with the same key;
    ``client.documents`` is the ``PageIndexClient`` over them, for listing
    and deleting them, collections and metadata.

    Args:
        api_key (str, optional): Your PageIndex API key. Defaults to the
            PAGEINDEX_API_KEY environment variable, then to
            PAGEINDEX_SEARCH_API_KEY, where Page Search's SDK read its key.
        base_url (str, optional): The PageIndex API's address. Defaults to
            https://api.pageindex.ai.
        client (PageIndexClient, optional): A cloud ``PageIndexClient`` to
            work through, in place of ``api_key`` and ``base_url``.
    """

    def __init__(self, api_key: Optional[str] = None, *,
                 base_url: Optional[str] = None,
                 client: Optional[PageIndexClient] = None):
        self.documents = _cloud_client(api_key, client, "PageSearchClient",
                                       "PAGEINDEX_SEARCH_API_KEY", base_url)

    pageindex = _pageindex_alias("PageSearchClient")

    def upload(
        self,
        file_path: Union[str, os.PathLike],
        *,
        collection_id: Optional[str] = None,
        folder_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        wait: bool = True,
        timeout: float = 1800.0,
        collection: Optional[str] = None,
        path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Upload a PDF to search. Its pages are stored and no outline is
        built, so the upload is charged less than one that builds it;
        ``PageIndexClient.build_outline()`` builds one later. Uploading
        the same file to the same place again returns the stored document.

        Args:
            file_path (str): Path to the PDF file.
            collection_id (str, optional): The ID of the collection to store
                it in.
            folder_id (str, optional): The ID of the folder to store it in,
                in place of a collection: passing ``collection_id`` too
                raises PageIndexAPIError (HTTP 400).
            metadata (dict, optional): Your own tags for the document, as
                ``PageIndexClient.submit_document()`` takes them.
            path (str, optional): Where it goes, as
                ``PageIndexClient.submit_document()`` takes it: a folder of
                the library, ``"2024/Q3/"``, in place of ``folder_id``; with
                ``collection_id``, one of the collection or the document's
                own path there, ``"2024/Q3/report.pdf"``.
            wait (bool): Return once its pages can be searched (default), up
                to ``timeout`` seconds; raises PageIndexAPIError if its
                processing failed or is not done in time. False returns at
                once.
            timeout (float): Seconds to wait. Defaults to 30 minutes.

        ``collection`` is the earlier name of ``collection_id``: it still
        works, with a DeprecationWarning.

        Returns:
            dict: the document as ``PageIndexClient.wait_document()`` gives
            it, with 'doc_id' added. With ``wait=False``, {'doc_id': ...,
            'name': ..., 'status': ...}, 'status' being "queued".
        """
        collection_id = _renamed(
            "upload", "collection_id", collection_id, collection=collection)
        return self.documents._upload(
            os.fspath(file_path), wait, timeout, metadata=metadata,
            collection_id=collection_id, folder_id=folder_id, index=False,
            **({} if path is None else {"path": path}))

    def search(
        self,
        questions: Union[str, list[str]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        collection_id: Optional[str] = None,
        folder_id: Optional[str] = None,
        recursive: Optional[bool] = None,
        filter: Optional[dict[str, Any]] = None,
        max_documents: Optional[int] = None,
        document_top_k: Optional[int] = None,
        top_k: Optional[int] = None,
        include_text: bool = False,
        pages: Union[str, int, tuple[Optional[int], Optional[int]], None] = None,
        document: Optional[str] = None,
        documents: Optional[list[str]] = None,
        collection: Optional[str] = None,
        folder: Optional[str] = None,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Ask up to 10 questions. For each, the pages that help answer it,
        under the documents they are in.

            client.search(questions, doc_id=doc_id)                # one document's pages
            client.search(questions, collection_id=collection_id)  # across documents
            client.search(questions)                               # across all of yours

        Across documents, the most relevant documents for each question are
        found first, as ``search_documents()`` finds them, and only their
        pages are searched: the documents likely to answer, at most
        ``max_documents``, or exactly ``document_top_k``. Every page searched
        is charged, and across documents every document judged too.

        Args:
            questions (str | list[str]): One question, or up to 10.
            doc_id (str | list[str], optional): One document's ID: its pages
                are searched, and it raises PageIndexAPIError (HTTP 409)
                while it is still processing. Or a list of IDs: search among
                these documents.
            collection_id (str, optional): Search among a collection's
                documents.
            path (str, optional): Search among the documents in this folder,
                ``"2024/Q3"``, and in those below it: a folder of the library
                or, with ``collection_id``, of the collection, where it may be
                one document's path too.
            folder_id (str, optional): Search among a folder's documents, in
                place of ``path``; "root" is the library root.
            recursive (bool, optional): Whether the folders below are searched
                too. By default with ``path``, and not with ``folder_id``.
            filter (dict, optional): Search among the documents whose metadata
                meets it, e.g. ``{"year": {"$gte": 2023}}``.
            max_documents (int, optional): Across documents, the most a
                question's pages are searched in, 1 to 10. Defaults to 3.
            document_top_k (int, optional): Across documents, search exactly
                this many for each question, 1 to 10, in place of
                ``max_documents``.
            top_k (int, optional): List exactly this many pages of each
                document. Without it, each lists the pages likely to help,
                possibly none, and the next most relevant under 'more_pages'.
            include_text (bool): Give each listed page's text.
            pages (str | int | tuple, optional): With one ``doc_id``, search
                these pages only: "3-9", (3, 9) or 3. (30, None) runs to the
                last page, and (None, 9) from the first.

        ``document``, ``documents``, ``collection`` and ``folder`` are the
        earlier names of ``doc_id`` (one ID, a list), ``collection_id`` and
        ``folder_id``, and ``start_page`` and ``end_page`` those of
        ``pages``: they still work, with a DeprecationWarning.

        Returns:
            dict: {'id', 'results', 'failed_documents',
            'processing_documents', 'usage', 'seconds'}. 'results' has one
            {'question', 'documents'} for each question, in the order asked.
            Each document is {'id', 'name', 'pageNum', 'folderId',
            'collectionId', 'metadata', 'relevance', 'pages', 'more_pages',
            'failed_pages'}, most relevant first; 'relevance' is 0 to 1, and
            None for the one you named with one ``doc_id``. Each page is
            {'page', 'relevance', 'read'} ('read' is "text" or "image": how
            the page was read), with 'text' under ``include_text``.
            'failed_pages' are the pages that could not be judged, and
            'failed_documents' the documents that could not be judged or
            searched: none of these is charged. 'processing_documents' were
            not ready, and not searched. 'usage' is {'documents',
            'billable_documents', 'pages', 'billable_pages', 'questions',
            'credits', 'balance'}: what the search cost and what is left.
        """
        doc_id = _renamed("search", "doc_id", doc_id,
                          document=document, documents=documents)
        collection_id = _renamed(
            "search", "collection_id", collection_id, collection=collection)
        folder_id = _renamed("search", "folder_id", folder_id, folder=folder)
        if start_page is not None or end_page is not None:
            if pages is not None:
                raise PageIndexAPIError(
                    "search() takes pages once: start_page and end_page are "
                    "its earlier names.")
            warnings.warn(
                "search(start_page=, end_page=) is now search(pages=); "
                "start_page= and end_page= will be removed in a future "
                "release.", DeprecationWarning, stacklevel=2)
            pages = (start_page, end_page)
        if pages is None or isinstance(pages, tuple):
            first, last = (None, None) if pages is None else _page_range(pages)
        else:
            try:
                start, dash, end = str(pages).partition("-")
                first = int(start)
                last = int(end) if dash else first
            except ValueError:
                raise PageIndexAPIError(
                    'pages is one page or a range: "3-9", (3, 9) or 3.') from None
        api = self.documents._api
        questions = [questions] if isinstance(questions, str) else list(questions)
        across = recursive or any(value is not None for value in (
            collection_id, folder_id, filter, max_documents, document_top_k, path))

        def listed(item: dict) -> dict:
            return {key: item[key] for key in ("pages", "more_pages") if key in item}

        if isinstance(doc_id, str):
            if across:
                raise PageIndexAPIError(
                    "search takes one doc_id alone, or a list of them, "
                    "collection_id, path, folder_id, recursive, filter, "
                    "max_documents and document_top_k.")
            info = api.get_document(doc_id)
            entry = {key: info.get(key) for key in (
                "id", "name", "pageNum", "folderId", "collectionId", "metadata")}
            found = api.search_pages(
                doc_id, questions, top_k=top_k, include_text=include_text,
                start_page=first, end_page=last)
            return {
                "id": found["id"],
                "results": [
                    {"question": item["question"], "documents": [
                        {**entry, "relevance": None, **listed(item),
                         "failed_pages": found["failed_pages"]}]}
                    for item in found["results"]],
                "failed_documents": [],
                "processing_documents": [],
                "usage": {"documents": 0, "billable_documents": 0, **found["usage"]},
                "seconds": found["seconds"],
            }
        if pages is not None:
            raise PageIndexAPIError(
                "pages is for one document: pass its doc_id.")
        if max_documents is not None and document_top_k is not None:
            raise PageIndexAPIError(
                "Pass max_documents or document_top_k, not both.")
        most = next((n for n in (document_top_k, max_documents) if n is not None), 3)
        if not 1 <= most <= 10:
            raise PageIndexAPIError(
                "max_documents and document_top_k are from 1 to 10.")

        started = time.monotonic()
        judged = api.search_documents(
            questions, document_ids=doc_id, metadata_filter=filter,
            top_k=document_top_k,
            **self._scope(collection_id, folder_id, path, recursive))
        chosen = [item["documents"][:most] for item in judged["results"]]
        asked: dict[str, list[int]] = {}
        for k, found in enumerate(chosen):
            for doc in found:
                asked.setdefault(doc["id"], []).append(k)

        def search_pages(found_id: str):
            try:
                return api.search_pages(
                    found_id, [questions[k] for k in asked[found_id]],
                    top_k=top_k, include_text=include_text)
            except PageIndexAPIError as exc:
                # A coded 403 refuses the account; an uncoded one, this document.
                if exc.status_code in (401, 402, 429) or (
                        exc.status_code == 403 and exc.code is not None):
                    raise
                return exc

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            opened = dict(zip(asked, pool.map(search_pages, asked)))
        done = [s for s in opened.values() if isinstance(s, dict)]
        errors = [s for s in opened.values() if isinstance(s, PageIndexAPIError)]
        if errors and not done:
            raise errors[0]
        results = []
        for k, question in enumerate(questions):
            shown = []
            for doc in chosen[k]:
                searched = opened[doc["id"]]
                if isinstance(searched, dict):
                    item = searched["results"][asked[doc["id"]].index(k)]
                    shown.append({**doc, **listed(item),
                                  "failed_pages": searched["failed_pages"]})
            results.append({"question": question, "documents": shown})
        charged = [judged["usage"], *(s["usage"] for s in done)]
        balances = [u["balance"] for u in charged if u.get("balance") is not None]
        return {
            "id": judged["id"],
            "results": results,
            "failed_documents": judged["failed_documents"] + [
                doc_id for doc_id, s in opened.items() if not isinstance(s, dict)],
            "processing_documents": judged["processing_documents"],
            "usage": {
                "documents": judged["usage"]["documents"],
                "billable_documents": judged["usage"]["billable_documents"],
                "pages": sum(s["usage"]["pages"] for s in done),
                "billable_pages": sum(s["usage"]["billable_pages"] for s in done),
                "questions": len(questions),
                "credits": round(sum(u["credits"] for u in charged), 6),
                "balance": min(balances) if balances else None,
            },
            "seconds": round(time.monotonic() - started, 2),
        }

    def _scope(self, collection_id: Optional[str], folder_id: Optional[str],
               path: Optional[str], recursive: Optional[bool]) -> dict[str, Any]:
        """Where to search as the API takes it: a path in the library by its folder's
        ID, which the API searches without the folders below unless told to."""
        if path is not None and collection_id is None:
            folder_id, path = self.documents._folder_at(path, folder_id) or "root", None
            recursive = recursive is None or recursive
        return {"collection_id": collection_id, "folder_id": folder_id, "path": path,
                "recursive": recursive}

    def search_documents(
        self,
        questions: Union[str, list[str]],
        *,
        doc_id: Optional[Union[str, list[str]]] = None,
        collection_id: Optional[str] = None,
        folder_id: Optional[str] = None,
        recursive: Optional[bool] = None,
        filter: Optional[dict[str, Any]] = None,
        top_k: Optional[int] = None,
        document_ids: Optional[list[str]] = None,
        collection: Optional[str] = None,
        folder: Optional[str] = None,
        path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Ask up to 10 questions of your documents. For each, the documents
        likely to hold the answer, most relevant first; ``search()`` then
        finds the pages. Every document judged is charged.

        Args:
            questions (str | list[str]): One question, or up to 10.
            doc_id (str | list[str], optional): Judge only these documents:
                one ID, or a list. Without it, every document of yours in
                scope, up to 1,000; more raises PageIndexAPIError (HTTP 400).
            collection_id (str, optional): Judge a collection's documents.
            path (str, optional): Judge the documents in this folder,
                ``"2024/Q3"``, and in those below it, as in ``search()``.
            folder_id (str, optional): Judge a folder's documents, in place of
                ``path``; "root" is the library root.
            recursive (bool, optional): Whether the folders below are judged
                too. By default with ``path``, and not with ``folder_id``.
            filter (dict, optional): Judge the documents whose metadata
                meets it, e.g. ``{"year": {"$gte": 2023}}``.
            top_k (int, optional): List exactly this many documents for each
                question. Without it, each lists the documents likely to
                help, possibly none, and the next most relevant under
                'more_documents'.

        ``document_ids``, ``collection`` and ``folder`` are the earlier names
        of ``doc_id``, ``collection_id`` and ``folder_id``: they still work,
        with a DeprecationWarning.

        Returns:
            dict: {'id', 'results', 'failed_documents',
            'processing_documents', 'usage', 'seconds'}. 'results' has one
            {'question', 'documents', 'more_documents'} for each question, in
            the order asked; each document is {'id', 'name', 'pageNum',
            'folderId', 'collectionId', 'metadata', 'relevance'}, with
            'relevance' from 0 to 1. 'failed_documents' could not be judged
            and are not charged; 'processing_documents' were not ready, and
            not judged. 'usage' is {'documents', 'questions',
            'billable_documents', 'credits', 'balance'}.
        """
        doc_id = _renamed(
            "search_documents", "doc_id", doc_id, document_ids=document_ids)
        collection_id = _renamed("search_documents", "collection_id",
                                 collection_id, collection=collection)
        folder_id = _renamed(
            "search_documents", "folder_id", folder_id, folder=folder)
        return self.documents._api.search_documents(
            [questions] if isinstance(questions, str) else list(questions),
            document_ids=[doc_id] if isinstance(doc_id, str) else doc_id,
            metadata_filter=filter, top_k=top_k,
            **self._scope(collection_id, folder_id, path, recursive))
